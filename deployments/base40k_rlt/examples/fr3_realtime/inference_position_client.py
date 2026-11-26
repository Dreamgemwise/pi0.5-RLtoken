"""FR3 absolute-position policy client with time-aligned RTC prefixes.

The C++ controller keeps executing the accepted queue while inference runs.
The OTG backend plans outgoing position references under derivative bounds;
model outputs retain their absolute joint-position units throughout.
"""

from __future__ import annotations

import argparse
from collections import deque
import logging
import time

import cv2
import numpy as np
from openpi_client import websocket_client_policy

from camera_preflight import validate_camera_pair
from common import ActionChunk, RobotState, now
from diagnostic_log import DiagnosticLog
from gripper_feedback import GripperFeedbackUnavailable, check_gripper_feedback
from inference_client import ActionPusher, CaptureArgs, ZED_UVC_MODES, build_element
from position_action_plan import (
    ConstrainedPositionPlan,
    ExecutedPositionPlan,
    PositionPlan,
    ReferenceUnavailable,
    bidirectional_ema,
    delay_budget_seconds,
    delay_steps,
    scale_joint_position_actions,
    validate_actions,
    validate_policy_metadata,
)
from streams import RobotStateSubscriber, ZedStream


SUFFIX_ADOPTION_MARGIN_SECONDS = 0.01


def validate_execution_mode(queue_mode: str, reference_mode: str, *, ema_alpha: float,
                            ema_blend: float, no_rtc: bool) -> bool:
    """Reject accidental postprocessing in the requested RTC suffix chain."""
    if queue_mode not in ("rtc_suffix", "blend"):
        raise ValueError("Position queue mode must be rtc_suffix or blend")
    ema_applied = ema_alpha != 1.0 and ema_blend != 0.0
    if queue_mode == "rtc_suffix":
        if reference_mode != "otg":
            raise ValueError("rtc_suffix requires the continuous OTG position-reference backend")
        if no_rtc:
            raise ValueError("rtc_suffix requires RTC generation; remove --no-rtc")
        if ema_applied:
            raise ValueError("rtc_suffix requires no post-generation EMA: set POSITION_EMA_BLEND=0 or POSITION_EMA_ALPHA=1")
    return ema_applied


def check_robot_state(
    state: RobotState | None, timeout: float, reference_mode: str | None = None,
    *, gripper_timeout: float | None = None, queue_mode: str | None = None,
) -> dict:
    if state is None:
        raise RuntimeError("No robot state received")
    age = now() - state.capture_ts
    if not -0.1 <= age <= timeout:
        raise RuntimeError(f"Robot state is stale or clocks disagree: age={age:.3f}s")
    status = state.execution_status or {}
    if status.get("action_space") != "joint_position":
        raise RuntimeError("Start the joint_position robot server before using this client")
    if status.get("control_error", False):
        raise RuntimeError("Robot controller reported a control error")
    if reference_mode is not None:
        backend = status.get("position_reference_backend")
        if backend not in ("otg", "native"):
            raise RuntimeError("Rebuild and restart the position server: position-reference backend feedback is required")
        if backend != reference_mode:
            raise RuntimeError(
                f"Position-reference mode mismatch: client={reference_mode}, controller={backend}; "
                "restart the client/server with matching modes"
            )
    if queue_mode is not None:
        actual = status.get("position_queue_mode")
        # Existing servers are usable only for the explicit legacy comparison.
        # Missing feedback must never silently turn rtc_suffix into blending.
        if actual is None and queue_mode == "blend":
            actual = "blend"
        if actual not in ("rtc_suffix", "blend"):
            raise RuntimeError("Rebuild and restart the position server: position_queue_mode feedback is required")
        if actual != queue_mode:
            raise RuntimeError(f"Position-queue mode mismatch: client={queue_mode}, controller={actual}")
        if actual == "rtc_suffix" and status.get("position_reference_backend") != "otg":
            raise RuntimeError("rtc_suffix feedback requires the continuous OTG backend")
    if reference_mode != "otg" and (status.get("position_plan") or {}).get("version") != "time_aligned_queue_v1":
        raise RuntimeError("Rebuild and restart the position server: time-aligned fusion feedback is required")
    if gripper_timeout is not None:
        check_gripper_feedback(state,gripper_timeout,now())
    return status


def wait_for_position_reference(
    subscriber,
    *,
    reference_mode: str,
    state_timeout: float,
    horizon: int,
    owned_plans: dict,
    wait_timeout: float = 1.0,
    gripper_timeout: float | None = None,
    queue_mode: str | None = None,
) -> tuple[RobotState, dict, ConstrainedPositionPlan | ExecutedPositionPlan | None, np.ndarray]:
    """Acquire a fresh state and its compatible, fully covered RTC prefix.

    OTG prediction runs outside the servo. A new action can be active before
    its prediction has finished, so briefly wait for matching feedback while
    still checking the live state on every poll. Only native comparison mode
    may use the pre-limiter fused curve. A missing OTG prediction never falls
    back to model proposals, measured-pose repetition, or a previous action.
    """
    if reference_mode not in ("otg", "native"):
        raise ValueError(f"Unknown position-reference mode: {reference_mode}")
    if not np.isfinite(wait_timeout) or wait_timeout <= 0:
        raise ValueError("Reference wait timeout must be positive")
    deadline = time.monotonic() + wait_timeout
    while True:
        state = subscriber.latest()
        status = check_robot_state(state, state_timeout, reference_mode,
                                   gripper_timeout=gripper_timeout, queue_mode=queue_mode)
        active_id = int(status.get("action_id", 0))
        if active_id and active_id not in owned_plans:
            raise RuntimeError("Active trajectory is not owned by this client; restart the position server")
        if reference_mode == "native":
            previous = ExecutedPositionPlan.from_status(status) if active_id else None
            prefix = (
                previous.prefix_at(state.capture_ts, horizon)
                if previous is not None else np.repeat(raw_state(state)[None], horizon, axis=0)
            )
            return state, status, previous, prefix
        try:
            previous = ConstrainedPositionPlan.from_status(
                status, observation_ts=state.capture_ts, max_age=0.25
            )
            prefix = previous.prefix_at(state.capture_ts, horizon)
            return state, status, previous, prefix
        except ReferenceUnavailable as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for a matching OTG reference: {exc}") from exc
            time.sleep(0.005)


def reference_diagnostics(status: dict, previous, observation_ts: float) -> dict:
    backend = status.get("position_reference_backend")
    constrained = backend == "otg" and previous is not None
    return {
        "reference_backend": backend,
        "queue_mode": status.get("position_queue_mode", "blend"),
        "reference_age_ms": (observation_ts - previous.start_ts) * 1000 if constrained else None,
        "reference_valid_until_ts": previous.valid_until_ts if constrained else None,
        "reference_source_mode": "no_future_replans" if constrained else "native_fused_goal",
        "active_reference_start_ts": previous.start_ts if previous is not None else None,
    }


def raw_state(state: RobotState) -> np.ndarray:
    return np.concatenate((
        np.asarray(state.joint_position, dtype=np.float32),
        np.asarray([state.gripper_position_normalized], dtype=np.float32),
    ))


def make_chunk(plan: PositionPlan, state: RobotState, action_id: int, *, stop_requested: bool = False) -> ActionChunk:
    return ActionChunk(
        actions=plan.actions,
        origin_pos=state.eef_pos,
        origin_quat_xyzw=state.eef_quat_xyzw,
        capture_ts=state.capture_ts,
        policy_dt=plan.policy_dt,
        action_id=action_id,
        action_space="joint_position",
        trajectory_start_ts=plan.start_ts,
        origin_joint_position=plan.origin[:7],
        stop_requested=stop_requested,
    )


def _shutdown_hold(sub, pusher, horizon: int, policy_dt: float, state_timeout: float) -> None:
    state = sub.latest()
    try:
        check_robot_state(state, state_timeout)
        origin = raw_state(state)
        hold = PositionPlan(state.capture_ts, policy_dt, origin, np.repeat(origin[None], horizon, axis=0))
        action_id = time.time_ns() // 1000
        pusher.send(make_chunk(hold, state, action_id, stop_requested=True))
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            feedback = sub.latest()
            if feedback and (feedback.execution_status or {}).get("action_id") == action_id:
                logging.info("Position hold acknowledged on client exit")
                return
            time.sleep(0.005)
        logging.warning("Exit hold acknowledgement timed out; inspect the robot terminal")
    except Exception as exc:
        logging.warning("Cannot submit exit hold: %s", exc)


def run(args: argparse.Namespace) -> None:
    gripper_timeout = getattr(args,"gripper_state_timeout",.25)
    if not np.isfinite(gripper_timeout) or not 0 < gripper_timeout <= 1:
        raise ValueError("Gripper state timeout must be in (0,1] seconds")
    reference_mode = getattr(args, "position_reference_mode", "otg")
    # Direct CLI defaults to rtc_suffix. Older programmatic callers without
    # this argument retain the explicit legacy comparison behavior.
    queue_mode = getattr(args, "position_queue_mode", "blend")
    action_scale = getattr(args, "action_scale", 1.0)
    if isinstance(action_scale, (bool, np.bool_)) or not np.isfinite(action_scale) or not 0 < action_scale <= 1:
        raise ValueError("Position action scale must be finite and in (0,1]")
    if action_scale != 1.0 and (queue_mode != "blend" or not args.no_rtc):
        raise ValueError("Position action scaling is an explicit blend + --no-rtc comparison only")
    if reference_mode not in ("otg", "native"):
        raise ValueError("Position-reference mode must be otg or native")
    if args.request_hz <= 0 or args.max_chunk_age <= 0 or args.state_timeout <= 0:
        raise ValueError("Request frequency and timeouts must be positive")
    if not 0 < args.ema_alpha <= 1 or not 0 <= args.ema_blend <= 1 or args.boundary_blend_steps < 0:
        raise ValueError("Invalid EMA or boundary blend parameters")
    if args.boundary_blend_steps != 0:
        raise ValueError("Set BOUNDARY_BLEND_STEPS=0: the controller owns position-plan adoption")
    ema_applied = validate_execution_mode(queue_mode, reference_mode, ema_alpha=args.ema_alpha,
                                         ema_blend=args.ema_blend, no_rtc=args.no_rtc)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    diagnostic = DiagnosticLog(args.diagnostic_log, args.diagnostic_image_every)
    policy = sub = pusher = front = wrist = None
    sent_any = False
    horizon, policy_dt = 50, 1 / 15
    try:
        camera_devices = validate_camera_pair(args.front_camera, args.wrist_camera)
        diagnostic.emit("position_camera_preflight", devices=camera_devices)
        policy = websocket_client_policy.WebsocketClientPolicy(args.policy_host, args.policy_port)
        metadata = policy.get_server_metadata()
        horizon, policy_dt = validate_policy_metadata(metadata)
        if not args.no_rtc and not metadata.get("rtc_enabled", False):
            raise ValueError("Use the position RTC serving configuration, or explicitly select --no-rtc")
        diagnostic.emit("position_session_start", arguments=vars(args), metadata=metadata,
                        queue_mode=queue_mode, ema_applied=ema_applied,
                        action_scale=action_scale, action_scale_anchor="raw_observation_joints",
                        suffix_adoption_margin_ms=SUFFIX_ADOPTION_MARGIN_SECONDS * 1000 if queue_mode == "rtc_suffix" else 0)
        sub = RobotStateSubscriber(args.robot_ip)
        pusher = ActionPusher(args.robot_ip)
        pusher.bound_send(1000)
        width, height, camera_fps = ZED_UVC_MODES[args.camera_mode]
        front = ZedStream(args.front_camera, width, height, camera_fps, args.camera_eye, args.camera_fourcc)
        wrist = ZedStream(args.wrist_camera, width, height, camera_fps, args.camera_eye, args.camera_fourcc)
        deadline = time.monotonic() + 10
        waiting_gripper = False
        while True:
            initial_state = sub.latest()
            if initial_state is not None and front.latest() is not None and wrist.latest() is not None:
                try:
                    check_robot_state(initial_state,args.state_timeout,reference_mode,
                                      gripper_timeout=gripper_timeout,queue_mode=queue_mode)
                except GripperFeedbackUnavailable:
                    if not waiting_gripper:
                        logging.info("Waiting for fresh measured gripper feedback before first policy request")
                        waiting_gripper = True
                else:
                    break
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for robot state / both cameras / fresh gripper feedback")
            time.sleep(0.05)
        capture = CaptureArgs(front_transform=args.front_transform, wrist_transform=args.wrist_transform)
        latencies: deque[float] = deque(maxlen=32)
        capture_to_send_ages: deque[float] = deque(maxlen=32)
        sent_plans: dict[int, PositionPlan] = {}
        request_id = 0
        while True:
            round_start = time.monotonic()
            state, status, previous, prefix = wait_for_position_reference(
                sub, reference_mode=reference_mode, state_timeout=args.state_timeout,
                horizon=horizon, owned_plans=sent_plans,
                gripper_timeout=gripper_timeout, queue_mode=queue_mode,
            )
            front_image, wrist_image = front.latest(), wrist.latest()
            if front_image is None or wrist_image is None:
                raise RuntimeError("Missing camera input")
            active_id = int(status.get("action_id", 0))
            origin = raw_state(state)
            reference_info = reference_diagnostics(status, previous, state.capture_ts)
            reference_info.update(check_gripper_feedback(state,gripper_timeout,now()))
            element = build_element(front_image, wrist_image, state, args.prompt, capture)
            request_id += 1
            image_files = diagnostic.save_inputs(request_id, element)
            pre_infer_age = max(0.0, now() - state.capture_ts)
            budget_kwargs = (
                dict(capture_to_send_ages=list(capture_to_send_ages),
                     observation_age_seconds=pre_infer_age,
                     adoption_margin_seconds=SUFFIX_ADOPTION_MARGIN_SECONDS)
                if queue_mode == "rtc_suffix" else {}
            )
            predicted_budget = delay_budget_seconds(list(latencies), **budget_kwargs)
            predicted_delay = delay_steps(list(latencies), policy_dt, horizon, **budget_kwargs)
            execute_horizon = min(horizon, max(args.rtc_execute_horizon, predicted_delay + 1))
            element["action_space"] = "joint_position"
            if not args.no_rtc:
                element.update(
                    prev_action_chunk=prefix,
                    inference_delay=predicted_delay,
                    execute_horizon=execute_horizon,
                    enable_rtc=True,
                    mask_prefix_delay=False,
                    max_guidance_weight=args.rtc_guidance,
                )
            diagnostic.emit(
                "position_request_start", request_id=request_id, capture_ts=state.capture_ts,
                active_action_id=active_id, inference_delay_rows=predicted_delay,
                action_scale=action_scale,
                execute_horizon=execute_horizon, previous_prefix=prefix, image_files=image_files,
                ema_applied=ema_applied, pre_infer_observation_age_ms=pre_infer_age * 1000,
                predicted_delay_budget_ms=predicted_budget * 1000,
                inference_delay_basis="capture_to_send_age_plus_margin" if queue_mode == "rtc_suffix" else "policy_rtt",
                adoption_margin_ms=SUFFIX_ADOPTION_MARGIN_SECONDS * 1000 if queue_mode == "rtc_suffix" else 0,
                **reference_info,
            )
            infer_start = time.monotonic()
            result = policy.infer(element)
            infer_seconds = time.monotonic() - infer_start
            latencies.append(infer_seconds)
            age = now() - state.capture_ts
            # Prediction may be refreshing while inference is running. Verify
            # live controller health here; wait for prediction only before the
            # next request so a benign refresh gap never aborts a valid result.
            check_robot_state(sub.latest(), args.state_timeout, reference_mode,
                              gripper_timeout=gripper_timeout,queue_mode=queue_mode)
            if not -0.1 <= age <= args.max_chunk_age:
                diagnostic.emit("position_stale_chunk_dropped", request_id=request_id, age_seconds=age)
                logging.warning("Drop stale position chunk: age=%.3fs (warmup results are never sent)", age)
                continue
            model_actions = validate_actions(result["actions"], horizon)
            smoothed = bidirectional_ema(model_actions, args.ema_alpha, args.ema_blend)
            scaled = (scale_joint_position_actions(smoothed, origin[:7], action_scale)
                      if action_scale != 1.0 else smoothed)
            candidate = PositionPlan(state.capture_ts, policy_dt, origin, scaled)
            action_id = time.time_ns() // 1000
            ready_age = now() - state.capture_ts
            if not -0.1 <= ready_age <= args.max_chunk_age:
                diagnostic.emit("position_stale_chunk_dropped", request_id=request_id,
                                age_seconds=ready_age, stage="before_send", queue_mode=queue_mode)
                logging.warning("Drop stale position chunk before send: age=%.3fs", ready_age)
                continue
            capture_to_send_age = None
            if not args.no_send:
                pusher.send(make_chunk(candidate, state, action_id))
                capture_to_send_age = now() - state.capture_ts
                capture_to_send_ages.append(capture_to_send_age)
                sent_any = True
                sent_plans[action_id] = candidate
                while len(sent_plans) > 8:
                    del sent_plans[next(iter(sent_plans))]
            tracking_error = (
                float(np.max(np.abs(previous.sample([state.capture_ts])[0, :7] - state.joint_position)))
                if previous is not None else 0.0
            )
            diagnostic.emit(
                "position_chunk_sent" if not args.no_send else "position_chunk_preview",
                request_id=request_id, action_id=action_id, capture_ts=state.capture_ts,
                policy_dt=policy_dt, infer_ms=infer_seconds * 1000, state_age_ms=age * 1000,
                capture_to_ready_ms=ready_age * 1000,
                capture_to_send_ms=capture_to_send_age * 1000 if capture_to_send_age is not None else None,
                predicted_delay_budget_ms=predicted_budget * 1000,
                adoption_margin_ms=SUFFIX_ADOPTION_MARGIN_SECONDS * 1000 if queue_mode == "rtc_suffix" else 0,
                inference_delay_rows=predicted_delay,
                raw_actions=model_actions, sent_actions=candidate.actions,
                post_ema_actions=smoothed, action_scale=action_scale,
                action_scale_anchor="raw_observation_joints", action_scale_anchor_joints_rad=origin[:7],
                ema_alpha=args.ema_alpha, ema_blend=args.ema_blend, ema_applied=ema_applied,
                boundary_blend_steps=args.boundary_blend_steps,
                fusion_location="none_rtc_suffix" if queue_mode == "rtc_suffix" else "controller_adoption",
                active_fused_plan_start_ts=(status.get("position_plan") or {}).get("start_ts"),
                raw_hardware_joints_rad=state.joint_position, tracking_error_rad=tracking_error,
                **reference_info,
            )
            logging.info(
                "position chunk %s: N=%d infer=%.1fms age=%.1fms delay=%d rows queue=%s ema=%s scale=%.3f tracking=%.5frad",
                action_id, horizon, infer_seconds * 1000, ready_age * 1000, predicted_delay,
                queue_mode, ema_applied, action_scale, tracking_error,
            )
            if args.display:
                cv2.imshow("position: front", cv2.cvtColor(front_image, cv2.COLOR_RGB2BGR))
                cv2.imshow("position: wrist", cv2.cvtColor(wrist_image, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            remaining = 1 / args.request_hz - (time.monotonic() - round_start)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        logging.info("Position inference interrupted")
    except BaseException as exc:
        diagnostic.emit("position_session_error", error=str(exc), exception_type=type(exc).__name__)
        raise
    finally:
        if sent_any and sub is not None and pusher is not None:
            _shutdown_hold(sub, pusher, horizon, policy_dt, args.state_timeout)
        for stream in (front, wrist, sub, pusher):
            if stream is not None:
                stream.close()
        if policy is not None:
            policy._ws.close()
        if args.display:
            cv2.destroyAllWindows()
        diagnostic.emit("position_session_end")
        diagnostic.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", default="127.0.0.1")
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=8012)
    parser.add_argument("--prompt", default="Insert the red block into the green block")
    parser.add_argument("--front-camera", default="/dev/video0")
    parser.add_argument("--wrist-camera", default="/dev/video2")
    parser.add_argument("--camera-mode", choices=sorted(ZED_UVC_MODES), default="HD720")
    parser.add_argument("--camera-eye", choices=("LEFT", "RIGHT", "FULL"), default="LEFT")
    parser.add_argument("--camera-fourcc", default="YUYV")
    parser.add_argument("--front-transform", choices=("none", "flip180", "hflip", "vflip"), default="none")
    parser.add_argument("--wrist-transform", choices=("none", "flip180", "hflip", "vflip"), default="none")
    parser.add_argument("--request-hz", type=float, default=3)
    parser.add_argument("--position-reference-mode", choices=("otg", "native"), default="otg")
    parser.add_argument("--position-queue-mode", choices=("rtc_suffix", "blend"), default="rtc_suffix")
    parser.add_argument("--state-timeout", type=float, default=0.25)
    parser.add_argument("--gripper-state-timeout", type=float, default=0.25)
    parser.add_argument("--max-chunk-age", type=float, default=0.5)
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--ema-blend", type=float, default=0.0)
    parser.add_argument("--action-scale", type=float, default=1.0,
                        help="Scale joint displacement about raw observation q; (0,1], blend + --no-rtc only when !=1")
    parser.add_argument("--boundary-blend-steps", type=int, default=0)
    parser.add_argument("--rtc-execute-horizon", type=int, default=15)
    parser.add_argument("--rtc-guidance", type=float, default=0.3)
    parser.add_argument("--no-rtc", action="store_true")
    parser.add_argument("--no-send", action="store_true", help="Infer and log without sending actions")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--diagnostic-log")
    parser.add_argument("--diagnostic-image-every", type=int, default=3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
