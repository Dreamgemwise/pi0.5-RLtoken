"""Cartesian flange policy -> local IK -> joint OTG -> JointImpedance.

Independent comparison entry. Ordinary H50/15Hz sampling, no RTC, action EMA,
amplitude scaling, or old/new queue averaging. Native Cartesian entry is separate.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import time

import cv2
import numpy as np
from openpi_client import websocket_client_policy

from camera_preflight import validate_camera_pair
from cartesian_action_plan import load_cartesian_contract, normalize_cartesian_actions, validate_cartesian_metadata
from cartesian_kinematics import NominalFr3Kinematics
from cartesian_orientation import OrientationLimits, validate_orientation_plan
from common import ActionChunk, now
from diagnostic_log import DiagnosticLog
from gripper_feedback import GripperFeedbackUnavailable, check_gripper_feedback
from inference_client import ActionPusher, CaptureArgs, ZED_UVC_MODES, build_element
from position_action_plan import validate_actions
from streams import RobotStateSubscriber, ZedStream

REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"


def check_ik_robot_state(state, timeout: float, gripper_timeout: float, owned_ids: set[int]) -> dict:
    if state is None:
        raise RuntimeError("No robot state received")
    age = now() - state.capture_ts
    if not np.isfinite(age) or not -.1 <= age <= timeout:
        raise RuntimeError(f"Robot state is stale or clocks disagree: age={age:.3f}s")
    status = state.execution_status or {}
    for key, expected in {"action_space": "joint_position", "position_reference_backend": "otg",
                          "position_queue_mode": "direct_suffix"}.items():
        if status.get(key) != expected:
            raise RuntimeError(f"IK joint server mismatch {key}: {status.get(key)!r}, expected {expected!r}")
    # Existing robot_server feedback has no controller_mode. Its direct_suffix
    # CLI requires JointImpedance; reject an explicit contrary value if present.
    if "controller_mode" in status and status["controller_mode"] != "joint":
        raise RuntimeError("IK comparison requires JointImpedance")
    if status.get("control_error", False):
        raise RuntimeError("Robot controller reported a control error")
    q = np.asarray(state.joint_position)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise RuntimeError("Expected seven finite actual hardware joints")
    active = status.get("action_id", 0)
    if isinstance(active, bool) or not isinstance(active, int) or active < 0:
        raise RuntimeError("Malformed active joint action id")
    if active and active not in owned_ids:
        raise RuntimeError("Active trajectory is not owned by this client; restart the IK joint server")
    check_gripper_feedback(state, gripper_timeout, now())
    return status


def prepare_ik_actions(raw, contract, solver, seed_joints, age_seconds: float, policy_dt: float = 1 / 15,
                       *, capture_ts=0., previous_actions=None, previous_capture_ts=None, orientation_limits=None):
    """Convert the unexpired suffix without shifting its original row clock."""
    if not np.isfinite(age_seconds) or age_seconds < -.1:
        raise ValueError("Invalid IK observation age")
    if not np.isclose(policy_dt, 1 / 15, rtol=0, atol=1e-8):
        raise ValueError("IK comparison requires the training 15Hz action clock")
    first = max(0, int(np.floor(age_seconds / policy_dt)))
    if first > 48:
        raise ValueError("IK requires at least two unexpired rows")
    normalized, normal_info = normalize_cartesian_actions(raw, contract, 50)
    orientation = validate_orientation_plan(normalized,
        reference_quaternion=solver.pose(seed_joints)[3:], capture_ts=capture_ts,
        now_ts=capture_ts + age_seconds, policy_dt=policy_dt, previous_actions=previous_actions,
        previous_capture_ts=previous_capture_ts, limits=orientation_limits)
    # Targets and IK are both nominal base->flange. No F_T_EE or model J7
    # observation offset belongs in this solve. Expired prefix rows are seed
    # placeholders; original capture_ts ensures C++ never replays them.
    joints, ik_info = solver.solve_chunk(normalized, np.asarray(seed_joints).copy(), first_row=first)
    joints = validate_actions(joints, 50)
    if not np.array_equal(joints[:, 7], normalized[:, 7]):
        raise ValueError("IK changed model gripper targets")
    ik_info["orientation_validation"] = orientation
    return normalized, joints, normal_info, ik_info


def make_joint_chunk(actions, state, policy_dt: float, action_id: int, *, stop_requested: bool = False):
    stamp = now() if stop_requested else state.capture_ts
    return ActionChunk(actions=validate_actions(actions, 50), origin_pos=state.eef_pos.copy(),
        origin_quat_xyzw=state.eef_quat_xyzw.copy(), capture_ts=stamp, policy_dt=policy_dt,
        action_id=action_id, action_space="joint_position", trajectory_start_ts=stamp,
        origin_joint_position=np.asarray(state.joint_position).copy(), stop_requested=stop_requested)


def _shutdown_brake(sub, pusher, actions, state, policy_dt, diagnostic):
    """Stop current continuous reference; do not gate stop on stale feedback."""
    try:
        action_id = time.time_ns() // 1000
        pusher.send(make_joint_chunk(actions, state, policy_dt, action_id, stop_requested=True))
        diagnostic.emit("cartesian_ik_exit_brake_sent", action_id=action_id)
        deadline = time.monotonic() + .5
        while time.monotonic() < deadline:
            feedback = sub.latest()
            if feedback is not None and (feedback.execution_status or {}).get("action_id") == action_id:
                logging.info("IK joint exit brake acknowledged")
                diagnostic.emit("cartesian_ik_exit_brake_acknowledged", action_id=action_id)
                return
            time.sleep(.005)
        diagnostic.emit("cartesian_ik_exit_brake_ack_timeout", action_id=action_id)
        logging.warning("IK exit brake acknowledgement timed out; inspect robot terminal")
    except Exception as error:
        diagnostic.emit("cartesian_ik_exit_brake_failed", error=str(error))
        logging.warning("Cannot submit IK exit brake: %s", error)


def _valid_age(age, limit):
    return np.isfinite(age) and -.1 <= age <= limit


def run(args):
    for key in ["request_hz", "max_chunk_age", "state_timeout", "gripper_state_timeout", "camera_frame_timeout"]:
        value = getattr(args, key)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if args.max_chunk_age > .5 or args.gripper_state_timeout > 1:
        raise ValueError("Maximum chunk age is .5s and gripper timeout is 1s")
    contract = load_cartesian_contract(args.dataset, getattr(args, "urdf", None))
    orientation_limits = OrientationLimits(
        max_start_angle_deg=getattr(args, "max_orientation_start_deg", 5.),
        max_step_angle_deg=getattr(args, "max_orientation_step_deg", 5.),
        max_replan_angle_deg=getattr(args, "max_orientation_replan_deg", 5.),
        replan_window_sec=getattr(args, "orientation_replan_window_sec", .5))
    solver = NominalFr3Kinematics(contract["urdf"], expected_sha256=contract["urdf_sha256"],
                                 max_joint_jump_rad=getattr(args, "max_ik_joint_jump", .15))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    diagnostic = DiagnosticLog(args.diagnostic_log, args.diagnostic_image_every)
    policy = sub = pusher = front = wrist = None
    last_actions = last_state = None
    previous_actions = previous_capture_ts = None
    owned_ids = set()
    horizon, dt = 50, 1 / 15
    try:
        diagnostic.emit("cartesian_ik_session_start", arguments=vars(args), pose_contract=contract,
            model_action_space="absolute_cartesian_pose", execution_action_space="joint_position",
            reference_backend="otg", controller_mode="joint", queue_mode="direct_suffix",
            rtc_enabled=False, ema_applied=False, queue_averaging=False, action_scale=1.)
        diagnostic.emit("cartesian_ik_orientation_limits", **vars(orientation_limits))
        devices = validate_camera_pair(args.front_camera, args.wrist_camera)
        diagnostic.emit("cartesian_ik_camera_preflight", devices=devices)
        policy = websocket_client_policy.WebsocketClientPolicy(args.policy_host, args.policy_port)
        horizon, dt = validate_cartesian_metadata(policy.get_server_metadata())
        if horizon != 50:
            raise ValueError(f"IK comparison requires H50 policy metadata; received H{horizon}")
        diagnostic.emit("cartesian_ik_policy_connected", metadata=policy.get_server_metadata())
        sub = RobotStateSubscriber(args.robot_ip)
        if not args.no_send:
            pusher = ActionPusher(args.robot_ip)
            pusher.bound_send(1000)
        width, height, fps = ZED_UVC_MODES[args.camera_mode]
        front = ZedStream(args.front_camera, width, height, fps, args.camera_eye, args.camera_fourcc)
        wrist = ZedStream(args.wrist_camera, width, height, fps, args.camera_eye, args.camera_fourcc)
        deadline = time.monotonic() + 10
        while True:
            state = sub.latest()
            if state is not None and front.latest() is not None and wrist.latest() is not None:
                try:
                    check_ik_robot_state(state, args.state_timeout, args.gripper_state_timeout, owned_ids)
                except GripperFeedbackUnavailable:
                    pass
                else:
                    break
            if time.monotonic() > deadline:
                raise TimeoutError("Waiting for cameras / direct_suffix joint OTG server / fresh gripper state")
            time.sleep(.05)
        capture = CaptureArgs(front_transform=args.front_transform, wrist_transform=args.wrist_transform)
        request_id = 0
        while True:
            round_start = time.monotonic()
            state = sub.latest()
            status = check_ik_robot_state(state, args.state_timeout, args.gripper_state_timeout, owned_ids)
            camera_frames = {"front": front.latest_with_timestamp(), "wrist": wrist.latest_with_timestamp()}
            camera_now = time.monotonic()
            ages = {name: None if stamp is None else camera_now - stamp for name, (_, stamp) in camera_frames.items()}
            invalid = [name for name, (frame, _) in camera_frames.items() if frame is None or ages[name] is None or
                       not np.isfinite(ages[name]) or not 0 <= ages[name] <= args.camera_frame_timeout]
            if invalid:
                raise RuntimeError(f"Stale or missing camera input: {', '.join(invalid)}")
            element = build_element(camera_frames["front"][0], camera_frames["wrist"][0], state, args.prompt, capture)
            element["action_space"] = "absolute_cartesian_pose"
            request_id += 1
            images = diagnostic.save_inputs(request_id, element)
            diagnostic.emit("cartesian_ik_request_start", request_id=request_id, capture_ts=state.capture_ts,
                active_action_id=status.get("action_id", 0), image_files=images,
                raw_hardware_joints_rad=state.joint_position, model_input_joints_rad=element["observation/joint_position"],
                measured_gripper_closed_fraction=state.gripper_position_normalized,
                front_image_age_ms=ages["front"] * 1000, wrist_image_age_ms=ages["wrist"] * 1000)
            started = time.monotonic()
            result = policy.infer(element)
            infer_ms = (time.monotonic() - started) * 1000
            seed_state = sub.latest()
            check_ik_robot_state(seed_state, args.state_timeout, args.gripper_state_timeout, owned_ids)
            age = now() - state.capture_ts
            if not _valid_age(age, args.max_chunk_age):
                diagnostic.emit("cartesian_ik_stale_chunk_dropped", request_id=request_id, stage="after_inference", age_seconds=age)
                if last_actions is not None:
                    raise RuntimeError("Inference became stale during IK joint execution")
                logging.warning("Drop stale IK-model warmup output: age=%.3fs", age)
                continue
            raw = np.asarray(result["actions"])
            try:
                normalized, joints, normal_info, ik_info = prepare_ik_actions(
                    raw, contract, solver, seed_state.joint_position, age, dt,
                    capture_ts=state.capture_ts, previous_actions=previous_actions,
                    previous_capture_ts=previous_capture_ts, orientation_limits=orientation_limits)
            except Exception as error:
                diagnostic.emit("cartesian_ik_output_rejected", request_id=request_id, error=str(error),
                    raw_cartesian_actions=raw, orientation_validation=getattr(error, "metrics", None))
                raise
            check_ik_robot_state(sub.latest(), args.state_timeout, args.gripper_state_timeout, owned_ids)
            ready_age = now() - state.capture_ts
            if not _valid_age(ready_age, args.max_chunk_age):
                diagnostic.emit("cartesian_ik_stale_chunk_dropped", request_id=request_id, stage="after_ik", age_seconds=ready_age)
                if last_actions is not None:
                    raise RuntimeError("IK conversion became stale during execution")
                continue
            ready_state = sub.latest()
            check_ik_robot_state(ready_state, args.state_timeout, args.gripper_state_timeout, owned_ids)
            try:
                ik_info["orientation_validation"] = validate_orientation_plan(normalized,
                    reference_quaternion=solver.pose(ready_state.joint_position)[3:],
                    capture_ts=state.capture_ts, now_ts=now(), policy_dt=dt,
                    previous_actions=previous_actions, previous_capture_ts=previous_capture_ts,
                    limits=orientation_limits)
            except Exception as error:
                diagnostic.emit("cartesian_ik_output_rejected", request_id=request_id, error=str(error),
                    raw_cartesian_actions=raw, orientation_validation=getattr(error, "metrics", None))
                raise
            ready_age = now() - state.capture_ts
            if not _valid_age(ready_age, args.max_chunk_age):
                diagnostic.emit("cartesian_ik_stale_chunk_dropped", request_id=request_id,
                    stage="after_orientation_validation", age_seconds=ready_age)
                if last_actions is not None:
                    raise RuntimeError("IK orientation validation became stale during execution")
                continue
            action_id = time.time_ns() // 1000
            chunk = make_joint_chunk(joints, state, dt, action_id)
            chunk.to_msg()
            if not args.no_send:
                pusher.send(chunk)
                last_actions, last_state = joints.copy(), state
                owned_ids.add(action_id)
                if len(owned_ids) > 16:
                    owned_ids.remove(min(owned_ids))
            previous_actions, previous_capture_ts = normalized.copy(), state.capture_ts
            diagnostic.emit("cartesian_ik_chunk_preview" if args.no_send else "cartesian_ik_chunk_sent",
                request_id=request_id, action_id=action_id, capture_ts=state.capture_ts, policy_dt=dt,
                infer_ms=infer_ms, state_age_ms=ready_age * 1000, ik=ik_info, normalization=normal_info,
                raw_cartesian_actions=raw, normalized_cartesian_actions=normalized, ik_joint_targets=joints,
                ik_seed_hardware_joints_rad=seed_state.joint_position, original_observation_joints_rad=state.joint_position,
                first_unexpired_row_at_send=max(0, int(np.floor(ready_age / dt))),
                model_action_space="absolute_cartesian_pose", execution_action_space="joint_position",
                queue_mode="direct_suffix", reference_backend="otg", controller_mode="joint",
                rtc_enabled=False, ema_applied=False, queue_averaging=False, action_scale=1.)
            logging.info("IK joint chunk %s: N=%d infer=%.1fms IK=%.1fms age=%.1fms first=%d send=%s",
                action_id, horizon, infer_ms, ik_info["total_ms"], ready_age * 1000, ik_info["first_solved_row"], not args.no_send)
            if args.display:
                for name in ["front", "wrist"]:
                    cv2.imshow(f"IK joint: {name}", cv2.cvtColor(camera_frames[name][0], cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            remaining = 1 / args.request_hz - (time.monotonic() - round_start)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        logging.info("Cartesian IK client interrupted")
    except BaseException as error:
        diagnostic.emit("cartesian_ik_session_error", error=str(error), exception_type=type(error).__name__)
        raise
    finally:
        if last_actions is not None and sub is not None and pusher is not None:
            _shutdown_brake(sub, pusher, last_actions, last_state, dt, diagnostic)
        for resource in [front, wrist, sub, pusher]:
            if resource is not None:
                resource.close()
        if policy is not None:
            policy._ws.close()
        if args.display:
            cv2.destroyAllWindows()
        diagnostic.emit("cartesian_ik_session_end")
        diagnostic.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", default="127.0.0.1")
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=8013)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--max-ik-joint-jump", type=float, default=.15)
    parser.add_argument("--prompt", default="Insert the red block into the green block")
    parser.add_argument("--front-camera", default="/dev/video0")
    parser.add_argument("--wrist-camera", default="/dev/video2")
    parser.add_argument("--camera-mode", choices=sorted(ZED_UVC_MODES), default="HD720")
    parser.add_argument("--camera-eye", choices=["LEFT", "RIGHT", "FULL"], default="LEFT")
    parser.add_argument("--camera-fourcc", default="YUYV")
    for name in ["front", "wrist"]:
        parser.add_argument(f"--{name}-transform", choices=["none", "flip180", "hflip", "vflip"], default="none")
    parser.add_argument("--request-hz", type=float, default=3.)
    parser.add_argument("--state-timeout", type=float, default=.25)
    parser.add_argument("--gripper-state-timeout", type=float, default=.25)
    parser.add_argument("--camera-frame-timeout", type=float, default=.25)
    parser.add_argument("--max-chunk-age", type=float, default=.5)
    parser.add_argument("--max-orientation-start-deg", type=float, default=5.)
    parser.add_argument("--max-orientation-step-deg", type=float, default=5.)
    parser.add_argument("--max-orientation-replan-deg", type=float, default=5.)
    parser.add_argument("--orientation-replan-window-sec", type=float, default=.5)
    parser.add_argument("--diagnostic-log")
    parser.add_argument("--diagnostic-image-every", type=int, default=3)
    parser.add_argument("--no-send", action="store_true")
    parser.add_argument("--display", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
