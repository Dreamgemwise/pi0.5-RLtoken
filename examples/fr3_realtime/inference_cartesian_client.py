"""Ordinary Cartesian model -> direct Cartesian poses -> CartesianImpedance.

The model outputs nominal fr3_link0->fr3_link8 targets. The C++ Cartesian server
maps flange targets through F_T_EE and owns continuous Cartesian reference
states. This process never computes IK or sends joint-position commands.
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
from cartesian_action_plan import (CartesianActionChunk, load_cartesian_contract,
                                   normalize_cartesian_actions, validate_cartesian_metadata)
from cartesian_orientation import (OrientationLimits, flange_quaternion_from_state,
                                   validate_orientation_plan)
from common import now
from diagnostic_log import DiagnosticLog
from gripper_feedback import GripperFeedbackUnavailable, check_gripper_feedback
from inference_client import ActionPusher, CaptureArgs, ZED_UVC_MODES, build_element
from streams import RobotStateSubscriber, ZedStream

REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"


def policy_request_controls(metadata: dict, request_id: int, *, force_refresh: bool = False) -> dict:
    """FlashRT owns its per-connection KV cache; reset only on the first request."""
    is_flashrt = str(metadata.get("server", "")).startswith("flashrt")
    if force_refresh and not is_flashrt:
        raise ValueError("--policy-force-refresh requires a FlashRT server advertising its KV interface")
    fields = {"reset": True} if is_flashrt and request_id == 1 else {}
    if force_refresh:
        fields["force_refresh"] = True
    return fields


def policy_response_diagnostics(result: dict, round_trip_ms: float) -> dict:
    """Record server compute and cache reuse separately from client RTT."""
    timing = result.get("server_timing")
    timing = timing if isinstance(timing, dict) else {}
    server_ms = timing.get("infer_ms")
    if (isinstance(server_ms, bool) or not isinstance(server_ms, (int, float))
            or not np.isfinite(server_ms) or server_ms < 0):
        server_ms = None
    reused = result.get("reused")
    return {"request_round_trip_ms": float(round_trip_ms), "server_timing": timing,
            "server_infer_ms": server_ms, "policy_reused": reused if type(reused) is bool else None,
            "client_minus_server_ms": None if server_ms is None else float(round_trip_ms-server_ms)}


def check_cartesian_robot_state(state, timeout: float, gripper_timeout: float, owned_ids: set[int],
                                *, required_horizon: int | None = None) -> dict:
    if state is None:
        raise RuntimeError("No robot state received")
    age = now()-state.capture_ts
    if not np.isfinite(age) or not -.1 <= age <= timeout:
        raise RuntimeError(f"Robot state is stale or clocks disagree: age={age:.3f}s")
    status = state.execution_status or {}
    required = {"action_space":"absolute_cartesian_pose", "cartesian_reference_backend":"cartesian_otg",
                "cartesian_queue_mode":"direct_suffix", "controller_mode":"cartesian"}
    for key,value in required.items():
        if status.get(key) != value:
            raise RuntimeError(f"Direct Cartesian server feedback mismatch {key}: {status.get(key)!r}, expected {value!r}")
    if required_horizon is not None:
        supported = status.get("controller_supported_horizons")
        if (type(supported) is not list or not all(type(value) is int for value in supported)
                or required_horizon not in supported):
            raise RuntimeError(
                f"Cartesian H{required_horizon} execution requires controller_supported_horizons "
                f"to advertise {required_horizon}; got {supported!r}. Rebuild and restart the Cartesian robot server.")
    if status.get("control_error",False):
        raise RuntimeError("Robot Cartesian controller reported a control error")
    joints = np.asarray(state.joint_position)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise RuntimeError("Robot state must contain seven finite actual joint observations")
    active_id = status.get("action_id",0)
    if isinstance(active_id,bool) or not isinstance(active_id,int) or active_id < 0:
        raise RuntimeError("Malformed active Cartesian action id")
    if active_id and active_id not in owned_ids:
        raise RuntimeError(
            "Active Cartesian execution is not owned by this client: "
            f"action_id={active_id}, seq={status.get('action_seq')}, "
            f"braking={status.get('cartesian_braking')}, trajectory_active={status.get('trajectory_active')}. "
            "控制端仍保留上一轮动作/停止状态，必须先重启终端2，仅重启终端4无效")
    check_gripper_feedback(state,gripper_timeout,now())
    return status


def _valid_age(age: float, limit: float) -> bool:
    return np.isfinite(age) and -.1 <= age <= limit


def _shutdown_brake(sub, pusher, actions: np.ndarray, policy_dt: float, diagnostic) -> None:
    """Submit an explicit brake, independently of stale measured feedback.

    Its timestamp is command issue time; targets are ignored by the server.
    The feedback remains useful only to acknowledge that the stop was adopted.
    """
    try:
        action_id = time.time_ns()//1000
        chunk = CartesianActionChunk(actions.copy(),now(),policy_dt,action_id,stop_requested=True)
        pusher.send(chunk)
        diagnostic.emit("cartesian_exit_brake_sent",action_id=action_id)
        deadline = time.monotonic()+.5
        while time.monotonic()<deadline:
            state = sub.latest()
            if state is not None and (state.execution_status or {}).get("action_id")==action_id:
                logging.info("Cartesian exit brake acknowledged")
                diagnostic.emit("cartesian_exit_brake_acknowledged",action_id=action_id)
                return
            time.sleep(.005)
        logging.warning("Cartesian exit brake acknowledgement timed out; inspect robot terminal")
        diagnostic.emit("cartesian_exit_brake_ack_timeout",action_id=action_id)
    except Exception as error:
        logging.warning("Cannot submit Cartesian exit brake: %s",error)
        diagnostic.emit("cartesian_exit_brake_failed",error=str(error))


def run(args: argparse.Namespace) -> None:
    for key in ["request_hz","max_chunk_age","state_timeout","gripper_state_timeout","camera_frame_timeout"]:
        value = getattr(args,key)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if args.max_chunk_age > .5 or args.gripper_state_timeout > 1:
        raise ValueError("Maximum Cartesian age is 0.5s and gripper timeout is 1s")
    contract = load_cartesian_contract(args.dataset)
    orientation_limits = OrientationLimits(
        max_start_angle_deg=getattr(args,"max_orientation_start_deg",5.),
        max_step_angle_deg=getattr(args,"max_orientation_step_deg",5.),
        max_replan_angle_deg=getattr(args,"max_orientation_replan_deg",5.),
        replan_window_sec=getattr(args,"orientation_replan_window_sec",.5))
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    diagnostic = DiagnosticLog(args.diagnostic_log,args.diagnostic_image_every)
    policy = sub = pusher = front = wrist = None
    last_sent_actions = None
    previous_actions = previous_capture_ts = None
    owned_ids: set[int] = set()
    horizon, policy_dt = 50, 1/15
    try:
        diagnostic.emit("cartesian_session_start",arguments=vars(args),pose_contract=contract,
                        model_action_space="absolute_cartesian_pose",execution_action_space="absolute_cartesian_pose",
                        reference_backend="cartesian_otg",controller_mode="cartesian",
                        queue_mode="direct_suffix",rtc_enabled=False,ema_applied=False,
                        orientation_limits=vars(orientation_limits),
                        camera_timestamp_kind="host_monotonic_receive_after_read")
        policy = websocket_client_policy.WebsocketClientPolicy(args.policy_host,args.policy_port)
        metadata = policy.get_server_metadata()
        horizon,policy_dt = validate_cartesian_metadata(metadata)
        expected_precision = getattr(args, "policy_expected_precision", None)
        if expected_precision is not None and metadata.get("precision") != expected_precision:
            raise ValueError(f"Remote policy precision {metadata.get('precision')!r}, expected {expected_precision!r}")
        force_refresh = getattr(args, "policy_force_refresh", False)
        policy_request_controls(metadata, 1, force_refresh=force_refresh)
        # H50 remains compatible with existing controllers. H15 must be
        # explicitly supported before inference or a single command is sent.
        required_horizon = horizon if horizon == 15 and not args.no_send else None
        diagnostic.emit("cartesian_policy_connected",metadata=metadata)
        sub = RobotStateSubscriber(args.robot_ip)
        # Establish controller readiness before opening cameras or a command
        # sender. A previous session's stop remains latched until server restart.
        deadline = time.monotonic()+10
        while True:
            state = sub.latest()
            if state is not None:
                try:
                    check_cartesian_robot_state(state,args.state_timeout,args.gripper_state_timeout,owned_ids,
                                                required_horizon=required_horizon)
                except GripperFeedbackUnavailable:
                    pass
                else:
                    break
            if time.monotonic()>deadline:
                raise TimeoutError("Waiting for direct Cartesian server / fresh measured gripper state; "
                                   "请先启动或检查终端2")
            time.sleep(.05)
        devices = validate_camera_pair(args.front_camera,args.wrist_camera)
        diagnostic.emit("cartesian_camera_preflight",devices=devices)
        if not args.no_send:
            pusher = ActionPusher(args.robot_ip)
            pusher.bound_send(1000)
        width,height,fps = ZED_UVC_MODES[args.camera_mode]
        front = ZedStream(args.front_camera,width,height,fps,args.camera_eye,args.camera_fourcc)
        wrist = ZedStream(args.wrist_camera,width,height,fps,args.camera_eye,args.camera_fourcc)
        deadline = time.monotonic()+10
        while True:
            state = sub.latest()
            if state is not None and front.latest() is not None and wrist.latest() is not None:
                try:
                    check_cartesian_robot_state(state,args.state_timeout,args.gripper_state_timeout,owned_ids,
                                                required_horizon=required_horizon)
                except GripperFeedbackUnavailable:
                    pass
                else:
                    break
            if time.monotonic()>deadline:
                raise TimeoutError("Waiting for both cameras / direct Cartesian server / fresh measured gripper state")
            time.sleep(.05)
        capture = CaptureArgs(front_transform=args.front_transform,wrist_transform=args.wrist_transform)
        request_id = 0
        while True:
            round_start = time.monotonic()
            state = sub.latest()
            status = check_cartesian_robot_state(state,args.state_timeout,args.gripper_state_timeout,owned_ids,
                                                required_horizon=required_horizon)
            camera_frames = {"front":front.latest_with_timestamp(),"wrist":wrist.latest_with_timestamp()}
            camera_now = time.monotonic()
            camera_ages = {name:None if stamp is None else camera_now-stamp
                           for name,(_,stamp) in camera_frames.items()}
            camera_info = {f"{name}_image_age_ms":None if age is None else age*1000
                           for name,age in camera_ages.items()}
            camera_info["camera_frame_timeout_seconds"] = args.camera_frame_timeout
            invalid_cameras = [name for name,(frame,_) in camera_frames.items()
                               if frame is None or camera_ages[name] is None or
                               not np.isfinite(camera_ages[name]) or
                               not 0 <= camera_ages[name] <= args.camera_frame_timeout]
            if invalid_cameras:
                diagnostic.emit("cartesian_camera_input_rejected",request_id=request_id+1,
                                invalid_cameras=invalid_cameras,**camera_info)
                raise RuntimeError(f"Stale or missing camera input: {', '.join(invalid_cameras)}; "
                                   "stopping Cartesian inference and requesting an exit brake if active")
            front_image,wrist_image = camera_frames["front"][0],camera_frames["wrist"][0]
            element = build_element(front_image,wrist_image,state,args.prompt,capture)
            element["action_space"] = "absolute_cartesian_pose"
            request_id += 1
            controls = policy_request_controls(metadata, request_id, force_refresh=force_refresh)
            element.update(controls)
            images = diagnostic.save_inputs(request_id,element)
            diagnostic.emit("cartesian_request_start",request_id=request_id,capture_ts=state.capture_ts,
                active_action_id=status.get("action_id",0),image_files=images,
                raw_hardware_joints_rad=state.joint_position,
                model_input_joints_rad=element["observation/joint_position"],
                measured_gripper_closed_fraction=state.gripper_position_normalized,**camera_info,
                model_action_space="absolute_cartesian_pose",execution_action_space="absolute_cartesian_pose",
                reference_backend="cartesian_otg",controller_mode="cartesian",
                queue_mode="direct_suffix",rtc_enabled=False,ema_applied=False)
            diagnostic.emit("cartesian_policy_request_controls",request_id=request_id,
                            controls=controls,precision=metadata.get("precision"),
                            cache_frames=metadata.get("cache_frames"))
            started = time.monotonic()
            result = policy.infer(element)
            infer_ms = (time.monotonic()-started)*1000
            response_info = policy_response_diagnostics(result,infer_ms)
            diagnostic.emit("cartesian_policy_response",request_id=request_id,**response_info)
            check_cartesian_robot_state(sub.latest(),args.state_timeout,args.gripper_state_timeout,owned_ids,
                                        required_horizon=required_horizon)
            age = now()-state.capture_ts
            if not _valid_age(age,args.max_chunk_age):
                diagnostic.emit("cartesian_stale_chunk_dropped",request_id=request_id,stage="after_inference",
                                age_seconds=age,infer_ms=infer_ms)
                logging.warning("Drop stale Cartesian output: age=%.3fs (warmup never sends actions)",age)
                if last_sent_actions is not None:
                    raise RuntimeError("Cartesian inference became stale during execution; requesting an exit brake")
                continue
            raw = np.asarray(result["actions"])
            normal_info = None
            try:
                normalized,normal_info = normalize_cartesian_actions(raw,contract,horizon)
                reference_state = sub.latest()
                check_cartesian_robot_state(reference_state,args.state_timeout,args.gripper_state_timeout,owned_ids,
                                            required_horizon=required_horizon)
                orientation_info = validate_orientation_plan(normalized,
                    reference_quaternion=flange_quaternion_from_state(reference_state),
                    capture_ts=state.capture_ts,now_ts=now(),policy_dt=policy_dt,
                    previous_actions=previous_actions,previous_capture_ts=previous_capture_ts,
                    limits=orientation_limits)
                orientation_info["reference_state_capture_ts"] = reference_state.capture_ts
                orientation_info["reference_frame"] = "measured_EE_rotation_times_inverse_F_T_EE_rotation"
            except Exception as error:
                diagnostic.emit("cartesian_output_rejected",request_id=request_id,error=str(error),
                                raw_cartesian_actions=raw,stage="pose_validation",
                                normalization=normal_info,
                                orientation_validation=getattr(error,"metrics",None))
                raise
            check_cartesian_robot_state(sub.latest(),args.state_timeout,args.gripper_state_timeout,owned_ids,
                                        required_horizon=required_horizon)
            ready_age = now()-state.capture_ts
            if not _valid_age(ready_age,args.max_chunk_age):
                diagnostic.emit("cartesian_stale_chunk_dropped",request_id=request_id,stage="before_send",
                                age_seconds=ready_age,infer_ms=infer_ms)
                if last_sent_actions is not None:
                    raise RuntimeError("Cartesian output processing became stale; requesting an exit brake")
                continue
            action_id = time.time_ns()//1000
            chunk = CartesianActionChunk(normalized,state.capture_ts,policy_dt,action_id)
            # Validate identical protocol in preview, before any possible send.
            chunk.to_msg()
            if not args.no_send:
                pusher.send(chunk)
                last_sent_actions = normalized.copy()
                owned_ids.add(action_id)
                if len(owned_ids)>16:
                    owned_ids.remove(min(owned_ids))
            previous_actions,previous_capture_ts = normalized.copy(),state.capture_ts
            diagnostic.emit("cartesian_chunk_preview" if args.no_send else "cartesian_chunk_sent",
                request_id=request_id,action_id=action_id,capture_ts=state.capture_ts,
                policy_dt=policy_dt,infer_ms=infer_ms,state_age_ms=ready_age*1000,
                first_unexpired_row_at_send=max(0,int(np.floor(ready_age/policy_dt))),
                raw_cartesian_actions=raw,normalized_cartesian_actions=normalized,
                transmitted_cartesian_actions=normalized,normalization=normal_info,
                orientation_validation=orientation_info,
                original_observation_joints_rad=state.joint_position,
                **response_info,
                model_action_space="absolute_cartesian_pose",execution_action_space="absolute_cartesian_pose",
                reference_backend="cartesian_otg",controller_mode="cartesian",
                queue_mode="direct_suffix",rtc_enabled=False,ema_applied=False)
            logging.info("Cartesian chunk %s: N=%d rtt=%.1fms server_ms=%s reused=%s age=%.1fms queue=direct_suffix send=%s",
                         action_id,horizon,infer_ms,response_info["server_infer_ms"],
                         response_info["policy_reused"],ready_age*1000,not args.no_send)
            if args.display:
                cv2.imshow("Cartesian: front",cv2.cvtColor(front_image,cv2.COLOR_RGB2BGR))
                cv2.imshow("Cartesian: wrist",cv2.cvtColor(wrist_image,cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1)&0xFF==ord("q"):
                    break
            remaining=1/args.request_hz-(time.monotonic()-round_start)
            if remaining>0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        logging.info("Cartesian client interrupted")
    except BaseException as error:
        diagnostic.emit("cartesian_session_error",error=str(error),exception_type=type(error).__name__)
        raise
    finally:
        if last_sent_actions is not None and sub is not None and pusher is not None:
            _shutdown_brake(sub,pusher,last_sent_actions,policy_dt,diagnostic)
        for resource in [front,wrist,sub,pusher]:
            if resource is not None:
                resource.close()
        if policy is not None:
            policy._ws.close()
        if args.display:
            cv2.destroyAllWindows()
        diagnostic.emit("cartesian_session_end")
        diagnostic.close()


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip",default="127.0.0.1")
    parser.add_argument("--policy-host",default="127.0.0.1")
    parser.add_argument("--policy-port",type=int,default=8013)
    parser.add_argument("--policy-expected-precision",choices=("bf16","int8"),
                        help="Require the remote service to advertise the intended precision")
    parser.add_argument("--policy-force-refresh",action="store_true",
                        help="FlashRT only: refresh KV for every request instead of server cache reuse")
    parser.add_argument("--dataset",type=Path,default=DATASET)
    parser.add_argument("--prompt",default="Insert the red block into the green block")
    parser.add_argument("--front-camera",default="/dev/video0")
    parser.add_argument("--wrist-camera",default="/dev/video2")
    parser.add_argument("--camera-mode",choices=sorted(ZED_UVC_MODES),default="HD720")
    parser.add_argument("--camera-eye",choices=["LEFT","RIGHT","FULL"],default="LEFT")
    parser.add_argument("--camera-fourcc",default="YUYV")
    parser.add_argument("--front-transform",choices=["none","flip180","hflip","vflip"],default="none")
    parser.add_argument("--wrist-transform",choices=["none","flip180","hflip","vflip"],default="none")
    parser.add_argument("--request-hz",type=float,default=3.)
    parser.add_argument("--state-timeout",type=float,default=.25)
    parser.add_argument("--gripper-state-timeout",type=float,default=.25)
    parser.add_argument("--camera-frame-timeout",type=float,default=.25,
                        help="Maximum host frame-receive age at input capture; not hardware exposure time")
    parser.add_argument("--max-chunk-age",type=float,default=.5)
    parser.add_argument("--max-orientation-start-deg",type=float,default=5.)
    parser.add_argument("--max-orientation-step-deg",type=float,default=5.)
    parser.add_argument("--max-orientation-replan-deg",type=float,default=5.)
    parser.add_argument("--orientation-replan-window-sec",type=float,default=.5)
    parser.add_argument("--diagnostic-log")
    parser.add_argument("--diagnostic-image-every",type=int,default=3)
    parser.add_argument("--no-send",action="store_true")
    parser.add_argument("--display",action="store_true")
    run(parser.parse_args())


if __name__=="__main__":
    main()
