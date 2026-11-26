"""Single-sender FR3 rollout with independent Xbox input and VLA inference.

The ordinary Cartesian inference client is intentionally not modified. This
adapter requires the dedicated ownership-aware C++ executable.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "examples/fr3_realtime"))
from cartesian_action_plan import CartesianActionChunk, load_cartesian_contract, normalize_cartesian_actions, validate_cartesian_metadata
from cartesian_orientation import OrientationLimits, flange_quaternion_from_state, validate_orientation_plan
from camera_preflight import validate_camera_pair
from diagnostic_log import DiagnosticLog
from gripper_feedback import check_gripper_feedback
from inference_client import CaptureArgs, build_element
from streams import RobotStateSubscriber, ZedStream
from examples.fr3_rlt_base40k.control import ControlSession, reference_flange, measured_flange, integrate_twist
from examples.fr3_rlt_base40k.xbox import Xbox, AxisFilter
from examples.fr3_rlt_base40k.preview import CameraPreview
from examples.fr3_rlt_base40k.contract import source_fingerprint, owned_path
from examples.fr3_rlt_base40k.reset_control import ResetCoordinator, LocalControlServer

CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"
PROTOCOL = "fr3_base40k_rlt_v1"


def validate_base_policy_metadata(metadata):
    """Refuse other models and old-token services before ownership or motion."""
    horizon, dt = validate_cartesian_metadata(metadata)
    expected = {"initialization_model": "pi05_base", "action_horizon": 50,
                "rlt_protocol": PROTOCOL, "rlt_config_name": CONFIG_NAME}
    for key, wanted in expected.items():
        if metadata.get(key) != wanted:
            raise RuntimeError(f"Base40k RLT policy contract mismatch {key}: {metadata.get(key)!r} != {wanted!r}")
    if horizon != 50 or abs(dt-1/15) > 1e-8:
        raise RuntimeError("Base40k RLT requires H50 / 15Hz")
    if not isinstance(metadata.get("rlt_source_id"), str) or not metadata["rlt_source_id"]:
        raise RuntimeError("Base40k RLT source identity is missing")
    return horizon, dt



class Journal:
    """Master diagnostics plus atomically finalized, one-episode replay files."""
    def __init__(self,directory):
        self.directory = Path(directory)
        self.master = DiagnosticLog(self.directory/"rollout.jsonl",1)
        self.episode = None
        self.episode_index = 0
        self.observation_index = 0
        self.contract = {}

    def emit(self,event,**fields):
        if event=="session_start":
            self.contract = {key:fields["metadata"].get(key,"") for key in ("rlt_source_id","rlt_token_id")}
            (self.directory/"rlt_contract.json").write_text(__import__("json").dumps(self.contract,indent=2))
        if event=="episode_start":
            if self.episode is not None:
                raise RuntimeError("Cannot overlap replay episodes")
            self.episode_index += 1
            self.pending_path = self.directory/"episodes"/f"episode_{self.episode_index:04d}.pending"
            self.episode = DiagnosticLog(self.pending_path)
            fields["contract"] = self.contract
        if event=="decision":
            fields["contract"] = self.contract
        self.master.emit(event,**fields)
        if not self.master.enabled:
            raise OSError("RLT master journal failed; stop instead of collecting untraceable actions")
        if self.episode:
            self.episode.emit(event,**fields)
            if not self.episode.enabled:
                raise OSError("RLT episode journal failed; unfinished replay remains pending")
            if event=="episode_end":
                self.episode.close()
                self.pending_path.rename(self.pending_path.with_suffix(".jsonl"))
                self.episode = None

    def save_inputs(self,*args):
        return self.master.save_inputs(*args)

    def store_observation(self,obs,state,current_proprio):
        """Lossless model input for offline feature backfill; never rejuvenate clocks."""
        self.observation_index += 1
        directory = self.directory/"observations"
        directory.mkdir(exist_ok=True)
        path = directory/f"observation_{self.observation_index:07d}.npz"
        temporary = path.with_suffix(".pending")
        with temporary.open("wb") as f:
            np.savez_compressed(f,front=obs["observation/exterior_image_1_left"],
                                wrist=obs["observation/wrist_image_left"],
                                joints=obs["observation/joint_position"],
                                gripper=obs["observation/gripper_position"],
                                proprio=current_proprio,prompt=np.asarray(obs["prompt"]),
                                capture_ts=np.asarray(state.capture_ts))
        temporary.rename(path)
        return str(path.resolve())

    def close(self):
        if self.episode:
            self.episode.close()  # Incomplete .pending files are never trained.
        self.master.close()


def proprio(state):
    from examples.fr3_rlt_base40k.actor import build_proprio
    from scipy.spatial.transform import Rotation
    status = state.execution_status
    c = status["rlt_control"]
    raw = np.r_[np.asarray(state.joint_position).copy(),state.gripper_position_normalized]
    raw[6] -= np.pi/4
    ee = np.asarray(c["reference_pose_ee"]).reshape(4,4,order="F")
    ref = np.r_[ee[:3,3], Rotation.from_matrix(ee[:3,:3]).as_quat()]
    phase = float(c["phase_sec"])
    age = float(c["adoption_elapsed_sec"])
    return build_proprio(raw, ref, c["reference_chart_velocity"], c["reference_chart_acceleration"],
                          max(0.,phase), max(0.,age), bool(status.get("cartesian_braking")))


def check_state(state, session=None):
    if state is None or not -.1 <= time.time()-state.capture_ts <= .25:
        raise RuntimeError("Robot state missing/stale; braking required")
    status = state.execution_status or {}
    for key,value in {"action_space":"absolute_cartesian_pose", "controller_mode":"cartesian",
                      "cartesian_reference_backend":"cartesian_otg"}.items():
        if status.get(key) != value:
            raise RuntimeError(f"RLT execution contract mismatch: {key}")
    if status.get("controller_supported_horizons") != [50]:
        raise RuntimeError("Base40k controller must support H50 only")
    if status.get("control_error"):
        raise RuntimeError("Robot reported control_error")
    control=status.get("rlt_control",{})
    for key,expected_type in (("planner_recovery_count",int),("planner_last_error_code",int),
                              ("planner_recovery_hold",bool)):
        if type(control.get(key)) is not expected_type:
            raise RuntimeError("RLT controller lacks planner-recovery feedback; 请重新编译并重启终端2")
    if control["planner_recovery_count"]<0:
        raise RuntimeError("RLT planner-recovery counter must be nonnegative")
    check_gripper_feedback(state,.25,time.time())
    if session:
        session.observe(status)
    elif status.get("rlt_control",{}).get("version") != "fr3_base40k_rlt_v1":
        raise RuntimeError("Start the RLT-specific controller, not the ordinary Cartesian controller")
    return status


class Sender:
    """Only the main control thread owns this socket."""
    def __init__(self, host):
        import zmq
        self.zmq = zmq
        self.thread_id = threading.get_ident()
        self.socket = zmq.Context.instance().socket(zmq.PUSH)
        self.socket.setsockopt(zmq.SNDHWM,8)
        self.socket.setsockopt(zmq.SNDTIMEO,20)
        self.socket.setsockopt(zmq.LINGER,0)
        self.socket.connect(f"tcp://{host}:5576")

    def send(self, packet):
        import msgpack
        if threading.get_ident() != self.thread_id:
            raise RuntimeError("Only the ownership/control thread may send robot commands")
        self.socket.send(msgpack.packb(packet,use_bin_type=True))

    def close(self):
        self.socket.close()


def request_is_current(request,session,*,episode,pending):
    """A recovered epoch may reuse an unadopted reservation; count fences it."""
    return (episode and pending is None and request["epoch"]==session.epoch
            and request["owner"]==session.owner
            and request["planner_recovery_count"]==session.planner_recovery_count)


class PolicyWorker:
    """A hung/compiling model never blocks RB polling or lease heartbeats."""
    def __init__(self, host, port, actor_path, cartesian_contract):
        self.requests, self.results = queue.Queue(1), queue.Queue()
        self.metadata, self.error = None, None
        self.stop = threading.Event()
        self.actor_path = actor_path
        self.cartesian_contract = cartesian_contract
        self.thread = threading.Thread(target=self._run,args=(host,port),daemon=True,name="rlt-policy-worker")
        self.thread.start()

    def _run(self,host,port):
        try:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy
            policy = WebsocketClientPolicy(host,port)
            metadata = policy.get_server_metadata()
            h,_ = validate_cartesian_metadata(metadata)
            validate_base_policy_metadata(metadata)
            expected_source = source_fingerprint(REPO / "checkpoints/base40k/39999")["id"]
            if metadata["rlt_source_id"] != expected_source:
                raise RuntimeError("Base40k RLT service source differs from this sealed checkpoint")
            actor = None
            if self.actor_path:
                from examples.fr3_rlt_base40k.actor import ResidualPolicy
                contract = {key:metadata[key] for key in ("rlt_source_id","rlt_token_id")}
                actor = ResidualPolicy.load(self.actor_path,expected_contract=contract)
                if not metadata.get("rlt_features_ready"):
                    raise RuntimeError("Actor requires a trained matching token encoder")
            self.metadata = metadata
            actor_episode = None
            while not self.stop.is_set():
                try:
                    request = self.requests.get(timeout=.1)
                except queue.Empty:
                    continue
                if self.actor_path and request["episode_index"] != actor_episode:
                    actor = ResidualPolicy.load(self.actor_path,expected_contract=contract)
                    actor_episode = request["episode_index"]
                begin = time.monotonic()
                result = policy.infer(request["obs"])
                actions,_ = normalize_cartesian_actions(result["actions"],self.cartesian_contract,50)
                result["raw_actions"] = result["actions"]
                result["actions"] = actions.copy()
                source = "BASE"
                if request["critical"] and request["owner"]=="policy" and actor is not None:
                    actions = actor.predict(result["z_rl"],request["proprio"],actions)
                    source = "RL"
                self.results.put(dict(request=request,result=result,actions=actions,source=source,
                                      actor_version=actor.version if actor else 0,
                                      infer_ms=(time.monotonic()-begin)*1000))
        except Exception as error:
            self.error = error


class Keyboard:
    def __init__(self):
        self.events = queue.Queue()
        threading.Thread(target=self._read,daemon=True,name="rlt-keyboard").start()

    def _read(self):
        for line in sys.stdin:
            self.events.put(line.strip().lower())

    def drain(self):
        result = set()
        while True:
            try:
                result.add(self.events.get_nowait())
            except queue.Empty:
                return result


def shutdown_stop(sender,sub,session,log):
    """Stop with servo-confirmed ownership, including a pending handoff race."""
    deadline = time.monotonic()+.4
    while time.monotonic()<deadline:
        state = sub.latest() if sub else None
        control = (state.execution_status or {}).get("rlt_control",{}) if state else {}
        if control.get("session_id")==session.session_id:
            if control.get("stop_latched"):
                log.emit("exit_stop_acknowledged",timestamp=state.capture_ts)
                return True
            packet = session.packet("stop")
            packet.update(epoch=control["epoch"],owner=control["owner"])
            sender.send(packet)
            log.emit("exit_stop_sent",epoch=packet["epoch"],command_id=packet["command_id"])
        time.sleep(.03)
    log.emit("exit_stop_ack_timeout",lease_brake_still_enforced=True)
    logging.warning("Exit stop not acknowledged; inspect controller. Ownership lease still expires and brakes.")
    return False


def run(args):
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    # Import JAX/Flax before claiming a 250ms ownership lease. Even base-only
    # collection needs the shared normalized execution-state representation.
    from examples.fr3_rlt_base40k.actor import build_proprio as _warm_proprio_import
    if not .5 <= args.request_hz <= 3 or not 0 < args.linear_speed <= .05 or not 0 < args.angular_speed <= .3:
        raise ValueError("Request Hz must be .5..3; manual speed <= .05m/s and .3rad/s")
    if args.no_gamepad and not args.no_send:
        raise ValueError("--no-gamepad is preview-only")
    orientation_limits = OrientationLimits(
        max_start_angle_deg=args.max_orientation_start_deg,
        max_step_angle_deg=args.max_orientation_step_deg,
        max_replan_angle_deg=args.max_orientation_replan_deg,
        replan_window_sec=args.orientation_replan_window_sec)
    contract = load_cartesian_contract(args.dataset)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True,exist_ok=False)
    log = Journal(run_dir)
    # Contract fields will be tightened to exact token/model hashes below.
    policy = PolicyWorker(args.policy_host,args.policy_port,args.actor,contract)
    sub = sender = xbox = front = wrist = preview = local_control = None
    reset = ResetCoordinator()
    session = ControlSession()
    claimed = False
    episode, critical, source = False, False, "BASE"
    auto_mode = False
    decision_by_id, observed_action = {}, None
    request_count, in_flight = 0, False
    previous_actions = previous_stamp = None
    human_anchor = None
    resume_after = float("inf")
    planner_hold = False
    rb_rearm_required = False
    initial_preview_keys=set()
    keyboard = Keyboard()
    try:
        deadline = time.monotonic()+180
        while policy.metadata is None:
            if policy.error:
                raise policy.error
            if time.monotonic()>deadline:
                raise TimeoutError("RLT feature policy unavailable")
            time.sleep(.05)
        log.emit("session_start",arguments=vars(args),metadata=policy.metadata,session_id=session.session_id,
                 orientation_limits=vars(orientation_limits),display_enabled=args.display)
        sub = RobotStateSubscriber(args.robot_host)
        deadline = time.monotonic()+10
        while sub.latest() is None:
            if time.monotonic()>deadline:
                raise TimeoutError("Start RLT controller first")
            time.sleep(.02)
        state = sub.latest()
        check_state(state,session if not args.no_send else None)
        if not args.no_gamepad:
            xbox = Xbox(args.xbox_device)
            time.sleep(.05)
            snap = xbox.latest()
            if snap.buttons or any(abs(v)>.1 for v in snap.axes.values()):
                raise RuntimeError("Release all gamepad controls before startup")
            logging.info("Xbox: %s",xbox.name)
        validate_camera_pair(args.front_camera,args.wrist_camera)
        front,wrist = ZedStream(args.front_camera),ZedStream(args.wrist_camera)
        deadline = time.monotonic()+10
        while any(camera.latest() is None for camera in (front,wrist)):
            if time.monotonic()>deadline:
                raise TimeoutError("Waiting for two fresh camera frames")
            time.sleep(.02)
        if args.display:
            preview=CameraPreview()
            initial_preview_keys=preview.poll(front,wrist,"READY: waiting for START / o")
            if "q" in initial_preview_keys:
                return
            logging.info("双相机预览已开启：左 FRONT，右 WRIST；窗口按 o 开始，q/ESC 退出")
        if not args.no_send:
            sender = Sender(args.robot_host)
            # The extra reset command talks only to this already-running
            # control owner. It never claims another FCI/ZMQ connection.
            local_control = LocalControlServer(getattr(args,"control_socket",None) or REPO/"run/control.sock")
        pending = None

        last_request = 0.
        def handoff(owner):
            nonlocal pending, previous_actions, previous_stamp, source, human_anchor, last_request
            if human_anchor is not None:
                log.emit("segment_end",decision_id=human_anchor,timestamp=sub.latest().capture_ts,reason="ownership_handoff")
            packet = session.packet("handoff",owner=owner,lease_sec=.25)
            if sender:
                sender.send(packet)
                pending = packet
            log.emit("handoff_requested",**packet)
            previous_actions = previous_stamp = None
            human_anchor = None
            last_request = 0.
            source = "HUMAN" if owner=="human" else "BASE"

        def request_reset(control, origin):
            nonlocal critical, auto_mode, previous_actions, previous_stamp, resume_after
            nonlocal planner_hold, manual_pose, manual_anchor, last_request
            reset.begin(control,episode=episode,can_send=sender is not None)
            # A fresh hold epoch fences old queued/in-flight policy output.
            handoff("hold")
            critical = auto_mode = planner_hold = False
            previous_actions = previous_stamp = None
            manual_pose = manual_anchor = None
            resume_after = float("inf")
            last_request = 0.
            filt.reset()
            log.emit("reset_requested",timestamp=state.capture_ts,epoch=session.epoch,
                     origin=origin,target_id="insert_123eps_episode109_start_v1")
            logging.info("复位已请求：制动→开爪→上升5cm→返回insert初态；完成后按START开始下一条")

        if sender:
            handoff("hold")
            claimed = True
        last_heartbeat, last_teleop, last_trace, last_request = 0.,0.,0.,0.
        last_buttons, manual_pose, manual_anchor = frozenset(),None,None
        filt = AxisFilter()
        logging.info("Ready: START/o starts auto; idle RB/m starts manual-only; RB hold takes over; LB/c insertion phase; Y/s success; X/f failure; B/r reset insert start; Back/p pause/cancel reset; q exits")
        logging.info("姿态角差限制：起始 %.1f° / 步间 %.1f° / 重规划 %.1f°；按 START 或输入 o 回车开始自动运行",
                     orientation_limits.max_start_angle_deg,orientation_limits.max_step_angle_deg,
                     orientation_limits.max_replan_angle_deg)
        while True:
            cycle = time.monotonic()
            state = sub.latest()
            status = check_state(state,session if sender else None)
            control = status["rlt_control"]
            if policy.error:
                raise policy.error
            snap = xbox.latest() if xbox else None
            buttons = snap.buttons if snap else frozenset()
            pressed = buttons-last_buttons
            last_buttons = buttons
            recovery = session.take_recovery()
            if recovery is not None:
                # The server already invalidated old motion ownership. Keep
                # the episode and journal alive, but never replay a returned
                # prediction or resume simply because RB is still pressed.
                if human_anchor is not None:
                    log.emit("segment_end",decision_id=human_anchor,timestamp=state.capture_ts,
                             reason="planner_recovery_hold")
                human_anchor = None
                pending = None
                previous_actions = previous_stamp = None
                resume_after = float("inf")
                last_request = 0.
                manual_pose = manual_anchor = None
                filt.reset()
                planner_hold = True
                rb_rearm_required = "rb" in buttons
                log.emit("planner_recovery_hold",timestamp=state.capture_ts,epoch=session.epoch,
                         planner_recovery_count=recovery["planner_recovery_count"],
                         planner_last_error_code=recovery["planner_last_error_code"],
                         critical=critical,episode_preserved=episode)
                logging.warning("同步求解保护保持：采集继续。请先松RB，再按RB恢复人工；按START或o恢复自动")
            if rb_rearm_required and "rb" not in buttons:
                rb_rearm_required = False
            keys = keyboard.drain() | initial_preview_keys
            initial_preview_keys.clear()
            if preview:
                mode = "IDLE" if not episode else "AUTO" if auto_mode else "MANUAL ONLY"
                mode += f" / {session.owner} / insertion={critical}"
                if reset.active:
                    mode = f"RESET: {reset.phase} (Back/p cancels)"
                elif reset.phase in {"complete","failed","cancelled"}:
                    mode = f"RESET {reset.phase}: START/o next | "+mode
                if planner_hold:
                    mode = "PLANNER HOLD: release RB then RB; START/o resumes auto | " + mode
                keys |= preview.poll(front,wrist,mode)
            if "q" in keys:
                break
            if pending and (control.get("session_id")==session.session_id and
                    control.get("epoch")==session.epoch and control.get("owner")==session.owner and
                    control.get("last_command_id",0)>=pending["command_id"]):
                log.emit("handoff_acknowledged",epoch=session.epoch,owner=session.owner,timestamp=state.capture_ts)
                pending = None
                if session.owner=="human":
                    manual_pose = reference_flange(state)
                    manual_anchor = measured_flange(state)
                    filt.reset()
            if sender and cycle-last_heartbeat >= .05:
                # Do not heartbeat a handoff before its first adoption; retry
                # is unnecessary on the reliable local command connection.
                if pending is None:
                    sender.send(session.packet("heartbeat"))
                elif time.time()-pending["sent_ts"] > .20:
                    raise TimeoutError("RLT handoff not acknowledged within 200ms")
                last_heartbeat = cycle
            # Accept reset requests in the same main thread that owns Sender.
            if local_control:
                for request in local_control.pending():
                    if request.expired:
                        request.reply(False,error="复位命令已过期，未执行")
                        continue
                    try:
                        if request.command == "reset":
                            request_reset(control,"local_command")
                            request.reply(True,message="复位请求已提交；查看终端4或status获取阶段",reset=reset.status())
                        elif request.command == "cancel":
                            if not reset.active:
                                raise ValueError("当前没有进行中的复位")
                            reset.cancel()
                            handoff("hold")
                            request.reply(True,message="复位取消已请求，等待控制端制动确认",reset=reset.status())
                    except ValueError as error:
                        request.reply(False,error=str(error))
                local_control.update(state="resetting" if reset.active else "episode" if episode else "idle",
                                     episode_active=episode,reset=reset.status())
            if "b" in pressed or "r" in keys:
                try:
                    request_reset(control,"gamepad_b" if "b" in pressed else "keyboard_r")
                except ValueError as error:
                    log.emit("reset_request_rejected",error=str(error),timestamp=state.capture_ts)
                    logging.info("复位未执行：%s",error)
            if reset.active and ("start" in pressed or "o" in keys or "rb" in pressed or "m" in keys):
                logging.info("复位进行中(%s)，完成或取消确认后再开始下一条",reset.phase)
            if ("rb" in pressed or "m" in keys) and not episode and not reset.active:
                episode,critical,auto_mode = True,False,False
                log.emit("episode_start",timestamp=state.capture_ts,mode="manual_only")
                logging.info("Manual-only episode: RB moves, release holds; X ends it")
            if ("start" in pressed or "o" in keys) and not episode and not reset.active:
                episode = True
                critical = False
                auto_mode = True
                log.emit("episode_start",timestamp=state.capture_ts)
                handoff("policy")
                last_request = 0.
                planner_hold = False
            elif ("start" in pressed or "o" in keys) and episode and planner_hold:
                if "rb" in buttons or rb_rearm_required or pending is not None:
                    logging.info("保护保持中：先松开RB并等待交接确认，再按START或o恢复自动")
                else:
                    auto_mode = True
                    planner_hold = False
                    handoff("policy")
                    logging.info("已明确恢复自动策略；使用新鲜观测重新推理")
            elif ("start" in pressed or "o" in keys) and not auto_mode and not reset.active:
                logging.info("当前是纯人工 episode；先按 X 或 f 结束，再按 START / o 开始自动运行")
            if episode and ("lb" in pressed or "c" in keys):
                critical = not critical
                log.emit("critical_phase_changed",enabled=critical,timestamp=state.capture_ts)
                # A phase switch invalidates both the active plan and any
                # in-flight RL result. Merely changing a Python flag is unsafe.
                handoff(session.owner)
                last_request = 0.
                logging.info("Insertion RL gate: %s",critical)
            if episode and ("y" in pressed or "x" in pressed or keys & {"s","f"}):
                success = "y" in pressed or "s" in keys
                # A final real sample closes the last learning interval.
                emit_execution(log,state,decision_by_id,human_anchor)
                log.emit("episode_end",timestamp=state.capture_ts,success=success,done=True,
                         reason="human_success" if success else "human_failure")
                episode = critical = False
                handoff("hold")
                logging.info("Episode saved: success=%s; holding, no automatic reset",success)
            if "back" in pressed or "p" in keys:
                if episode:
                    log.emit("episode_end",timestamp=state.capture_ts,success=False,done=False,reason="pause")
                episode = critical = False
                if reset.active:
                    reset.cancel()
                    log.emit("reset_cancel_requested",timestamp=state.capture_ts)
                handoff("hold")
            reset_packet, reset_event = reset.poll(control,session,handoff_pending=pending is not None)
            if reset_packet is not None:
                sender.send(reset_packet)
            if reset_event:
                kind = reset_event.pop("event")
                if reset_event.pop("requires_hold_cancel",False):
                    handoff("hold")
                log.emit(kind,timestamp=state.capture_ts,epoch=session.epoch,**reset_event)
                logging.info("复位状态：%s%s",reset.phase," / "+reset.error if reset.error else "")
            if episode and "rb" in buttons and session.owner!="human" and not rb_rearm_required:
                handoff("human")
                planner_hold = False
                manual_pose = reference_flange(state)
                manual_anchor = measured_flange(state)
                filt.reset()
                last_teleop = cycle
            if episode and session.owner=="human" and "rb" not in buttons:
                handoff("hold")
                resume_after = cycle+.25 if auto_mode else float("inf")
            if episode and session.owner=="hold" and pending is None and "rb" not in buttons and cycle >= resume_after:
                handoff("policy")
                resume_after = float("inf")
                last_request = 0.
            if episode and session.owner=="human" and pending is None and cycle-last_teleop >= 1/15:
                dt = min(.1,cycle-last_teleop)
                manual_pose = integrate_twist(manual_pose,filt.twist(snap.axes,dt,args.linear_speed,args.angular_speed),
                                               dt,reference_flange(state))
                if np.linalg.norm(measured_flange(state)[:3]-manual_anchor[:3]) > .12:
                    raise RuntimeError("Manual takeover displacement exceeded 12cm")
                grip = state.gripper_position_normalized
                # 'hold' needs no gripper command; derive intent from the
                # current commanded state, not held-object physical width.
                grip = float(control.get("target_pose_flange",[*manual_pose,grip])[7])
                if snap.axes.get("lt",0.)>.5:
                    grip = 1.
                if snap.axes.get("rt",0.)>.5:
                    grip = 0.
                intent = "open" if snap.axes.get("rt",0.)>.5 else "close" if snap.axes.get("lt",0.)>.5 else "hold"
                packet = session.packet("teleop",pose=[*manual_pose,grip],gripper_intent=intent)
                if sender:
                    sender.send(packet)
                log.emit("teleop_sent",timestamp=state.capture_ts,epoch=session.epoch,command_id=packet["command_id"],
                         pose_command=np.r_[manual_pose,grip],current_proprio=proprio(state))
                last_teleop = cycle
            action = int(status.get("action_id",0))
            if action != observed_action:
                if observed_action in decision_by_id:
                    log.emit("segment_end",decision_id=observed_action,timestamp=state.capture_ts,reason="replaced_or_handoff")
                if action in decision_by_id:
                    log.emit("adoption",decision_id=action,accepted_ts=state.capture_ts,
                             first_row=status.get("completed_rows",0),epoch=session.epoch)
                observed_action = action
            if episode and cycle-last_trace >= 1/15:
                if control.get("target_source")=="human" and not status.get("cartesian_braking",True):
                    manual_frames = [front.latest_with_timestamp(),wrist.latest_with_timestamp()]
                    if any(image is None or stamp is None or not 0<=time.monotonic()-stamp<=.25 for image,stamp in manual_frames):
                        raise RuntimeError("Fresh images required to record manual corrections")
                    manual_obs = build_element(manual_frames[0][0],manual_frames[1][0],state,args.prompt,CaptureArgs())
                    current = proprio(state)
                    file = log.store_observation(manual_obs,state,current)
                    log.emit("manual_observation",timestamp=state.capture_ts,capture_ts=state.capture_ts,
                             epoch=control["epoch"],command_id=action,observation_file=file,
                             pose_command=control["target_pose_flange"],measured_pose=measured_flange(state),
                             current_proprio=current,target_timestamp=control["target_timestamp"],critical=critical,
                             gripper_intent=control["gripper_intent"],
                             camera_host_receive_monotonic=[stamp for _,stamp in manual_frames])
                emit_execution(log,state,decision_by_id,human_anchor)
                last_trace = cycle
            if episode and session.owner in {"policy","human"} and pending is None and not in_flight and cycle-last_request>=1/args.request_hz:
                frames = [front.latest_with_timestamp(),wrist.latest_with_timestamp()]
                camera_now = time.monotonic()
                if any(frame is None or stamp is None or not 0<=camera_now-stamp<=.25 for frame,stamp in frames):
                    # Never execute using stale camera data; startup frames get
                    # a brief wait while server remains in hold.
                    raise RuntimeError("Both camera frames must be fresh within 250ms")
                obs = build_element(frames[0][0],frames[1][0],state,args.prompt,CaptureArgs())
                obs["action_space"] = "absolute_cartesian_pose"
                request_count += 1
                images = log.save_inputs(request_count,obs)
                request = dict(obs=obs,epoch=session.epoch,critical=critical,capture_ts=state.capture_ts,
                               proprio=proprio(state),request_id=request_count,image_files=images,owner=session.owner,
                               episode_index=log.episode_index,planner_recovery_count=session.planner_recovery_count)
                request["observation_file"] = log.store_observation(obs,state,request["proprio"])
                policy.requests.put_nowait(request)
                log.emit("request",request_id=request_count,epoch=session.epoch,capture_ts=state.capture_ts,
                         critical=critical,image_files=images,proprio=request["proprio"],
                         planner_recovery_count=session.planner_recovery_count)
                in_flight = True
                last_request = cycle
            try:
                completed = policy.results.get_nowait()
            except queue.Empty:
                completed = None
            if completed:
                in_flight = False
                request = completed["request"]
                age = time.time()-request["capture_ts"]
                if not request_is_current(request,session,episode=episode,pending=pending):
                    log.emit("inference_discarded",reason="ownership_changed",epoch=request["epoch"],
                             planner_recovery_count=request["planner_recovery_count"],
                             current_planner_recovery_count=session.planner_recovery_count)
                elif not 0 <= age <= .5:
                    log.emit("inference_discarded",reason="stale",age_seconds=age)
                    logging.warning("Stale model output %.3fs (initial compile is never sent)",age)
                elif session.owner=="human":
                    # Counterfactual VLA features are anchored to their own real
                    # observation, without blocking or publishing manual motion.
                    reference,_ = normalize_cartesian_actions(completed["result"]["actions"],contract,50)
                    if human_anchor is not None:
                        log.emit("segment_end",decision_id=human_anchor,timestamp=state.capture_ts,reason="new_feature_anchor")
                    human_anchor = f"human_{request['request_id']}"
                    event = dict(decision_id=human_anchor,epoch=session.epoch,capture_ts=request["capture_ts"],
                                 planner_recovery_count=session.planner_recovery_count,
                                 ref_chunk=reference,command_chunk=reference,proprio=request["proprio"],
                                 z_rl=completed["result"].get("z_rl"),critical=request["critical"],
                                 source="HUMAN",actor_version=completed["actor_version"],image_files=request["image_files"])
                    event["observation_file"] = request["observation_file"]
                    decision_by_id[human_anchor] = event
                    log.emit("decision",**event)
                    log.emit("adoption",decision_id=human_anchor,epoch=session.epoch,accepted_ts=state.capture_ts,
                             meaning="counterfactual_feature_anchor_ready_not_policy_execution")
                else:
                    actions,normalization = normalize_cartesian_actions(completed["actions"],contract,50)
                    validate_orientation_plan(actions,reference_quaternion=flange_quaternion_from_state(state),
                        capture_ts=request["capture_ts"],now_ts=time.time(),policy_dt=1/15,
                        previous_actions=previous_actions,previous_capture_ts=previous_stamp,
                        limits=orientation_limits)
                    packet = session.packet("policy")
                    packet["chunk"] = CartesianActionChunk(actions,request["capture_ts"],1/15,packet["command_id"]).to_msg()
                    if sender:
                        sender.send(packet)
                    event = dict(decision_id=packet["command_id"],epoch=session.epoch,capture_ts=request["capture_ts"],
                                 planner_recovery_count=session.planner_recovery_count,
                                 ref_chunk=normalize_cartesian_actions(completed["result"]["actions"],contract,50)[0],command_chunk=actions,
                                 proprio=request["proprio"],z_rl=completed["result"].get("z_rl"),
                                 actor_version=completed["actor_version"],critical=request["critical"],
                                 source=completed["source"],infer_ms=completed["infer_ms"],image_files=request["image_files"])
                    event["observation_file"] = request["observation_file"]
                    decision_by_id[packet["command_id"]] = event
                    log.emit("decision",**event)
                    previous_actions,previous_stamp = actions,request["capture_ts"]
                    logging.info("%s Base40k H50 id=%s age=%.1fms infer=%.1fms critical=%s",event["source"],event["decision_id"],age*1000,event["infer_ms"],critical)
            time.sleep(max(0.,1/120-(time.monotonic()-cycle)))
    finally:
        policy.stop.set()
        if episode and sub and sub.latest():
            try:
                log.emit("episode_end",timestamp=sub.latest().capture_ts,success=False,done=False,reason="client_exit_or_error")
            except Exception:
                logging.exception("Could not finalize replay; incomplete file is not trainable")
        if sender and claimed:
            try:
                shutdown_stop(sender,sub,session,log)
            except Exception:
                logging.exception("Exit stop failed; controller lease also brakes on expiry")
        for resource in (local_control,preview,front,wrist,xbox,sub,sender):
            if resource:
                try:
                    resource.close()
                except Exception:
                    logging.exception("Could not close %s",type(resource).__name__)
        log.close()


def emit_execution(log,state,decisions,human_anchor=None):
    status = state.execution_status
    control = status["rlt_control"]
    action = int(status.get("action_id",0))
    if control.get("target_source")=="hold" or status.get("cartesian_braking",True):
        log.emit("execution_hold",timestamp=state.capture_ts,epoch=control["epoch"],action_id=action,
                 owner=control["owner"],measured_pose=measured_flange(state),current_proprio=proprio(state))
        return
    if control.get("target_source")=="human":
        if human_anchor is None:
            log.emit("execution_unanchored_human",timestamp=state.capture_ts,epoch=control["epoch"],
                     pose_command=control.get("target_pose_flange"),measured_pose=measured_flange(state))
            return
        action = human_anchor
    event = decisions.get(action,{})
    if not event or state.capture_ts-event["capture_ts"] > 50/15:
        log.emit("execution_unanchored",timestamp=state.capture_ts,action_id=action)
        return
    target = control.get("target_pose_flange")
    if target is None:
        raise RuntimeError("RLT controller must publish actual adopted target_pose_flange")
    source = "HUMAN" if control.get("target_source")=="human" else event.get("source","BASE")
    log.emit("execution",timestamp=state.capture_ts,capture_ts=state.capture_ts,target_timestamp=control["target_timestamp"],decision_id=action,
             epoch=control["epoch"],source=source,pose_command=target,measured_pose=measured_flange(state),
             gripper_intent=control.get("gripper_intent","hold"),
             current_proprio=proprio(state),row=status.get("completed_rows",0),
             braking=status.get("cartesian_braking",True),owner=control["owner"],
             reference_pose_ee=control["reference_pose_ee"],gripper_feedback=status["gripper_feedback"])


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--robot-host",default="127.0.0.1")
    p.add_argument("--policy-host",default="127.0.0.1")
    p.add_argument("--policy-port",type=int,default=8024)
    p.add_argument("--dataset",type=Path,default=REPO/"datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange")
    p.add_argument("--prompt",default="Insert the red block into the green block")
    p.add_argument("--front-camera",default="/dev/video0")
    p.add_argument("--wrist-camera",default="/dev/video2")
    p.add_argument("--xbox-device")
    p.add_argument("--request-hz",type=float,default=.5)
    p.add_argument("--linear-speed",type=float,default=.03)
    p.add_argument("--angular-speed",type=float,default=.20)
    p.add_argument("--max-orientation-start-deg",type=float,default=25.)
    p.add_argument("--max-orientation-step-deg",type=float,default=25.)
    p.add_argument("--max-orientation-replan-deg",type=float,default=25.)
    p.add_argument("--orientation-replan-window-sec",type=float,default=.5)
    p.add_argument("--display",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--actor",type=Path)
    p.add_argument("--run-dir",required=True)
    p.add_argument("--no-send",action="store_true")
    p.add_argument("--no-gamepad",action="store_true")
    p.add_argument("--control-socket",type=Path,help="Deployment-owned AF_UNIX reset/status command socket")
    return p


if __name__=="__main__":
    args = parser().parse_args()
    if args.policy_port != 8024:
        raise ValueError("Base40k RLT policy endpoint is fixed at port 8024")
    args.dataset = owned_path(args.dataset, root=REPO, must_exist=True)
    if args.dataset != (REPO / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange").resolve(strict=True):
        raise ValueError("Base40k rollout requires its deployment-owned dataset")
    args.run_dir = owned_path(args.run_dir, root=REPO)
    if args.actor is not None:
        args.actor = owned_path(args.actor, root=REPO, must_exist=True)
    if args.control_socket is not None:
        args.control_socket = owned_path(args.control_socket, root=REPO)
    run(args)
