"""Autonomous full-action RLT: real C10 adoption/completion, then fresh H50 anchor.

The frozen VLA and token service is reused, never an old residual Actor.
Y/X requests HOLD immediately. Only an acknowledged consumed prefix receives
terminal credit, with a fresh post-stop observation and an explicit mask.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "examples/fr3_realtime")]
from camera_preflight import validate_camera_pair
from cartesian_action_plan import load_cartesian_contract, normalize_cartesian_actions
from cartesian_orientation import OrientationLimits, flange_quaternion_from_state, validate_orientation_plan
from diagnostic_log import DiagnosticLog
from gripper_feedback import check_gripper_feedback
from inference_client import CaptureArgs, build_element
from streams import RobotStateSubscriber, ZedStream
from examples.fr3_rlt_chunk.control import ControlSession
from examples.fr3_rlt_chunk.preview import CameraPreview
from examples.fr3_rlt_chunk.reset_control import ResetCoordinator, LocalControlServer
from examples.fr3_rlt_chunk.runtime import CHUNK, DT, EPISODE_FORMAT, PROTOCOL, ChunkCycle, chunk_message, pose_chunk
from examples.fr3_rlt_chunk.xbox import Xbox
from examples.fr3_rlt_base40k.contract import owned_path, source_fingerprint


def proprio(state):
    # This is the shared fixed input representation, not the old residual model.
    from examples.fr3_rlt_base40k.actor import build_proprio
    from scipy.spatial.transform import Rotation
    c = state.execution_status["rlt_control"]
    raw = np.r_[np.asarray(state.joint_position).copy(), state.gripper_position_normalized]
    raw[6] -= np.pi / 4
    ee = np.asarray(c["reference_pose_ee"]).reshape(4, 4, order="F")
    pose = np.r_[ee[:3, 3], Rotation.from_matrix(ee[:3, :3]).as_quat()]
    return build_proprio(raw, pose, c["reference_chart_velocity"], c["reference_chart_acceleration"],
        max(0., c["phase_sec"]), max(0., c["adoption_elapsed_sec"]), bool(state.execution_status["cartesian_braking"]))


def state_check(state, session):
    if state is None or not -.1 <= time.time() - state.capture_ts <= .25:
        raise RuntimeError("Robot state missing/stale")
    s = state.execution_status or {}
    if s.get("controller_supported_horizons") != [10] or s.get("controller_mode") != "cartesian":
        raise RuntimeError("Start the dedicated C10 Cartesian chunk controller")
    if s.get("control_error"): raise RuntimeError("Robot control fault")
    check_gripper_feedback(state, .25, time.time())
    session.observe(s)
    return s


def stopped(status):
    c = status["rlt_control"]
    v, a, dq = [np.asarray(value, float) for value in
        (c["reference_chart_velocity"], c["reference_chart_acceleration"], status["joint_velocity"])]
    return (np.isfinite(np.r_[v, a, dq]).all() and bool(status["cartesian_braking"])
        and np.max(np.abs(v)) < 1e-6 and np.max(np.abs(a)) < 1e-4 and np.max(np.abs(dq)) < .005
        and not status["gripper_feedback"].get("command_pending", False))


class Sender:
    def __init__(self, host):
        import zmq
        self.thread = threading.get_ident()
        self.socket = zmq.Context.instance().socket(zmq.PUSH)
        for key, value in [(zmq.SNDHWM, 8), (zmq.SNDTIMEO, 20), (zmq.LINGER, 0)]:
            self.socket.setsockopt(key, value)
        self.socket.connect(f"tcp://{host}:5576")

    def send(self, packet):
        import msgpack
        if threading.get_ident() != self.thread: raise RuntimeError("Only main thread may send robot commands")
        self.socket.send(msgpack.packb(packet, use_bin_type=True))

    def close(self): self.socket.close()


class Journal:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.master = DiagnosticLog(str(self.directory / "rollout.jsonl"), 1)
        self.episode = None
        self.index = self.observation_index = 0

    def emit(self, event, **fields):
        if event == "episode_start":
            if self.episode: raise RuntimeError("Overlapping episodes")
            self.index += 1
            self.pending = self.directory / "episodes" / f"episode_{self.index:04d}.pending"
            self.episode = DiagnosticLog(str(self.pending))
        self.master.emit(event, **fields)
        if not self.master.enabled: raise OSError("Chunk master journal failed")
        if self.episode:
            self.episode.emit(event, **fields)
            if not self.episode.enabled: raise OSError("Chunk episode journal failed")
            if event == "episode_end":
                self.episode.close()
                self.pending.rename(self.pending.with_suffix(".jsonl"))
                self.episode = None

    def save_observation(self, obs, state, p, camera_stamps):
        self.observation_index += 1
        directory = self.directory / "observations"
        directory.mkdir(exist_ok=True)
        path = directory / f"observation_{self.observation_index:07d}.npz"
        with path.with_suffix(".pending").open("wb") as f:
            np.savez_compressed(f, front=obs["observation/exterior_image_1_left"],
                wrist=obs["observation/wrist_image_left"], joints=obs["observation/joint_position"],
                gripper=obs["observation/gripper_position"], proprio=p, prompt=np.asarray(obs["prompt"]),
                capture_ts=np.asarray(state.capture_ts), camera_host_receive_monotonic=camera_stamps)
        path.with_suffix(".pending").rename(path)
        self.master.save_inputs(self.observation_index, obs)
        return str(path)

    def close(self):
        if self.episode: self.episode.close()
        self.master.close()


class PolicyWorker:
    """Model work cannot block keys, stop, HOLD acknowledgement or heartbeats."""
    def __init__(self, args, workspace, identity):
        self.requests, self.results = queue.Queue(1), queue.Queue()
        self.stop = threading.Event()
        self.metadata = self.error = None
        self.thread = threading.Thread(target=self._run, args=(args, workspace, identity), daemon=True)
        self.thread.start()

    def _run(self, args, workspace, identity):
        try:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy
            policy = WebsocketClientPolicy(args.policy_host, args.policy_port)
            meta = policy.get_server_metadata()
            if (meta.get("initialization_model") != "pi05_base" or meta.get("action_horizon") != 50
                    or not meta.get("rlt_features_ready") or any(meta.get(k) != v for k, v in identity.items())):
                raise RuntimeError("Frozen Base40k/token feature identity mismatch")
            actor = None
            actor_episode = None
            rng = np.random.default_rng(args.seed)
            self.metadata = meta
            while not self.stop.is_set():
                try: req = self.requests.get(timeout=.1)
                except queue.Empty: continue
                if args.actor and req["episode"] != actor_episode:
                    from examples.fr3_rlt_chunk.algorithm import ChunkPolicy
                    actor = ChunkPolicy.load(args.actor, expected_contract=identity)
                    actor_episode = req["episode"]
                begin = time.monotonic()
                result = policy.infer(req["obs"])
                ref, _ = normalize_cartesian_actions(result["actions"], workspace, 50)
                z = np.asarray(result.get("z_rl"), np.float32)
                if z.shape != (2048,) or not np.isfinite(z).all(): raise ValueError("Missing real frozen token feature")
                actions, source = ref[:CHUNK].copy(), "BASE"
                if req["critical"] and req["purpose"] == "motion" and actor is not None and actor.ready:
                    actions = actor.predict(z, req["proprio"], actions, deterministic=args.eval, rng=rng)
                    source = "RL"
                actions = pose_chunk(actions, workspace)
                self.results.put(dict(request=req, ref=ref, z_rl=z, actions=actions, source=source,
                    actor_version=actor.version if actor else 0, actor_ready=bool(actor and actor.ready),
                    infer_ms=(time.monotonic()-begin)*1000))
        except Exception as exc: self.error = exc


class Keyboard:
    def __init__(self):
        self.events = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin: self.events.put(line.strip().lower())

    def drain(self):
        keys = set()
        while True:
            try: keys.add(self.events.get_nowait())
            except queue.Empty: return keys


def run(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Compile/import CPU helpers before claiming a short hardware lease.
    from examples.fr3_rlt_base40k.actor import build_proprio
    args.dataset = owned_path(args.dataset, root=ROOT, must_exist=True)
    args.contract = owned_path(args.contract, root=ROOT, must_exist=True)
    args.run_dir = owned_path(args.run_dir, root=ROOT)
    if args.actor is not None:
        args.actor = owned_path(args.actor, root=ROOT, must_exist=True)
    workspace = load_cartesian_contract(args.dataset)
    identity = json.loads(args.contract.read_text())
    if set(identity) != {"rlt_source_id", "rlt_token_id"} or identity["rlt_source_id"] != source_fingerprint(ROOT/"checkpoints/base40k/39999")["id"]:
        raise ValueError("Wrong frozen Base source contract")
    policy = PolicyWorker(args, workspace, identity)
    session, cycle, reset, keyboard = ControlSession(), ChunkCycle(), ResetCoordinator(), Keyboard()
    sender = sub = front = wrist = preview = xbox = local = log = None
    episode, critical, finishing = False, args.task_mode == "full_task", None
    pending_handoff = None
    request_id = 0
    inflight_request_id = None
    active_command = None
    last_heartbeat = 0.
    last_buttons = frozenset()
    try:
        deadline = time.monotonic()+180
        while policy.metadata is None:
            if policy.error: raise policy.error
            if time.monotonic()>deadline: raise TimeoutError("Frozen feature server unavailable")
            time.sleep(.05)
        sub = RobotStateSubscriber(args.robot_host)
        deadline = time.monotonic()+10
        while sub.latest() is None:
            if time.monotonic()>deadline: raise TimeoutError("Start C10 controller first")
            time.sleep(.02)
        state_check(sub.latest(), session)
        validate_camera_pair(args.front_camera, args.wrist_camera)
        front, wrist = ZedStream(args.front_camera), ZedStream(args.wrist_camera)
        if not args.no_gamepad:
            xbox = Xbox(args.xbox_device)
            if xbox.latest().buttons: raise RuntimeError("Release controller buttons at startup")
        if args.display: preview = CameraPreview()
        log = Journal(args.run_dir)
        log.emit("session_start", arguments=vars(args), metadata=policy.metadata, contract=identity,
                 actor_output="direct_absolute_action_chunk", control_protocol=PROTOCOL)
        sender = Sender(args.robot_host)
        local = LocalControlServer(ROOT / "run/chunk_control.sock")

        def handoff(owner):
            nonlocal pending_handoff
            packet = session.packet("handoff", owner=owner, lease_sec=.25)
            sender.send(packet); pending_handoff = packet
            log.emit("handoff_requested", **packet)

        def submit(purpose):
            nonlocal request_id, inflight_request_id
            if inflight_request_id is not None:
                raise RuntimeError("An inference request is already in flight")
            frames = [front.latest_with_timestamp(), wrist.latest_with_timestamp()]
            now = time.monotonic()
            if any(f is None or t is None or not 0 <= now-t <= .25 for f, t in frames):
                raise RuntimeError("Both camera frames must be fresh within 250ms")
            state = sub.latest(); state_check(state, session)
            obs = build_element(frames[0][0], frames[1][0], state, args.prompt, CaptureArgs())
            p = proprio(state); request_id += 1
            path = log.save_observation(obs, state, p, [t for _, t in frames])
            req = dict(obs=obs, proprio=p, capture_ts=state.capture_ts, request_id=request_id,
                generation=cycle.generation, critical=critical, episode=log.index, purpose=purpose,
                epoch=session.epoch, observation_file=path, stop_confirmed=purpose=="terminal")
            policy.requests.put_nowait(req); cycle.anchor_inflight = True
            inflight_request_id = request_id
            log.emit("request", **{k:v for k,v in req.items() if k not in {"obs", "proprio"}})

        def end_requested(success, done):
            nonlocal finishing, active_command
            if not episode or finishing: return
            s = sub.latest(); status = s.execution_status
            # Consume any final real C10 completion feedback before fencing.
            observed = cycle.observe(status)
            interrupted_id = next((ev["decision_id"] for ev in observed
                                   if ev["event"] == "chunk_interrupted"), None)
            for ev in observed: log.emit(ev.pop("event"), epoch=session.epoch, **ev)
            n = int(status.get("completed_rows", 0)) if active_command and status.get("action_id")==active_command["id"] else 0
            finishing = dict(success=success, done=done, requested_ts=s.capture_ts,
                partial_id=cycle.pending_id or interrupted_id, n=max(0, min(CHUNK, n)), old_epoch=session.epoch)
            cycle.cancel(); handoff("hold")
            log.emit("result_requested", timestamp=s.capture_ts, success=success, done=done, consumed_rows=n)

        handoff("hold")
        logging.info("C10 RLT ready: START/o starts; LB/c insertion gate; Y/s success; X/f failure; B/r reset; Back/p pause")
        while True:
            now = time.monotonic(); state = sub.latest(); status = state_check(state, session); c = status["rlt_control"]
            if policy.error: raise policy.error
            if session.take_recovery() is not None:
                if episode: end_requested(False, False)
                log.emit("planner_recovery_hold", timestamp=state.capture_ts)
            if pending_handoff and (c.get("session_id")==session.session_id and c.get("epoch")==session.epoch
                    and c.get("owner")==session.owner and c.get("last_command_id",0)>=pending_handoff["command_id"]):
                log.emit("handoff_acknowledged", timestamp=state.capture_ts, epoch=session.epoch, owner=session.owner)
                pending_handoff = None
            if now-last_heartbeat >= .05:
                if pending_handoff is None: sender.send(session.packet("heartbeat"))
                elif time.time()-pending_handoff["sent_ts"]>.2: raise TimeoutError("Handoff not acknowledged in 200ms")
                last_heartbeat = now
            snap = xbox.latest() if xbox else None
            keys = keyboard.drain()
            pressed = (snap.buttons-last_buttons) if snap else frozenset()
            last_buttons = snap.buttons if snap else frozenset()
            if preview:
                keys |= preview.poll(front,wrist, f"{'ENDING' if finishing else 'AUTO' if episode else 'IDLE'} / critical={critical} / reset={reset.phase}")
            if "q" in keys: break
            if ("start" in pressed or "o" in keys) and not episode and not reset.active and pending_handoff is None:
                episode=True; critical=args.task_mode=="full_task"; active_command=None
                cycle.cancel(); cycle.completed_at=0.
                log.emit("episode_start", format=EPISODE_FORMAT, contract=identity, timestamp=state.capture_ts)
                handoff("policy")
            if ("lb" in pressed or "c" in keys) and episode and not finishing:
                critical=not critical
                log.emit("critical_phase_changed", enabled=critical, timestamp=state.capture_ts)
            if "y" in pressed or "s" in keys: end_requested(True, True)
            if "x" in pressed or "f" in keys: end_requested(False, True)
            if "back" in pressed or "p" in keys:
                if reset.active: reset.cancel(); handoff("hold")
                else: end_requested(False, False)
            if "rb" in pressed: logging.info("此版本仅自主执行；RB不接管，Back/p保持")
            if "b" in pressed or "r" in keys:
                try:
                    reset.begin(c, episode=episode, can_send=True)
                    cycle.cancel(); handoff("hold")
                    log.emit("reset_requested", timestamp=state.capture_ts)
                except ValueError as exc: logging.info("复位未执行：%s", exc)
            if local:
                for command in local.pending():
                    try:
                        if command.expired: raise ValueError("Command expired")
                        if command.command=="reset":
                            reset.begin(c,episode=episode,can_send=True); cycle.cancel(); handoff("hold")
                            log.emit("reset_requested",timestamp=state.capture_ts)
                        elif command.command=="cancel":
                            if not reset.active: raise ValueError("No reset active")
                            reset.cancel(); handoff("hold")
                        command.reply(True,reset=reset.status())
                    except ValueError as exc: command.reply(False,error=str(exc))
                local.update(episode_active=episode, reset=reset.status(), protocol=PROTOCOL)
            packet, ev = reset.poll(c, session, handoff_pending=pending_handoff is not None)
            if packet: sender.send(packet)
            if ev:
                if ev.pop("requires_hold_cancel",False): handoff("hold")
                log.emit(ev.pop("event"),timestamp=state.capture_ts,**ev)
                logging.info("Reset: %s %s",reset.phase,reset.error)
            if episode and not finishing:
                events = cycle.observe(status)
                interrupted = any(ev["event"] == "chunk_interrupted" for ev in events)
                for ev in events:
                    log.emit(ev.pop("event"),epoch=session.epoch,**ev)
                if interrupted:
                    end_requested(False, False)
                if cycle.pending_id is not None:
                    if not cycle.acknowledged and time.time()-cycle.sent_at>.25: raise TimeoutError("C10 command not adopted")
                    if cycle.acknowledged and time.time()-cycle.adopted_at>2.: raise TimeoutError("C10 completion feedback missing")
                if (not finishing and pending_handoff is None and session.owner=="policy"
                        and cycle.can_request() and inflight_request_id is None): submit("motion")
            if (finishing and pending_handoff is None and session.owner=="hold" and stopped(status)
                    and inflight_request_id is None):
                if finishing["partial_id"] is not None:
                    log.emit("chunk_complete", decision_id=finishing["partial_id"], completed_rows=finishing["n"],
                        complete_ts=finishing["requested_ts"], epoch=finishing["old_epoch"],
                        terminal_partial=True, interrupted=True, stop_confirmed=True)
                    finishing["partial_id"]=None
                submit("terminal")
            try: result = policy.results.get_nowait()
            except queue.Empty: result = None
            if result:
                req=result["request"]
                if req["request_id"] != inflight_request_id:
                    raise RuntimeError("Inference result does not match the in-flight request")
                inflight_request_id = None
                cycle.anchor_inflight=False
                if not episode or req["generation"]!=cycle.generation or req["epoch"]!=session.epoch:
                    log.emit("inference_discarded",reason="ownership_changed",request_id=req["request_id"])
                    continue
                if not cycle.accept_anchor(req["capture_ts"],req["generation"]):
                    log.emit("inference_discarded",reason="stale_or_before_completion",request_id=req["request_id"])
                    continue
                anchor=f"anchor_{req['request_id']}"
                log.emit("anchor", anchor_id=anchor,capture_ts=req["capture_ts"],epoch=session.epoch,
                    z_rl=result["z_rl"],proprio=req["proprio"],ref_chunk=result["ref"],
                    observation_file=req["observation_file"],stop_confirmed=req["stop_confirmed"],
                    stop_confirmed_ts=req["capture_ts"] if req["stop_confirmed"] else None)
                if finishing and req["purpose"]=="terminal":
                    final_state = sub.latest()
                    log.emit("episode_end",timestamp=final_state.capture_ts,success=finishing["success"],
                        done=finishing["done"],stop_confirmed=True,reason="human_label" if finishing["done"] else "pause")
                    logging.info("Episode saved success=%s; HOLD, B/r resets",finishing["success"])
                    episode=False; finishing=None; active_command=None
                elif not finishing and req["purpose"]=="motion" and req["critical"]==critical and pending_handoff is None:
                    validate_orientation_plan(result["actions"],reference_quaternion=flange_quaternion_from_state(state),
                        capture_ts=time.time(),now_ts=time.time(),limits=OrientationLimits(25.,25.,25.,.5))
                    packet=session.packet("policy")
                    packet["chunk"]=chunk_message(result["actions"],req["capture_ts"],packet["command_id"])
                    # sent_ts is the same real instant serialized in the command envelope.
                    log.emit("chunk_sent",decision_id=packet["command_id"],anchor_id=anchor,epoch=session.epoch,
                        sent_ts=packet["sent_ts"],actions=result["actions"],critical=critical,source=result["source"],
                        actor_version=result["actor_version"],collection_phase="evaluation" if args.eval else "online" if result["source"]=="RL" else "warmup")
                    sender.send(packet); cycle.submitted(packet["command_id"],packet["sent_ts"])
                    active_command=dict(id=packet["command_id"])
                    logging.info("%s C10 id=%s actor=%s ready=%s infer=%.1fms critical=%s",result["source"],packet["command_id"],result["actor_version"],result["actor_ready"],result["infer_ms"],critical)
            time.sleep(max(0.,1/120-(time.monotonic()-now)))
    finally:
        policy.stop.set()
        if episode and log:
            log.emit("episode_end",timestamp=time.time(),success=False,done=False,reason="client_exit_or_error")
        if sender:
            try:
                state=sub.latest(); c=state.execution_status["rlt_control"]
                packet=session.packet("stop"); packet.update(epoch=c["epoch"],owner=c["owner"])
                sender.send(packet)
            except Exception: logging.exception("Stop send failed; lease expiry still brakes")
            sender.close()
        for resource in (front,wrist,sub,preview,xbox,local,log):
            if resource is not None: resource.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--robot-host",default="127.0.0.1"); p.add_argument("--policy-host",default="127.0.0.1")
    p.add_argument("--policy-port",type=int,default=8024)
    p.add_argument("--dataset",type=Path,default=ROOT/"datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange")
    p.add_argument("--contract",type=Path,default=ROOT/"checkpoints/rlt_chunk/base40k_c10_v1/contract.json")
    p.add_argument("--actor",type=Path)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--prompt",default="Insert the red block into the green block")
    p.add_argument("--front-camera",default="/dev/video0"); p.add_argument("--wrist-camera",default="/dev/video2")
    p.add_argument("--display",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--no-gamepad",action="store_true"); p.add_argument("--xbox-device")
    p.add_argument("--eval",action="store_true"); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--task-mode",choices=["full_task","critical_phase"],default="full_task")
    return p


if __name__=="__main__": run(parser().parse_args())
