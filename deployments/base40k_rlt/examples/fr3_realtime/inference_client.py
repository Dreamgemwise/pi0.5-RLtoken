"""FR3 实时部署：推理端（跑在你这台有 ZED + GPU 的机器）。

职责：
  1) ZMQ SUB 订阅 Robot PC 发来的最新 RobotState
  2) OpenCV/UVC 读两路 ZED 单目 RGB 图像（front 作为 agentview，wrist 作为 left_wrist）
  3) resize_with_pad -> 224×224 uint8，按 Libero 约定左右+上下翻转（如果相机视角需要）
  4) 通过 websocket 调 pi05 策略服务
  5) ZMQ PUSH 把 action chunk 发回 Robot PC（带 origin_pose 和 capture_ts）
  6) 可选：开启 --record-dir 后按 LeRobot v2.1 格式采集 pi05_droid fine-tune 数据
     （字段对齐 DROID，详见 dataset_recorder.py）

依赖：
  conda env create -f environment.yml
  conda activate openpi-dev

用法（仅推理）：
  python examples/fr3_realtime/inference_client.py \
    --robot-ip 192.168.1.10 \
    --policy-host 127.0.0.1 --policy-port 8010 \
    --prompt "pick up the red block and put it in the bowl" \
    --front-camera /dev/video0 --wrist-camera /dev/video2 \
    --flip-wrist \
    --display

用法（推理 + 数据采集）：
  同上，再加：
    --record-dir ./datasets/fr3_pick_block
  终端热键：<Enter>=开始一集  s=停止并保存  r=丢弃  q=优雅退出
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import secrets
import threading
import time

from common import ACTION_PULL_PORT
from common import POLICY_HZ
from common import STATE_PUB_PORT
from common import ActionChunk
from common import RobotState
from common import now
import cv2
from dataset_recorder import DROID_FPS
from dataset_recorder import HOTKEY_HELP
from dataset_recorder import DatasetRecorder
from dataset_recorder import HotkeyListener
from diagnostic_log import DiagnosticLog
import msgpack
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wsclient
from streams import RobotStateSubscriber
from streams import ZedStream
from synchronous_execution import wait_for_execution
import zmq

ZED_UVC_MODES = {
    "SVGA": (1344, 376, 60),
    "HD720": (2560, 720, 30),
    "HD1080": (3840, 1080, 30),
    "HD2K": (4416, 1242, 15),
}

JOINT7_MODEL_INPUT_OFFSET_RAD = np.float32(np.pi / 4.0)

# -------------------- Action pusher --------------------
class ActionPusher:
    def __init__(self, robot_ip: str) -> None:
        ctx = zmq.Context.instance()
        self._sock = ctx.socket(zmq.PUSH)
        self._sock.connect(f"tcp://{robot_ip}:{ACTION_PULL_PORT}")
        self._sock.setsockopt(zmq.SNDHWM, 2)  # 队列小一点，避免堆积

    def bound_send(self, timeout_ms: int) -> None:
        self._sock.setsockopt(zmq.SNDTIMEO, timeout_ms)

    def close(self) -> None:
        self._sock.close(linger=0)

    def send(self, chunk: ActionChunk) -> None:
        self._sock.send(msgpack.packb(chunk.to_msg(), use_bin_type=True))


# -------------------- Observation builder --------------------
@dataclass
class CaptureArgs:
    resize_size: int = 224
    flip_front: bool = False          # 如果 front 相机视角上下颠倒，设为 True
    flip_wrist: bool = False
    front_transform: str = "none"
    wrist_transform: str = "none"


def build_element(
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    state: RobotState,
    prompt: str,
    cap: CaptureArgs,
) -> dict:
    def _apply_transform(img: np.ndarray, transform: str) -> np.ndarray:
        if transform == "none":
            return img
        if transform == "flip180":
            img = img[::-1, ::-1]
        elif transform == "hflip":
            img = img[:, ::-1]
        elif transform == "vflip":
            img = img[::-1, :]
        else:
            raise ValueError(f"unsupported image transform: {transform}")
        return img

    def _prep(img: np.ndarray, flip: bool, transform: str) -> np.ndarray:
        if flip and transform == "none":
            transform = "flip180"
        img = _apply_transform(img, transform)
        img = image_tools.resize_with_pad(img, cap.resize_size, cap.resize_size)
        return image_tools.convert_to_uint8(img)

    joint_position = np.asarray(state.joint_position, dtype=np.float32).copy()
    joint_position[6] -= JOINT7_MODEL_INPUT_OFFSET_RAD

    return {
        "observation/exterior_image_1_left": _prep(front_rgb, cap.flip_front, cap.front_transform),
        "observation/wrist_image_left": _prep(wrist_rgb, cap.flip_wrist, cap.wrist_transform),
        "observation/joint_position": joint_position,
        "observation/gripper_position": np.asarray([state.gripper_position_normalized], dtype=np.float32),
        "prompt": str(prompt),
    }


# -------------------- 主循环 --------------------
def run(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    diagnostic = DiagnosticLog(
        getattr(args, "diagnostic_log", None), getattr(args, "diagnostic_image_every", 0)
    )
    diagnostic.emit("session_start", arguments=vars(args), policy_hz=POLICY_HZ)
    if diagnostic.enabled:
        logging.info("diagnostic request journal -> %s", diagnostic.path)
    try:
        _run(args, diagnostic)
    except KeyboardInterrupt:
        diagnostic.emit("session_interrupted", reason="KeyboardInterrupt")
        logging.info("inference interrupted by user")
        raise
    except BaseException as exc:
        diagnostic.emit("session_error", exception_type=type(exc).__name__, error=str(exc))
        logging.exception("inference client failed")
        raise
    finally:
        diagnostic.emit("session_end")
        diagnostic.close()


def _run(args: argparse.Namespace, diagnostic: DiagnosticLog) -> None:
    logging.info("connecting robot state @ %s:%d", args.robot_ip, STATE_PUB_PORT)
    diagnostic.emit("robot_transport_connect_start", robot_ip=args.robot_ip,
                    state_port=STATE_PUB_PORT, action_port=ACTION_PULL_PORT)
    sub = RobotStateSubscriber(args.robot_ip)
    pusher = ActionPusher(args.robot_ip)
    synchronous = getattr(args, "synchronous", False)
    if synchronous:
        pusher.bound_send(1000)

    logging.info(
        "opening zed uvc: front=%s, wrist=%s, size=%dx%d, fps=%d, eye=%s",
        args.front_camera,
        args.wrist_camera,
        args.camera_width,
        args.camera_height,
        args.camera_fps,
        args.camera_eye,
    )
    cam_front = ZedStream(
        args.front_camera,
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
        eye=args.camera_eye,
        fourcc=args.camera_fourcc,
    )
    cam_wrist = ZedStream(
        args.wrist_camera,
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
        eye=args.camera_eye,
        fourcc=args.camera_fourcc,
    )

    logging.info("connecting policy server @ %s:%d", args.policy_host, args.policy_port)
    diagnostic.emit("policy_connect_start", host=args.policy_host, port=args.policy_port)
    policy_connect_start = time.monotonic()
    policy = _wsclient.WebsocketClientPolicy(args.policy_host, args.policy_port)
    diagnostic.emit("policy_connected", connect_ms=(time.monotonic() - policy_connect_start) * 1000,
                    metadata_keys=list(policy.get_server_metadata()))

    cap = CaptureArgs(
        resize_size=args.resize_size,
        flip_front=args.flip_front,
        flip_wrist=args.flip_wrist,
        front_transform=args.front_transform,
        wrist_transform=args.wrist_transform,
    )

    # 等 state 和两路图都 ready
    for _ in range(100):
        if sub.latest() is not None and cam_front.latest() is not None and cam_wrist.latest() is not None:
            break
        time.sleep(0.1)
    else:
        diagnostic.emit("inputs_ready_timeout", state_ready=sub.latest() is not None,
                        front_ready=cam_front.latest() is not None, wrist_ready=cam_wrist.latest() is not None)
        raise RuntimeError("Timeout waiting for state / cameras")
    diagnostic.emit("inputs_ready")

    # 数据采集（opt-in）：开启 --record-dir 才启用
    recorder: DatasetRecorder | None = None
    listener: HotkeyListener | None = None
    quit_event = threading.Event()
    if args.record_dir:
        recorder = DatasetRecorder(
            root_dir=args.record_dir,
            task_prompt=args.prompt,
            img_size=args.resize_size,
            fps=args.record_fps,
            flip_front=args.flip_front,
            flip_wrist=args.flip_wrist,
        )
        recorder.attach(sub, cam_front, cam_wrist)
        recorder.start()
        listener = HotkeyListener(
            on_start=recorder.start_episode,
            on_stop=recorder.stop_episode,
            on_discard=recorder.discard_episode,
            on_quit=lambda: quit_event.set(),
        )
        listener.start()
        logging.info("recording -> %s", args.record_dir)
        logging.info(HOTKEY_HELP)

    period = 1.0 / args.request_hz
    request_id = 0
    previous_loop_start = None
    try:
        if synchronous:
            status = sub.latest().execution_status
            if status is None:
                raise RuntimeError("同步推理需要新版 C++ robot_server 的 execution_status 反馈；请编译并重启终端 2")
            if status.get("trajectory_active", False):
                raise RuntimeError("控制端仍在执行其他动作；请先停止旧推理客户端并等待机械臂停止")
            if args.sync_completion == "consumed":
                logging.info("Synchronous inference: completion=consumed; request next chunk as soon as selected "
                             "rows are consumed; stopping checks disabled, request-hz pacing disabled")
            else:
                logging.info("Synchronous inference: completion=%s, max_tracking_error=%.4frad; "
                             "wait for consumed rows and stable reference/measured arm; request-hz pacing disabled",
                             args.sync_completion, args.sync_max_tracking_error)
        while not quit_event.is_set():
            t0 = now()
            loop_start = time.monotonic()
            state = sub.latest()
            front = cam_front.latest()
            wrist = cam_wrist.latest()
            if state is None or front is None or wrist is None:
                diagnostic.emit("inputs_missing", state_ready=state is not None,
                                front_ready=front is not None, wrist_ready=wrist is not None)
                time.sleep(period)
                continue
            if synchronous and not -0.1 <= now() - state.capture_ts <= args.sync_state_timeout:
                raise TimeoutError("同步推理输入的机器人状态已陈旧；停止请求，请检查终端 2")

            request_id += 1
            preprocess_start = time.monotonic()
            element = build_element(front, wrist, state, args.prompt, cap)
            preprocess_ms = (time.monotonic() - preprocess_start) * 1000
            loop_interval_ms = None if previous_loop_start is None else (loop_start - previous_loop_start) * 1000
            previous_loop_start = loop_start
            if args.display:
                cv2.imshow("front", cv2.cvtColor(element["observation/exterior_image_1_left"], cv2.COLOR_RGB2BGR))
                cv2.imshow("wrist", cv2.cvtColor(element["observation/wrist_image_left"], cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    diagnostic.emit("display_quit", request_id=request_id)
                    break

            capture_ts = state.capture_ts  # 使用 Robot PC 的时间戳
            if diagnostic.enabled:
                diagnostic.emit(
                    "request_start", request_id=request_id, capture_ts=capture_ts,
                    state_age_ms=(now() - capture_ts) * 1000,
                    loop_interval_ms=loop_interval_ms, preprocess_ms=preprocess_ms,
                    hardware_joint_position_rad=state.joint_position,
                    model_joint_position_rad=element["observation/joint_position"],
                    gripper_width_m=state.gripper_width,
                    model_gripper_position=element["observation/gripper_position"],
                    eef_pos_m=state.eef_pos, eef_quat_xyzw=state.eef_quat_xyzw,
                    front_shape=front.shape, wrist_shape=wrist.shape,
                    image_exposure_timestamp_available=False,
                )
            t_req = now()
            infer_start = time.monotonic()
            try:
                out = policy.infer(element)
            except BaseException as exc:
                diagnostic.emit("request_error", request_id=request_id,
                                infer_ms=(time.monotonic() - infer_start) * 1000,
                                exception_type=type(exc).__name__, error=str(exc))
                raise
            t_inf = now() - t_req
            infer_ms = (time.monotonic() - infer_start) * 1000
            actions = np.asarray(out["actions"], dtype=np.float32)  # (N, 7)
            if diagnostic.enabled:
                diagnostic.emit(
                    "policy_result", request_id=request_id, infer_ms=infer_ms,
                    state_age_ms=(now() - capture_ts) * 1000,
                    actions_shape=actions.shape, actions=actions,
                    actions_finite=bool(np.isfinite(actions).all()),
                    server_timing=out.get("server_timing"), policy_timing=out.get("policy_timing"),
                )

            if synchronous:
                if (actions.ndim != 2 or len(actions) == 0 or actions.shape[1] not in (7, 8)
                        or not np.isfinite(actions).all()):
                    raise ValueError("同步推理要求有限值动作矩阵 (N, 7) 或 (N, 8)")
                # 首次 JAX 编译可能超过控制端的 0.5 秒动作有效期。
                # 丢弃该结果，重新采集观测；不等待一个不会被接受的块。
                age = now() - capture_ts
                if not -0.1 <= age <= 0.5:
                    diagnostic.emit("sync_prediction_discarded", request_id=request_id,
                                    state_age_ms=age * 1000, reason="observation_expired_during_inference")
                    logging.warning("discard expired prediction: state_age=%.1fms; acquiring fresh observation", age * 1000)
                    continue
                if args.sync_action_steps:
                    actions = actions[:args.sync_action_steps]

            chunk = ActionChunk(
                actions=actions,
                origin_pos=state.eef_pos,
                origin_quat_xyzw=state.eef_quat_xyzw,
                capture_ts=capture_ts,
                policy_dt=1.0 / POLICY_HZ,
                action_id=(secrets.randbits(63) or 1) if synchronous else 0,
            )
            # This flushed event precedes the potentially blocking ZMQ send.
            # A send_start without send_complete pinpoints the blocked stage.
            if diagnostic.enabled:
                diagnostic.emit("send_start", request_id=request_id, capture_ts=capture_ts,
                                action_id=chunk.action_id,
                                state_age_ms=(now() - capture_ts) * 1000,
                                policy_dt_s=chunk.policy_dt, actions_shape=actions.shape,
                                actions=actions, origin_pos_m=chunk.origin_pos,
                                origin_quat_xyzw=chunk.origin_quat_xyzw)
            send_start = time.monotonic()
            try:
                pusher.send(chunk)
            except BaseException as exc:
                diagnostic.emit("send_error", request_id=request_id,
                                send_ms=(time.monotonic() - send_start) * 1000,
                                exception_type=type(exc).__name__, error=str(exc))
                raise
            send_ms = (time.monotonic() - send_start) * 1000
            diagnostic.emit("send_complete", request_id=request_id, action_id=chunk.action_id, send_ms=send_ms,
                            state_age_ms=(now() - capture_ts) * 1000,
                            meaning="queued_by_local_zmq_not_controller_ack")
            if recorder is not None:
                recorder.note_policy_chunk(actions, capture_ts)
            logging.info(
                "chunk sent: N=%d, infer=%.1fms, state_age=%.1fms",
                len(actions), t_inf * 1000, (now() - capture_ts) * 1000,
            )

            if synchronous:
                diagnostic.emit("sync_wait_start", request_id=request_id, action_id=chunk.action_id,
                                rows=len(actions), timeout_s=args.sync_timeout,
                                completion_mode=args.sync_completion,
                                stopping_checks_enabled=args.sync_completion != "consumed",
                                max_tracking_error_rad=(None if args.sync_completion == "consumed"
                                                        else args.sync_max_tracking_error))
                wait_start = time.monotonic()
                last_feedback_log = wait_start - 0.5

                def poll_display() -> None:
                    nonlocal last_feedback_log
                    if args.display and cv2.waitKey(1) & 0xFF == ord("q"):
                        quit_event.set()
                    tick = time.monotonic()
                    if tick - last_feedback_log >= 0.5:
                        feedback = sub.latest()
                        if feedback is not None:
                            diagnostic.emit("sync_wait_progress", request_id=request_id, action_id=chunk.action_id,
                                            wait_ms=(tick - wait_start) * 1000,
                                            state_age_ms=(now() - feedback.capture_ts) * 1000,
                                            execution_status=feedback.execution_status,
                                            actual_joint_position_rad=feedback.joint_position)
                        last_feedback_log = tick

                try:
                    completed = wait_for_execution(
                        sub, action_id=chunk.action_id, total_rows=len(actions),
                        timeout=args.sync_timeout, state_timeout=args.sync_state_timeout,
                        position_tolerance=args.sync_position_tolerance,
                        velocity_tolerance=args.sync_velocity_tolerance,
                        settle_time=args.sync_settle_time, quit_event=quit_event,
                        completion_mode=args.sync_completion,
                        max_tracking_error=args.sync_max_tracking_error,
                        stability_tolerance=args.sync_stability_tolerance,
                        on_poll=poll_display,
                    )
                except InterruptedError:
                    diagnostic.emit("sync_wait_cancelled", request_id=request_id, action_id=chunk.action_id)
                    break
                except BaseException as exc:
                    diagnostic.emit("sync_wait_failed", request_id=request_id, action_id=chunk.action_id,
                                    wait_ms=(time.monotonic() - wait_start) * 1000, error=str(exc))
                    raise
                wait_ms = (time.monotonic() - wait_start) * 1000
                final_status = completed.execution_status
                tracking_error = float(np.max(np.abs(
                    completed.joint_position - np.asarray(final_status["commanded_joint_position"])
                )))
                strict_reached = tracking_error <= args.sync_position_tolerance
                if args.sync_completion == "consumed":
                    completion_reason = "action_rows_consumed"
                    completion_meaning = "all_selected_action_rows_consumed"
                else:
                    completion_reason = "settled_within_position_tolerance" if strict_reached else "settled_with_residual"
                    completion_meaning = "all_selected_rows_consumed_and_reference_and_measured_arm_stable"
                diagnostic.emit("sync_execution_complete", request_id=request_id, action_id=chunk.action_id,
                                wait_ms=wait_ms, execution_status=completed.execution_status,
                                actual_joint_position_rad=completed.joint_position,
                                completion_mode=args.sync_completion, completion_reason=completion_reason,
                                stopping_checks_enabled=args.sync_completion != "consumed",
                                max_joint_tracking_error_rad=tracking_error,
                                strict_position_reached=strict_reached,
                                meaning=completion_meaning)
                logging.info("sync execution complete: id=%d, rows=%d, wait=%.1fms, max_q_error=%.6frad, %s; next observation",
                             chunk.action_id, len(actions), wait_ms, tracking_error, completion_reason)

            image_save_start = time.monotonic()
            image_files = diagnostic.save_inputs(request_id, element)
            image_save_ms = (time.monotonic() - image_save_start) * 1000
            loop_work_ms = (time.monotonic() - loop_start) * 1000
            diagnostic.emit("loop_complete", request_id=request_id, work_ms=loop_work_ms,
                            requested_period_ms=None if synchronous else period * 1000,
                            overrun_ms=None if synchronous else max(0.0, loop_work_ms - period * 1000),
                            image_save_ms=image_save_ms, images=image_files)
            elapsed = now() - t0
            if not synchronous and elapsed < period:
                # 用 wait 而不是 sleep，这样 q 键能立刻唤醒循环退出
                quit_event.wait(timeout=period - elapsed)
    finally:
        diagnostic.emit("cleanup_start", requests=request_id)
        # 先把正在录的一集存下来，避免丢数据
        if recorder is not None:
            try:
                recorder.stop_episode()
            except Exception as e:  # noqa: BLE001
                logging.warning("stop_episode failed: %s", e)
            recorder.stop()
        if listener is not None:
            listener.stop()
        cam_front.close()
        cam_wrist.close()
        sub.close()
        if hasattr(pusher, "close"):
            pusher.close()
        if args.display:
            cv2.destroyAllWindows()
        diagnostic.emit("cleanup_complete", requests=request_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-ip", required=True, help="Robot PC 的 IP")
    ap.add_argument("--policy-host", default="127.0.0.1")
    ap.add_argument("--policy-port", type=int, default=8010)
    ap.add_argument("--prompt", required=True, help="任务描述文本")
    ap.add_argument(
        "--front-camera",
        required=True,
        help="front ZED UVC 源，比如 0 或 /dev/video0（exterior_image_1_left）",
    )
    ap.add_argument(
        "--wrist-camera",
        required=True,
        help="wrist ZED UVC 源，比如 2 或 /dev/video2（wrist_image_left）",
    )
    ap.add_argument(
        "--camera-mode",
        choices=sorted(ZED_UVC_MODES),
        default=None,
        help="ZED UVC 预设模式；HD2K 为 4416x1242@15fps",
    )
    ap.add_argument("--camera-width", type=int, default=2560, help="ZED UVC 拼接帧宽度，HD720 通常为 2560")
    ap.add_argument("--camera-height", type=int, default=720, help="ZED UVC 拼接帧高度，HD720 通常为 720")
    ap.add_argument("--camera-fps", type=int, default=30, help="ZED 采集帧率")
    ap.add_argument("--camera-fourcc", default="YUYV", help="OpenCV 请求的 UVC fourcc；ZED 2i UVC 通常为 YUYV")
    ap.add_argument(
        "--camera-eye",
        default="LEFT",
        type=str.upper,
        choices=["LEFT", "RIGHT", "FULL"],
        help="从 ZED 左右拼接帧里取左目/右目；FULL 表示不切半",
    )
    ap.add_argument("--resize-size", type=int, default=224)
    ap.add_argument("--flip-front", action="store_true", help="如果 front 视角需要 180 翻转")
    ap.add_argument("--flip-wrist", action="store_true")
    ap.add_argument("--front-transform", choices=("none", "flip180", "hflip", "vflip"), default="none")
    ap.add_argument("--wrist-transform", choices=("none", "flip180", "hflip", "vflip"), default="none")
    ap.add_argument("--request-hz", type=float, default=3.0,
                    help="向策略服务请求的频率，推理耗时 ~0.3s 时 3Hz 刚好无空档")
    ap.add_argument("--synchronous", action="store_true",
                    help="默认等本块所选动作行全部消费完即采集观测推理下一块；可选额外停稳检查")
    ap.add_argument("--sync-action-steps", type=int, default=6,
                    help="同步模式每块执行的前 N 行，默认 6；0 表示完整模型输出（当前模型 16 行）")
    ap.add_argument("--sync-timeout", type=float, default=8.0, help="每块执行反馈等待上限，秒")
    ap.add_argument("--sync-state-timeout", type=float, default=0.25, help="同步模式机器人反馈最大年龄，秒")
    ap.add_argument("--sync-completion", choices=("consumed", "settled", "reached"), default="consumed",
                    help="consumed: 默认只等动作行消费完；settled: 额外等停稳；reached: 额外要求位置误差达标")
    ap.add_argument("--sync-max-tracking-error", type=float, default=0.03,
                    help="同步完成允许的最大实测关节跟踪偏差，rad；两种完成模式均保留此上限")
    ap.add_argument("--sync-stability-tolerance", type=float, default=0.0005,
                    help="稳定窗口内实测/参考关节位置分别相对窗口起点的最大变化，rad")
    ap.add_argument("--sync-position-tolerance", type=float, default=0.01,
                    help="reached 模式额外要求的实测与限速后参考关节角误差，rad")
    ap.add_argument("--sync-velocity-tolerance", type=float, default=0.02,
                    help="同步完成所需的最大实测关节速度，rad/s")
    ap.add_argument("--sync-settle-time", type=float, default=0.10,
                    help="完成条件需在连续新反馈中持续满足的时间，秒")
    ap.add_argument("--display", action="store_true")
    ap.add_argument("--record-dir", default=None,
                    help="开启数据采集：落盘到这个目录（LeRobot v2.1 格式，"
                         "字段对齐 DROID）。不设就不采集。")
    ap.add_argument("--record-fps", type=int, default=DROID_FPS,
                    help=f"采集频率，默认 {DROID_FPS}Hz（DROID 官方）")
    ap.add_argument("--diagnostic-log", default=None,
                    help="可选 JSONL 诊断日志：输入状态、完整动作、阶段耗时、发送前后与异常")
    ap.add_argument("--diagnostic-image-every", type=int, default=0,
                    help="每 N 次请求保存一对模型输入 JPEG（需 --diagnostic-log；0 禁用）")
    args = ap.parse_args()
    for name in ("request_hz", "sync_timeout", "sync_state_timeout", "sync_position_tolerance",
                 "sync_velocity_tolerance", "sync_settle_time", "sync_max_tracking_error", "sync_stability_tolerance"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            ap.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.sync_action_steps < 0:
        ap.error("--sync-action-steps must be non-negative")
    if args.diagnostic_image_every < 0:
        ap.error("--diagnostic-image-every must be non-negative")
    if args.diagnostic_image_every and not args.diagnostic_log:
        ap.error("--diagnostic-image-every requires --diagnostic-log")
    if args.camera_mode is not None:
        args.camera_width, args.camera_height, args.camera_fps = ZED_UVC_MODES[args.camera_mode]
    try:
        run(args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
