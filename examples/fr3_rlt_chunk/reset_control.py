"""Reset coordination through the existing rollout owner, never a second FCI client."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import socket
import stat
import threading
import time

TARGET_ID = "insert_123eps_episode109_start_v1"
TERMINAL_STATES = {"complete", "failed", "cancelled"}
SERVER_STATES = {"idle", "braking", "opening", "lifting", "returning", "settling", *TERMINAL_STATES}


class ResetCoordinator:
    """Local gate; physical reset phases and completion are owned by C++."""
    def __init__(self):
        self.active = False
        self.phase = "idle"
        self.command_id = None
        self.error = ""
        self.requested_at = None
        self.last_reported = None

    def begin(self, control, *, episode, can_send, now=None):
        if episode:
            raise ValueError("先按Y/X结束本条，或Back/p中断，再复位；复位动作不会混入训练episode")
        if not can_send:
            raise ValueError("预览模式不能复位")
        if self.active:
            raise ValueError("正在复位，重复请求已忽略")
        if control.get("reset_supported") is not True:
            raise ValueError("当前终端2不支持chunk RLT同服务复位，请更新后重启终端2和终端4；模型服务可保留")
        if control.get("reset_state", "idle") not in {"idle", *TERMINAL_STATES}:
            raise ValueError("控制端仍在执行或取消上一条复位，请等待终态确认")
        self.active = True
        self.phase = "waiting_hold"
        self.command_id = None
        self.error = ""
        self.requested_at = time.monotonic() if now is None else now
        self.last_reported = None

    def cancel(self):
        if self.active:
            self.phase = "cancelling"

    def poll(self, control, session, *, handoff_pending, now=None):
        """Return (packet, event) without IO; main thread alone sends packet."""
        if not self.active:
            return None, None
        now = time.monotonic() if now is None else now
        hold_confirmed = (not handoff_pending and control.get("session_id") == session.session_id
                          and control.get("epoch") == session.epoch and control.get("owner") == "hold")
        if self.phase == "waiting_hold" and hold_confirmed:
            packet = session.packet("reset", target_id=TARGET_ID)
            self.command_id = packet["command_id"]
            self.requested_at = now
            self.phase = "request_sent"
            return packet, {"event": "reset_command_sent", "command_id": self.command_id,
                            "target_id": TARGET_ID}
        server_state = control.get("reset_state", "idle")
        if server_state not in SERVER_STATES:
            raise RuntimeError(f"Unknown reset state from controller: {server_state!r}")
        if self.phase == "cancelling" and hold_confirmed and server_state in {"idle", *TERMINAL_STATES}:
            self.active = False
            self.phase = "cancelled"
            return None, {"event": "reset_cancelled", "command_id": self.command_id,
                          "server_reset_state": server_state}
        matching = control.get("reset_command_id") == self.command_id and self.command_id is not None
        if matching:
            self.phase = "cancelling" if self.phase == "cancelling" else server_state
            self.error = str(control.get("reset_error", ""))
            if server_state in TERMINAL_STATES and self.phase != "cancelling":
                self.active = False
            current = (self.phase, self.error, self.active)
            if current != self.last_reported:
                self.last_reported = current
                return None, {"event": "reset_progress", "state": self.phase,
                              "command_id": self.command_id, "error": self.error,
                              "active": self.active, "target_id": TARGET_ID}
        elif self.phase == "request_sent" and now-self.requested_at > 1.:
            # A delayed reset must not start after this client has reopened
            # the START/RB gate. Revoke its epoch and wait for bounded hold.
            self.phase = "cancelling"
            self.error = "控制端未确认复位请求，已请求取消；等待新hold交接和制动确认"
            return None, {"event": "reset_ack_timeout", "state": self.phase, "error": self.error,
                          "active": True, "command_id": self.command_id,
                          "requires_hold_cancel": True}
        return None, None

    def status(self):
        return {"active": self.active, "state": self.phase, "command_id": self.command_id,
                "error": self.error, "target_id": TARGET_ID}


class ControlRequest:
    def __init__(self, command):
        self.command = command
        self.done = threading.Event()
        self.result = None
        self.expires = time.monotonic()+2.

    @property
    def expired(self):
        return time.monotonic() > self.expires

    def reply(self, accepted, **fields):
        self.result = {"accepted": bool(accepted), **fields}
        self.done.set()


class LocalControlServer:
    """AF_UNIX requests are queued; its worker cannot send robot commands."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.parent.chmod(0o700)
        if len(str(self.path).encode()) >= 104:
            raise ValueError("Local control socket path is too long")
        if self.path.exists() or self.path.is_symlink():
            info = self.path.lstat()
            if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise RuntimeError("Refusing to replace a foreign or non-socket control path")
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(.2)
                if probe.connect_ex(str(self.path)) == 0:
                    raise RuntimeError("Another Base40k rollout owns this control socket")
            self.path.unlink()
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.bind(str(self.path))
        self.path.chmod(0o600)
        self.sock.listen(4)
        self.sock.settimeout(.1)
        self.requests = queue.Queue(8)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.snapshot = {"state": "starting", "reset": {"state": "idle", "active": False}}
        self.identity = self.path.stat().st_ino
        self.thread = threading.Thread(target=self._serve, daemon=True, name="base40k-local-control")
        self.thread.start()

    def update(self, **fields):
        with self.lock:
            self.snapshot = fields

    def pending(self):
        found = []
        while True:
            try: found.append(self.requests.get_nowait())
            except queue.Empty: return found

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(1.)
                try:
                    data = b""
                    while b"\n" not in data and len(data) <= 1024:
                        block = conn.recv(1025-len(data))
                        if not block: break
                        data += block
                    if len(data) > 1024:
                        raise ValueError("Local command is too large")
                    message = json.loads(data)
                    if not isinstance(message, dict) or set(message) != {"command"}:
                        raise ValueError("Expected one local command")
                    command = message["command"]
                    if not isinstance(command, str):
                        raise ValueError("Local command must be a string")
                    if command == "status":
                        with self.lock: result = {"accepted": True, **self.snapshot}
                    elif command in {"reset", "cancel"}:
                        request = ControlRequest(command)
                        self.requests.put_nowait(request)
                        result = request.result if request.done.wait(2.) else {
                            "accepted": False, "error": "主控制线程未及时确认请求"}
                    else:
                        raise ValueError("Command must be reset, cancel or status")
                except (ValueError, OSError, queue.Full) as error:
                    result = {"accepted": False, "error": str(error)}
                try: conn.sendall((json.dumps(result, ensure_ascii=False)+"\n").encode())
                except OSError: pass

    def close(self):
        self.stop.set()
        self.sock.close()
        self.thread.join(timeout=2.)
        if self.path.exists() and self.path.lstat().st_ino == self.identity:
            self.path.unlink()


def local_command(path, command):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(3.)
        client.connect(str(path))
        client.sendall((json.dumps({"command": command})+"\n").encode())
        data = b""
        while b"\n" not in data and len(data) <= 8192:
            part = client.recv(8193-len(data))
            if not part: break
            data += part
    return json.loads(data)
