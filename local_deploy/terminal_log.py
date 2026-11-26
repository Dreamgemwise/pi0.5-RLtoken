"""Keep terminal output and launch context without changing the child command.

Uses only the Python standard library; it does not connect to the robot.
"""

from __future__ import annotations

import argparse
import codecs
from contextlib import suppress
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import selectors
import shlex
import signal
import socket
import subprocess
import sys
import tarfile
import time
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
ENV_KEYS = (
    "DEPLOY_RUN_ID",
    "ROBOT_FCI_IP",
    "ROBOT_HOST",
    "BIND",
    "DYNAMICS_FACTOR",
    "POSITION_ACCELERATION_FACTOR",
    "POSITION_JERK_FACTOR",
    "POSITION_DEPLOY_PROFILE",
    "CONTROLLER_MODE",
    "GRIPPER_STATE_TIMEOUT",
    "POSITION_REFERENCE_MODE",
    "POSITION_QUEUE_MODE",
    "POSITION_LOOKAHEAD_SEC",
    "POSITION_OVERLAP_STEPS",
    "POSITION_MIN_OVERLAP_STEPS",
    "POSITION_POLICY_PORT",
    "POSITION_POLICY_DIR",
    "POSITION_CONFIG",
    "POSITION_EMA_ALPHA",
    "POSITION_EMA_BLEND",
    "POSITION_ACTION_SCALE",
    "CARTESIAN_POLICY_PORT",
    "CARTESIAN_POLICY_DIR",
    "CARTESIAN_DATASET",
    "CARTESIAN_DATASET_DIR",
    "CARTESIAN_MAX_TRANSLATION_VELOCITY",
    "CARTESIAN_MAX_TRANSLATION_ACCELERATION",
    "CARTESIAN_MAX_TRANSLATION_JERK",
    "CARTESIAN_MAX_ROTATION_VELOCITY",
    "CARTESIAN_MAX_ROTATION_ACCELERATION",
    "CARTESIAN_MAX_ROTATION_JERK",
    "CARTESIAN_LOOKAHEAD_SEC",
    "IK_MAX_JOINT_JUMP_RAD",
    "ROBOT_STATE_TIMEOUT",
    "MAX_CHUNK_AGE",
    "BOUNDARY_BLEND_STEPS",
    "RTC_EXECUTE_HORIZON",
    "RTC_GUIDANCE",
    "NO_SEND",
    "DISPLAY_IMAGES",
    "EMA_ALPHA",
    "NO_GRIPPER",
    "TIME_TO_GO",
    "FR3_BUILD_DIR",
    "INSERT_DATASET_DIR",
    "POLICY_HOST",
    "POLICY_PORT",
    "POLICY_CONFIG",
    "POLICY_DIR",
    "PROMPT",
    "FRONT_CAMERA",
    "WRIST_CAMERA",
    "CAMERA_MODE",
    "CAMERA_EYE",
    "CAMERA_FOURCC",
    "CAMERA_FRAME_TIMEOUT",
    "REQUEST_HZ",
    "FRONT_TRANSFORM",
    "WRIST_TRANSFORM",
    "FLIP_FRONT",
    "FLIP_WRIST",
    "RECORD_DIR",
    "DIAGNOSTIC_IMAGE_EVERY",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "PYTHONPATH",
    "PYTHONUNBUFFERED",
)


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def validate_name(value: str) -> str:
    if not SAFE_NAME.fullmatch(value):
        raise ValueError("Run/role name must start with a letter or number and contain only letters, numbers, _, -, .")
    return value


def log_root() -> Path:
    return Path(os.environ.get("DEPLOY_LOG_ROOT", REPO_ROOT / "logs")).expanduser().resolve()


def run_directory(*, new: bool = False, name: str | None = None) -> Path:
    root = log_root()
    root.mkdir(parents=True, exist_ok=True)
    # All four terminals share the active run. An explicit DEPLOY_RUN_ID overrides it.
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        explicit = name or os.environ.get("DEPLOY_RUN_ID")
        active = root / ".active_run"
        if explicit:
            run_id = validate_name(explicit)
        elif not new and active.exists():
            run_id = validate_name(active.read_text().strip())
        else:
            run_id = dt.datetime.now().astimezone().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        run_dir = root / run_id
        run_dir.mkdir(exist_ok=True)
        if new or not active.exists():
            temporary = root / (".active_run." + uuid.uuid4().hex)
            temporary.write_text(run_id + "\n")
            temporary.replace(active)
        return run_dir


def safe_argv(command: list[str]) -> list[str]:
    result: list[str] = []
    redact_next = False
    sensitive = {"--api-key", "--token", "--password", "--secret", "--authorization"}
    for value in command:
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        key, equals, _ = value.partition("=")
        if key.lower() in sensitive:
            result.append(key + "=<redacted>" if equals else key)
            redact_next = not equals
        else:
            result.append(value)
    return result


def git_state() -> dict:
    result = {}
    for key, args in (("commit", ["rev-parse", "HEAD"]), ("changes", ["status", "--short"])):
        try:
            completed = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=3, check=False
            )
            result[key] = completed.stdout.strip() if completed.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            result[key] = None
    return result


def run_logged(directory: Path, role: str, command: list[str]) -> int:
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise ValueError("No command supplied after --")
    directory.mkdir(parents=True, exist_ok=True)
    log_file = (directory / "terminal.log").open("a", encoding="utf-8", buffering=1)
    manifest_path = directory / "process.json"
    manifest = {
        "role": role,
        "run_id": directory.parent.name,
        "start_utc": utc_now(),
        "start_unix_s": time.time(),
        "status": "starting",
        "cwd": os.getcwd(),
        "argv": safe_argv(command),
        "wrapper_pid": os.getpid(),
        "hostname": socket.gethostname(),
        "kernel": platform.release(),
        "platform": platform.platform(),
        "environment": {key: os.environ[key] for key in ENV_KEYS if key in os.environ},
        "git": git_state(),
        "log_directory": str(directory),
    }

    def save_manifest() -> None:
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(manifest_path)

    def emit(stream: str, value: str) -> None:
        nonlocal log_file
        line = f"{utc_now()} [{role}] [{stream}] {value}\n"
        if log_file is not None:
            try:
                log_file.write(line)
            except OSError as exc:
                # A full disk must not kill the supervisor and leave a running controller behind.
                manifest["log_write_error"] = str(exc)
                with suppress(OSError):
                    log_file.close()
                log_file = None
                sys.stderr.write(f"Terminal log write failed: {exc}\n")
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except BrokenPipeError:
            pass

    save_manifest()
    emit("supervisor", "log_directory=" + str(directory))
    emit("supervisor", "command=" + shlex.join(safe_argv(command)))
    child_environment = dict(os.environ)
    child_environment.setdefault("PYTHONUNBUFFERED", "1")
    child = None
    pending_signals: list[int] = []
    deferred_signals: list[int] = []

    def forward_signal(signum: int, _frame) -> None:
        pending_signals.append(signum)
        if child is not None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signum)
        else:
            deferred_signals.append(signum)

    # Install before spawning: Ctrl+C while writing the PID manifest must also
    # reach an already-running controller, rather than stopping only this wrapper.
    previous_handlers = {sig: signal.signal(sig, forward_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        child = subprocess.Popen(
            command,
            stdin=None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env=child_environment,
        )
    except OSError as exc:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        manifest.update(status="launch_failed", end_utc=utc_now(), exception=repr(exc), exit_code=127)
        save_manifest()
        emit("supervisor", "launch_failed=" + repr(exc))
        if log_file is not None:
            log_file.close()
        return 127

    for signum in deferred_signals:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signum)

    manifest.update(status="running", child_pid=child.pid)
    try:
        save_manifest()
    except OSError as exc:
        emit("supervisor", "cannot_update_manifest=" + repr(exc))
    selector = selectors.DefaultSelector()
    buffers = {"stdout": "", "stderr": ""}
    decoders = {name: codecs.getincrementaldecoder("utf-8")("replace") for name in buffers}
    for stream, pipe in (("stdout", child.stdout), ("stderr", child.stderr)):
        os.set_blocking(pipe.fileno(), False)
        selector.register(pipe, selectors.EVENT_READ, stream)
    signal_history = []
    try:
        while selector.get_map():
            while pending_signals:
                signum = pending_signals.pop(0)
                signal_history.append(signum)
                emit("supervisor", f"forwarded_signal={signal.Signals(signum).name} process_group={child.pid}")
            for key, _ in selector.select(timeout=0.1):
                stream = key.data
                data = os.read(key.fd, 65536)
                if not data:
                    remainder = buffers[stream] + decoders[stream].decode(b"", final=True)
                    if remainder:
                        emit(stream, remainder)
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                buffers[stream] += decoders[stream].decode(data)
                lines = buffers[stream].split("\n")
                buffers[stream] = lines.pop()
                for line in lines:
                    emit(stream, line.rstrip("\r"))
                # Bound memory for a progress bar or a native library that never writes a newline.
                if len(buffers[stream]) > 16384:
                    emit(stream, buffers[stream])
                    buffers[stream] = ""
        return_code = child.wait()
    finally:
        selector.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    # A child can close both pipes immediately after handling the signal.
    # Preserve the signal even if there is no next selector iteration.
    for signum in pending_signals:
        signal_history.append(signum)
        emit("supervisor", f"forwarded_signal={signal.Signals(signum).name} process_group={child.pid}")
    exit_code = return_code if return_code >= 0 else 128 - return_code
    manifest.update(
        status="interrupted" if signal_history else ("completed" if exit_code == 0 else "failed"),
        end_utc=utc_now(),
        end_unix_s=time.time(),
        exit_code=exit_code,
        child_return_code=return_code,
        signals=signal_history,
    )
    emit("supervisor", f"process_finished exit_code={exit_code} child_return_code={return_code}")
    try:
        save_manifest()
    except OSError as exc:
        emit("supervisor", "cannot_save_final_manifest=" + repr(exc))
    if log_file is not None:
        log_file.close()
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    new = commands.add_parser("new-run", help="Choose a new shared experiment folder; does not start any process")
    new.add_argument("--name")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--role", required=True)
    run = commands.add_parser("run")
    run.add_argument("--directory", type=Path, required=True)
    run.add_argument("--role", required=True)
    run.add_argument("command", nargs=argparse.REMAINDER)
    commands.add_parser("path", help="Print the active experiment directory")
    commands.add_parser("bundle", help="Archive the active experiment without deleting logs")
    args = parser.parse_args()
    if args.operation == "new-run":
        print(run_directory(new=True, name=args.name))
    elif args.operation == "prepare":
        role = validate_name(args.role)
        name = role + "_" + dt.datetime.now().astimezone().strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
        directory = run_directory() / name
        directory.mkdir()
        print(directory)
    elif args.operation == "run":
        return run_logged(args.directory.resolve(), validate_name(args.role), args.command)
    elif args.operation == "path":
        print(run_directory())
    elif args.operation == "bundle":
        directory = run_directory()
        output = REPO_ROOT / "tmp" / "diagnostics"
        output.mkdir(parents=True, exist_ok=True)
        archive = output / (
            directory.name
            + "_"
            + dt.datetime.now().astimezone().strftime("%H%M%S")
            + "_"
            + uuid.uuid4().hex[:6]
            + ".tar.gz"
        )
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(directory, arcname=directory.name, filter=lambda info: None if info.issym() else info)
        print(archive)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"Logging setup failed: {error}", file=sys.stderr)
        sys.exit(2)
