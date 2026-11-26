"""Exercise process supervision with harmless Python children, never hardware."""

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "terminal_log.py"
SPEC = importlib.util.spec_from_file_location("terminal_log", SCRIPT)
terminal_log = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(terminal_log)


def test_all_terminals_share_run_but_restarts_have_distinct_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("DEPLOY_LOG_ROOT", str(tmp_path))
    monkeypatch.delenv("DEPLOY_RUN_ID", raising=False)
    run = terminal_log.run_directory(new=True, name="insert_test")
    environment = dict(os.environ)
    folders = [
        subprocess.check_output(
            [sys.executable, str(SCRIPT), "prepare", "--role", role], env=environment, text=True
        ).strip()
        for role in ("terminal2_robot", "terminal4_inference", "terminal4_inference")
    ]
    assert len(set(folders)) == 3
    assert all(Path(folder).parent == run for folder in folders)


def test_invalid_run_cannot_escape_log_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DEPLOY_LOG_ROOT", str(tmp_path))
    monkeypatch.setenv("DEPLOY_RUN_ID", "../outside")
    with pytest.raises(ValueError, match="Run/role name"):
        terminal_log.run_directory()


def test_output_failure_exit_and_only_allowlisted_environment_are_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_TEST_VALUE", "must_not_be_logged")
    monkeypatch.setenv("CAMERA_FRAME_TIMEOUT", "0.12")
    monkeypatch.setenv("POSITION_ACTION_SCALE", "0.7")
    code = "import sys; print('中文 stdout', flush=True); print('stderr evidence', file=sys.stderr); sys.exit(7)"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "run",
            "--directory",
            str(tmp_path / "role"),
            "--role",
            "test",
            "--",
            sys.executable,
            "-u",
            "-c",
            code,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 7
    console = (tmp_path / "role" / "terminal.log").read_text()
    assert "[stdout] 中文 stdout" in console
    assert "[stderr] stderr evidence" in console
    manifest = json.loads((tmp_path / "role" / "process.json").read_text())
    assert manifest["exit_code"] == 7
    assert manifest["status"] == "failed"
    assert manifest["environment"]["CAMERA_FRAME_TIMEOUT"] == "0.12"
    assert manifest["environment"]["POSITION_ACTION_SCALE"] == "0.7"
    assert "must_not_be_logged" not in json.dumps(manifest)


def test_sigint_reaches_child_process_group_and_logs_flush(tmp_path):
    code = (
        "import signal,time,sys; "
        "signal.signal(signal.SIGINT, lambda *_: (print('child stopped', flush=True),sys.exit(0))); "
        "print('ready', flush=True); time.sleep(30)"
    )
    directory = tmp_path / "signal"
    supervisor = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "run",
            "--directory",
            str(directory),
            "--role",
            "test",
            "--",
            sys.executable,
            "-u",
            "-c",
            code,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            log_file = directory / "terminal.log"
            if log_file.exists() and "[stdout] ready" in log_file.read_text():
                break
            time.sleep(0.02)
        else:
            pytest.fail("Harmless test child did not start")
        supervisor.send_signal(signal.SIGINT)
        supervisor.communicate(timeout=5)
        assert supervisor.returncode == 0
        manifest = json.loads((directory / "process.json").read_text())
        assert manifest["signals"] == [signal.SIGINT]
        assert manifest["status"] == "interrupted"
        assert "[stdout] child stopped" in (directory / "terminal.log").read_text()
    finally:
        if supervisor.poll() is None:
            supervisor.send_signal(signal.SIGTERM)
            supervisor.communicate(timeout=5)


def test_launch_failure_does_not_report_success(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "run",
            "--directory",
            str(tmp_path),
            "--role",
            "test",
            "--",
            str(tmp_path / "missing-program"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 127
    manifest = json.loads((tmp_path / "process.json").read_text())
    assert manifest["status"] == "launch_failed"


def test_command_secrets_are_redacted():
    command = terminal_log.safe_argv(["program", "--api-key", "secret", "--token=hidden", "--prompt", "insert"])
    assert command == ["program", "--api-key", "<redacted>", "--token=<redacted>", "--prompt", "insert"]
