"""Use a harmless temporary TCP listener; no models, GPU or robot connections."""

import errno
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "check_policy_port.py"
SPEC = importlib.util.spec_from_file_location("check_policy_port", SCRIPT)
port_check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(port_check)


def test_occupied_listener_is_rejected_and_preserved():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("0.0.0.0", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(OSError) as error:
            port_check.check_bindable("0.0.0.0", port)
        assert error.value.errno == errno.EADDRINUSE
        result = subprocess.run([sys.executable, str(SCRIPT), "--port", str(port)], capture_output=True, text=True)
        assert result.returncode == 1
        assert f"策略端口 {port} 已被占用" in result.stderr and "本次未加载模型" in result.stderr
        assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1


def test_released_port_passes_and_preflight_does_not_keep_it():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("0.0.0.0", 0))
        port = listener.getsockname()[1]
    port_check.check_bindable("0.0.0.0", port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as replacement:
        replacement.bind(("0.0.0.0", port))
        replacement.listen()


def test_real_launcher_checks_port_before_checkpoint_or_model_loading(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("0.0.0.0", 0))
        listener.listen()
        port = listener.getsockname()[1]
        env = dict(os.environ, POSITION_POLICY_PORT=str(port), POSITION_POLICY_DIR=str(tmp_path / "missing"),
                   DEPLOY_LOG_ROOT=str(tmp_path / "logs"), DEPLOY_RUN_ID="port_preflight_test")
        result = subprocess.run(["bash", str(SCRIPT.with_name("start_position_policy_local.sh"))],
                                env=env, capture_output=True, text=True, timeout=15)
        output = result.stdout + result.stderr
        assert result.returncode == 1 and f"策略端口 {port} 已被占用" in output
        assert "params or position normalization assets missing" not in output
        assert "Executing: conda run" not in output
        assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1


@pytest.mark.parametrize("port", [0, -1, 65536])
def test_invalid_port_is_rejected(port):
    with pytest.raises(ValueError, match="between 1 and 65535"):
        port_check.check_bindable("0.0.0.0", port)
