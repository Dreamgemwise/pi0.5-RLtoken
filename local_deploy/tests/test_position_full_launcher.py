"""Full-position startup/idle-queue contracts; no GPU, model or SSH access."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = spec_from_file_location("full_position_queue", ROOT / "local_deploy/queue_position_full_server.py")
queue = module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(queue)


def test_busy_process_blocks_queue_even_if_utilization_is_zero():
    snapshot = queue.parse_snapshot("0, GPU-a, Card, 97887, 10, 0\n", "GPU-a, 42\n")
    assert not queue.idle(snapshot[0])


def test_unknown_gpu_fields_fail_closed():
    with pytest.raises(ValueError):
        queue.parse_snapshot("0, GPU-a, Card, 97887, N/A, 0\n", "")
    with pytest.raises(ValueError):
        queue.parse_snapshot("", "")
    with pytest.raises(ValueError):
        queue.parse_snapshot("0, GPU-a, Card, 97887, 20, 0\n", "GPU-a, 42, unexpected\n")


def test_three_idle_checks_uuid_identity_and_busy_reset():
    kwargs = dict(memory_limit_mib=2048, utilization_limit=10)
    cards = queue.parse_snapshot("0, GPU-a, Card, 97887, 100, 0\n1, GPU-b, Card, 97887, 100, 0\n", "")
    counts = {}
    assert queue.eligible_gpu(cards, [0, 1], counts, 3, **kwargs) is None
    assert queue.eligible_gpu(cards, [0, 1], counts, 3, **kwargs) is None
    cards[0]["compute_pids"] = [99]
    assert queue.eligible_gpu(cards, [0, 1], counts, 3, **kwargs)["uuid"] == "GPU-b"
    assert counts["GPU-a"] == 0
    replacement = queue.parse_snapshot("0, GPU-new, Card, 97887, 100, 0\n", "")
    assert queue.eligible_gpu(replacement, [0], counts, 3, **kwargs) is None
    assert counts == {"GPU-new": 1}


def test_idle_thresholds_are_strict():
    card = queue.parse_snapshot("0, GPU-a, Card, 97887, 2048, 0\n", "")[0]
    assert not queue.idle(card)
    card.update(memory_used_mib=100, utilization_percent=10)
    assert not queue.idle(card)


def test_launch_uses_uuid_and_independent_full40k_experiment(tmp_path):
    script = tmp_path / "local_deploy/train_position_full_pipeline.sh"
    args, env = queue.build_launch(tmp_path, queue.EXPERIMENT, "GPU-a", microbatch=2,
                                   accumulation=8, steps=40000, launch_script=script)
    assert args == ["bash", str(script)]
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-a"
    assert (env["BATCH_SIZE"], env["GRADIENT_ACCUMULATION_STEPS"], env["STEPS"],
            env["FSDP_DEVICES"], env["RESUME"]) == ("2", "8", "40000", "1", "0")
    assert env["EXP_NAME"] == queue.EXPERIMENT


def test_atomic_state_file(tmp_path):
    path = tmp_path / "new/queue.json"
    queue.write_state(path, dict(status="queued"))
    queue.write_state(path, dict(status="running", training_pid=42))
    assert json.loads(path.read_text()) == dict(status="running", training_pid=42)
    assert not list(path.parent.glob("*.tmp"))


def test_queue_runs_pipeline_on_idle_gpu_and_persists_completion(tmp_path, monkeypatch):
    script = tmp_path / "local_deploy/owned_pipeline.sh"
    script.parent.mkdir()
    script.write_text('printf "%s %s %s %s\\n" "$CUDA_VISIBLE_DEVICES" "$STEPS" "$BATCH_SIZE" "$GRADIENT_ACCUMULATION_STEPS"\n')
    cards = queue.parse_snapshot("0, GPU-busy, Card, 97887, 30000, 80\n1, GPU-idle, Card, 97887, 10, 0\n", "GPU-busy, 42\n")
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: cards)
    monkeypatch.setattr(sys, "argv", ["queue", "--repo-root", str(tmp_path), "--gpu-indices", "0,1",
        "--idle-checks", "1", "--launch-script", "local_deploy/owned_pipeline.sh"])
    with pytest.raises(SystemExit) as finished:
        queue.main()
    assert finished.value.code == 0
    status = json.loads((tmp_path / "tmp/server_setup" / (queue.EXPERIMENT + ".queue.json")).read_text())
    assert status["status"] == "completed" and status["gpu_uuid"] == "GPU-idle"
    assert status["command"] == ["bash", str(script)]
    assert "GPU-idle 40000 2 8" in Path(status["log_path"]).read_text()


def test_queue_refuses_existing_formal_checkpoint(tmp_path, monkeypatch):
    script = tmp_path / "local_deploy/owned_pipeline.sh"
    script.parent.mkdir(); script.write_text('exit 99\n')
    (tmp_path / "checkpoints" / queue.CONFIG / queue.EXPERIMENT).mkdir(parents=True)
    cards = queue.parse_snapshot("0, GPU-idle, Card, 97887, 10, 0\n", "")
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: cards)
    monkeypatch.setattr(sys, "argv", ["queue", "--repo-root", str(tmp_path), "--idle-checks", "1",
        "--launch-script", "local_deploy/owned_pipeline.sh"])
    with pytest.raises(RuntimeError, match="overwrite/resume"):
        queue.main()
    status = json.loads((tmp_path / "tmp/server_setup" / (queue.EXPERIMENT + ".queue.json")).read_text())
    assert status["status"] == "failed" and "training_pid" not in status


def script_env():
    env = {k: v for k, v in os.environ.items() if k not in ["STEPS", "BATCH_SIZE",
        "GRADIENT_ACCUMULATION_STEPS", "FSDP_DEVICES", "RESUME", "EXP_NAME", "PI05_PYTHON"]}
    env["PI05_PYTHON"] = sys.executable
    return env


def test_full_launcher_preflight_is_cpu_only_and_checks_real_position_inputs():
    result = subprocess.run(["bash", str(ROOT / "local_deploy/train_position_full_server.sh"), "--check-inputs"],
                            cwd=ROOT, env=script_env(), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout.strip())
    assert output["full_finetune"] is True
    assert output["config"] == queue.CONFIG
    assert (output["episodes"], output["frames"], output["fps"], output["effective_batch"], output["optimizer_steps"]) == (123, 43210, 15, 16, 40000)
    assert output["robot_connected"] is False


@pytest.mark.parametrize("overrides", [{"FSDP_DEVICES": "2"}, {"EXP_NAME": "../old20k"}, {"STEPS": "0"}])
def test_invalid_training_overrides_fail_before_training(overrides):
    env = script_env(); env.update(overrides)
    result = subprocess.run(["bash", str(ROOT / "local_deploy/train_position_full_server.sh"), "--check-inputs"],
                            cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Command:" not in result.stdout
