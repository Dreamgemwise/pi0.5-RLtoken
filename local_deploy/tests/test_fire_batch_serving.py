"""FIRe batching and checkpoint acceptance without GPU, sockets or hardware."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openpi_client.base_policy import BasePolicy
import pytest

from openpi.policies.fire_batch_policy import FIRE_ACTION_CONTRACT
from openpi.policies.fire_batch_policy import FireBatchPolicy

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("serve_fire", REPO / "scripts/serve_fire_policy.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


class FakePolicy(BasePolicy):
    def __init__(self):
        self.metadata = {**FIRE_ACTION_CONTRACT, "action_horizon": 15}
        self.received = []
        self.resets = 0
        self.corrupt = None

    def infer(self, obs):
        self.received.append(copy.deepcopy(obs))
        actions = np.zeros((15, 8), np.float32)
        actions[:, 0] = obs["observation/state"][0]
        actions[:, 6] = 0.7
        if self.corrupt:
            actions = self.corrupt(actions)
        return {"actions": actions, "policy_timing": {"infer_ms": 1.0}}

    def reset(self):
        self.resets += 1


def observation(batch=None):
    state = np.array([0.4, 0.2, 0.3, 1, 0, 0, 0, 0.0025, 0.0025], np.float32)
    left = np.full((8, 10, 3), 10, np.uint8)
    wrist = np.full((8, 10, 3), 20, np.uint8)
    if batch is None:
        return {
            "observation/state": state,
            "observation/images/left_view": left,
            "observation/wrist_view": wrist,
            "prompt": "insert",
            "request_metadata": {"run": 3},
        }
    result = {
        "observation/state": np.repeat(state[None], batch, axis=0),
        "observation/images/left_view": np.repeat(left[None], batch, axis=0),
        "observation/wrist_view": np.repeat(wrist[None], batch, axis=0),
        "prompt": [f"insert {i}" for i in range(batch)],
        "request_metadata": {"run": 3},
    }
    result["observation/state"][:, 0] += np.arange(batch) * 0.1
    return result


def test_single_request_stays_unbatched_and_reset_and_metadata_are_forwarded():
    raw = FakePolicy()
    policy = FireBatchPolicy(raw)
    data = observation()
    result = policy.infer(data)
    assert result["actions"].shape == (15, 8)
    assert result["policy_timing"] == {"infer_ms": 1.0}
    assert raw.received[0]["observation/state"].shape == (9,)
    assert raw.received[0]["observation/images/left_view"].shape == (8, 10, 3)
    np.testing.assert_array_equal(result["actions"][:, 7], np.zeros(15))
    policy.reset()
    assert raw.resets == 1
    metadata = policy.get_server_metadata()
    metadata["action_dim"] = 99
    assert policy.metadata["action_dim"] == raw.metadata["action_dim"] == 7


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_simulator_batch_splits_state_images_prompts_and_stacks_exact_15x8(batch):
    raw = FakePolicy()
    policy = FireBatchPolicy(raw)
    data = observation(batch)
    data["observation/images/right_view"] = data["observation/images/left_view"].copy()
    result = policy.infer(data)
    assert result["actions"].shape == (batch, 15, 8)
    assert len(raw.received) == batch
    for i, item in enumerate(raw.received):
        assert item["observation/state"].shape == (9,)
        assert item["observation/images/right_view"].shape == (8, 10, 3)
        assert item["prompt"] == f"insert {i}"
        assert item["request_metadata"] == {"run": 3}
        np.testing.assert_array_equal(result["actions"][i, :, 0], np.full(15, data["observation/state"][i, 0]))
    assert result["policy_timing"]["batch_size"] == batch
    assert not result["actions"][..., 7].any()


def test_simulator_batch_can_broadcast_one_instruction():
    raw = FakePolicy()
    data = observation(2)
    data["prompt"] = "insert"
    FireBatchPolicy(raw).infer(data)
    assert [x["prompt"] for x in raw.received] == ["insert", "insert"]


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.update({"observation/state": np.zeros((0, 9))}),
        lambda x: x.update({"observation/state": np.zeros((2, 8))}),
        lambda x: x.update({"observation/state": np.full((2, 9), np.nan)}),
        lambda x: x.update({"observation/wrist_view": np.zeros((1, 8, 10, 3), np.uint8)}),
        lambda x: x.update({"observation/images/left_view": np.zeros((2, 8, 10, 4), np.uint8)}),
        lambda x: x.update({"prompt": ["only one"]}),
        lambda x: x.pop("observation/wrist_view"),
    ],
)
def test_mismatched_batch_is_rejected_before_any_inference(change):
    raw = FakePolicy()
    data = observation(2)
    change(data)
    with pytest.raises(ValueError, match="FIRe"):
        FireBatchPolicy(raw).infer(data)
    assert not raw.received


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.update(action_space="joint_position"),
        lambda x: x.pop("translation_scale_m"),
        lambda x: x.update(action_horizon=True),
        lambda x: x.update(action_dim=True),
    ],
)
def test_other_policy_or_missing_contract_cannot_be_relabelled_as_fire(change):
    raw = FakePolicy()
    change(raw.metadata)
    with pytest.raises(ValueError, match="FIRe"):
        FireBatchPolicy(raw)


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x[:, :7],
        lambda x: x[:14],
        lambda x: np.concatenate([x[:, :7], np.ones((15, 1))], axis=1),
        lambda x: np.concatenate([x[:, :6], np.full((15, 1), 1.1), x[:, 7:]], axis=1),
        lambda x: np.full_like(x, np.nan),
    ],
)
def test_invalid_policy_outputs_are_rejected(change):
    raw = FakePolicy()
    raw.corrupt = change
    with pytest.raises(ValueError, match="FIRe"):
        FireBatchPolicy(raw).infer(observation())


def checkpoint_fixture(tmp_path):
    checkpoint = tmp_path / "checkpoint/1"
    (checkpoint / "params").mkdir(parents=True)
    (checkpoint / "params/manifest.ocdbt").write_text("fixture")
    (checkpoint / "params/_METADATA").write_text("{}")
    (checkpoint / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 1}))
    expected = {
        **FIRE_ACTION_CONTRACT,
        "action_horizon": 15,
        "initialization_model": "pi05_droid",
        "rtc_enabled": False,
        "training_recipe": "fire_droid_delta7_vision_full_action_full_language_lora_40k",
    }
    configured = tmp_path / "assets" / server.ASSET_ID
    saved = checkpoint / "assets" / server.ASSET_ID
    configured.mkdir(parents=True)
    saved.mkdir(parents=True)
    norm = {
        "norm_stats": {
            name: {
                "mean": [0.0] * dimension,
                "std": [1.0] * dimension,
                "q01": [-1.0] * dimension,
                "q99": [1.0] * dimension,
            }
            for name, dimension in [("state", 9), ("actions", 7)]
        }
    }
    for p in [configured / "norm_stats.json", saved / "norm_stats.json"]:
        p.write_text(json.dumps(norm))
    (checkpoint / "assets/conversion_policy_metadata.json").write_text(json.dumps(expected))
    digest = hashlib.sha256((configured / "norm_stats.json").read_bytes()).hexdigest()
    provenance = {
        "norm_stats_sha256": digest,
        "action_dimensions": 7,
        "observation_dimensions": 9,
        "wire_action_dimensions": 8,
        "zero_padding_column": 7,
        "padding_dimensions_excluded_from_norm": True,
        "action_horizon": 15,
        "native_translation_scale_m": 0.05,
        "action_sequence_key": "target.eef_pose",
        "gripper_sequence_key": "target.gripper_position",
        "action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
        "gripper_action_trained": True,
        "input_quaternion": "wxyz",
    }
    (configured / "norm_stats_provenance.json").write_text(json.dumps(provenance))
    cfg = SimpleNamespace(
        name=server.CONFIG_NAME,
        policy_metadata=expected,
        model=SimpleNamespace(action_horizon=15, action_dim=32),
        data=SimpleNamespace(
            repo_id=server.ASSET_ID, assets=SimpleNamespace(asset_id=server.ASSET_ID, assets_dir="assets")
        ),
    )
    return checkpoint, cfg


def test_preflight_accepts_matching_committed_checkpoint_without_model_loading(tmp_path):
    checkpoint, cfg = checkpoint_fixture(tmp_path)
    result = server.validate_checkpoint(checkpoint, cfg, repo=tmp_path)
    assert result["checkpoint_committed"]
    assert result["all_checkpoint_metadata_match"]
    assert result["normalization_arrays_match"]
    assert result["robot_connections"] == result["camera_connections"] == 0


@pytest.mark.parametrize("change", ["commit", "recipe", "norm", "padding_contract", "horizon"])
def test_preflight_rejects_uncommitted_or_mismatched_training_assets(tmp_path, change):
    checkpoint, cfg = checkpoint_fixture(tmp_path)
    if change == "commit":
        (checkpoint / "_CHECKPOINT_METADATA").write_text("{}")
    elif change == "recipe":
        p = checkpoint / "assets/conversion_policy_metadata.json"
        v = json.loads(p.read_text())
        v["training_recipe"] = "old_six_dimensional_model"
        p.write_text(json.dumps(v))
    elif change == "norm":
        p = checkpoint / "assets" / server.ASSET_ID / "norm_stats.json"
        v = json.loads(p.read_text())
        v["norm_stats"]["actions"]["mean"][0] = 1
        p.write_text(json.dumps(v))
    elif change == "padding_contract":
        p = tmp_path / "assets" / server.ASSET_ID / "norm_stats_provenance.json"
        v = json.loads(p.read_text())
        v["wire_action_dimensions"] = 7
        p.write_text(json.dumps(v))
    else:
        cfg.model.action_horizon = 16
    with pytest.raises(ValueError, match="FIRe"):
        server.validate_checkpoint(checkpoint, cfg, repo=tmp_path)


def test_serve_cli_defaults_to_localhost_and_dedicated_port():
    args = server.parse_args(["--checkpoint", "/some/checkpoint"])
    assert (args.host, args.port) == ("127.0.0.1", 8020)
    assert not args.check_assets_only
