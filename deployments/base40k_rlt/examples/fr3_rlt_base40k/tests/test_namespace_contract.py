"""Reject cross-family assets before serving or constructing a learner."""
import json

import numpy as np
import pytest

from examples.fr3_rlt_base40k.actor import ActorConfig, ResidualPolicy
from examples.fr3_rlt_base40k.feature_policy import FeaturePolicy, load_token
from examples.fr3_rlt_base40k.stage1 import checked_cache
from examples.fr3_rlt_base40k.tests.test_actor_replay import fixture_events
from examples.fr3_rlt_base40k.replay import build_transitions
from examples.fr3_rlt_base40k import feature_policy


def test_droid_h15_actor_config_cannot_load():
    with pytest.raises(ValueError, match="H50"):
        ActorConfig(horizon=15)


def test_old_actor_format_is_rejected_before_parameter_read(tmp_path):
    path = tmp_path / "actor.npz"
    np.savez(path, metadata=np.array(json.dumps({"format": "fr3_xyz_rlt_v1"})))
    with pytest.raises(ValueError, match="Incompatible"):
        ResidualPolicy.load(path)


def test_old_token_is_rejected_before_parameter_read(tmp_path):
    path = tmp_path / "token.npz"
    np.savez(path, __metadata__=np.array(json.dumps({"format": "fr3_droid_h15_rlt_token_v1"})))
    with pytest.raises(ValueError, match="source"):
        load_token(path, {"id": "Base-only"})


def test_old_feature_cache_is_rejected(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"format": "fr3_droid_h15_feature_cache_v1"}))
    with pytest.raises(ValueError, match="format"):
        checked_cache(path)


def test_named_base_cache_cannot_bind_droid_source(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"format": "fr3_base40k_h50_feature_cache_v1",
                               "source": {"config": "pi05_fr3_droid_other", "id": "old"}}))
    with pytest.raises(ValueError, match="Base40k"):
        checked_cache(path)


@pytest.mark.parametrize("external_kind", ["checkpoint", "dataset"])
def test_loader_rejects_external_checkpoint_or_dataset_before_model_load(tmp_path, monkeypatch, external_kind):
    checkpoint = tmp_path / "owned_checkpoint"
    dataset = tmp_path / "owned_dataset"
    external = tmp_path / "external"
    for path in [checkpoint, dataset, external]:
        path.mkdir()
    monkeypatch.setattr(feature_policy, "DEFAULT_CHECKPOINT", checkpoint)
    monkeypatch.setattr(feature_policy, "DEFAULT_DATASET", dataset)
    chosen_checkpoint = external if external_kind == "checkpoint" else checkpoint
    chosen_dataset = external if external_kind == "dataset" else dataset
    with pytest.raises(ValueError, match="deployment-owned"):
        feature_policy.load_feature_policy(chosen_checkpoint, chosen_dataset)


def test_feature_wrapper_cannot_wrap_droid_policy():
    class Droid:
        _is_pytorch_model = False
        _is_rtc_model = False
        metadata = {"action_horizon": 15, "action_dim": 8, "initialization_model": "pi05_droid"}
    with pytest.raises(ValueError, match="Base initializer"):
        FeaturePolicy(Droid(), source={"id": "DROID-not-Base"})


def test_h50_replay_keeps_real_intervals_after_one_second():
    events = fixture_events(count=4)
    for event in events:
        if event["event"] == "execution":
            event["timestamp"] += 1.8
            event["target_timestamp"] += 1.8
        elif event["event"] == "episode_end":
            event["timestamp"] += 1.8
    transitions, report = build_transitions(events)
    assert len(transitions) == 3 and report["terminal_reward_attached"]
    assert all(t["low"] >= 28 for t in transitions)
    assert all(t["ref_chunk"].shape == (50, 8) for t in transitions)


def test_replay_does_not_fabricate_execution_beyond_h50():
    events = fixture_events(count=4)
    for event in events:
        if event["event"] == "execution":
            event["timestamp"] += 4
            event["target_timestamp"] += 4
    transitions, report = build_transitions(events)
    assert not transitions and report["invalid_samples"] == 4
