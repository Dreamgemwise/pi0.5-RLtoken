import json
from pathlib import Path

import numpy as np
import pytest

from examples.fr3_rlt_base40k import init_actor
from examples.fr3_rlt_base40k.actor import ActorConfig, ResidualPolicy
from examples.fr3_rlt_base40k.learn import RLTTrainer, episode_paths


def token(path, initial_source, **changes):
    metadata = {"format": init_actor.TOKEN_FORMAT, "source": initial_source, "sft_frozen": True,
                "rlt_alpha": 0.0, "steps": 5, "image_only": True,
                "feature_kind": "post_transformer_image_prefix",
                "config": {"input_dim": 2048, "embed_dim": 2048, "num_rl_tokens": 1}}
    metadata.update(changes)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, __metadata__=np.array(json.dumps(metadata)))


@pytest.mark.parametrize("change", [
    {"format": "fr3_droid_h15_rlt_token_v1"}, {"source": {"id": "DROID"}},
    {"steps": 0}, {"sft_frozen": False}, {"rlt_alpha": 1.},
    {"config": {"input_dim": 2048, "embed_dim": 2048, "num_rl_tokens": 2}},
])
def test_wrong_token_family_source_or_readiness_rejected(tmp_path, change):
    source = {"id": "Base-frozen", "config": init_actor.CONFIG_NAME}
    path = tmp_path / "token.npz"
    token(path, source, **change)
    with pytest.raises(ValueError):
        init_actor.token_identity(path, source)


def test_zero_actor_and_learner_are_resumable_and_cannot_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "deployment"
    checkpoint = root / "checkpoints/base40k/39999"
    checkpoint.mkdir(parents=True)
    source = {"id": "Base-frozen", "config": init_actor.CONFIG_NAME}
    monkeypatch.setattr(init_actor, "ROOT", root)
    monkeypatch.setattr(init_actor, "checkpoint_source", lambda path: source)
    path = root / "checkpoints/token/token_best.npz"
    token(path, source)
    output = root / "checkpoints/rlt_actor/base40k_h50_v1"
    report = init_actor.initialize(path, output)
    assert report["learner_updates"] == 0 and report["runtime_device"] == "cpu"
    assert report["zero_residual_exact_baseline"]
    assert not report["token_parameters_loaded"]
    contract = json.loads((output / "contract.json").read_text())
    loaded = ResidualPolicy.load(output / "actor.npz", expected_contract=contract)
    trainer = RLTTrainer(ActorConfig(), contract=contract)
    trainer.restore(output)
    assert loaded.version == trainer.step == 0
    reference = np.tile(np.array([.4, .15, .25, 0, 0, 0, 1, .5], np.float32), (50, 1))
    np.testing.assert_array_equal(loaded.predict(np.ones(2048), np.zeros(30), reference), reference)
    before = (output / "actor.npz").read_bytes()
    with pytest.raises(ValueError, match="never overwrites"):
        init_actor.initialize(path, output)
    assert before == (output / "actor.npz").read_bytes()


def test_actor_initializer_cannot_bind_external_weights_or_token(tmp_path, monkeypatch):
    root = tmp_path / "deployment"
    checkpoint = root / "checkpoints/base40k/39999"
    checkpoint.mkdir(parents=True)
    external = tmp_path / "outside"
    external.mkdir()
    monkeypatch.setattr(init_actor, "ROOT", root)
    with pytest.raises(ValueError, match="deployment-owned"):
        init_actor.initialize(external, root / "out", checkpoint=external)
    path = external / "token.npz"
    token(path, {"id": "Base"})
    with pytest.raises(ValueError, match="belong to this deployment"):
        init_actor.initialize(path, root / "out")


def test_recursive_learner_selects_only_episode_files(tmp_path):
    names = ["run/rollout.jsonl", "run/metrics.jsonl", "run/episodes/episode_001.jsonl",
             "backfill/episode_002.backfilled.jsonl", "run/episodes/unrelated.jsonl"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert [p.relative_to(tmp_path).as_posix() for p in episode_paths(tmp_path)] == [
        "backfill/episode_002.backfilled.jsonl", "run/episodes/episode_001.jsonl"]
    supplied = tmp_path / "custom.jsonl"
    assert episode_paths(supplied) == [supplied]
