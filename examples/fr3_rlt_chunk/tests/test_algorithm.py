"""CPU-only checks of the direct upstream chunk actor/critic adapter."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.fr3_rlt_chunk.algorithm import (
    ActionNormalizer, ChunkConfig, ChunkPolicy, ChunkTrainer, FORMAT, masked_td_target,
)
from examples.fr3_rlt_chunk.upstream_networks import apply_reference_dropout, build_td_target


def normalizer():
    # Nonzero absolute pose makes reference-plus-delta bugs observable.
    return ActionNormalizer([.2, -.3, .1, -.8, -.8, -.8, .5, 0],
                            [.8, .3, .5, .8, .8, .8, 1.5, 1])


def config(**kwargs):
    return ChunkConfig(z_dim=4, hidden_dim=16, num_layers=1,
                       warmup_min_size=2, warmup_updates=4, **kwargs)


def plan():
    return np.tile(np.array([.46, .12, .25, 0, 0, 0, 1, .35], np.float32), (10, 1))


def batch():
    c = plan()
    return dict(z_rl=np.ones((2, 4), np.float32), proprio=np.zeros((2, 30), np.float32),
                ref_chunk=np.stack([c, c]), action_chunk=np.stack([c, c]),
                rewards=np.zeros((2, 10), np.float32), done=np.array([True, False]),
                next_z_rl=np.ones((2, 4), np.float32)*2,
                next_proprio=np.zeros((2, 30), np.float32), next_ref_chunk=np.stack([c, c]))


def test_network_is_pinned_upstream_verbatim():
    local = Path(__file__).resolve().parents[1]/"upstream_networks.py"
    assert hashlib.sha256(local.read_bytes()).hexdigest() == "a9c407e36d0c2c42f96257e051417d2092364a94b1dd210a914436b60d11dfc3"


def test_direct_output_is_not_reference_plus_residual_and_controls_all_eight_channels():
    policy = ChunkPolicy(config(), normalizer(), {"source": "test"}, ready=True)
    generated = np.tile(np.array([.51, -.03, .31, .1, -.1, .2, .95, .8], np.float32), (10, 1))
    direct = normalizer().encode(generated)
    params = jax.tree.map(jnp.zeros_like, policy.params)
    # Set a full action output bias, independent of every reference input.
    layers = list(params["trunk"]["layers"])
    layers[-1] = dict(layers[-1], b=jnp.asarray(direct.reshape(-1)))
    params["trunk"]["layers"] = tuple(layers)
    policy.params = params
    actual = policy.predict(np.ones(4), np.zeros(30), plan())
    expected = normalizer().decode(direct)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    altered = plan(); altered[:, :3] += .03; altered[:, 7] = .1
    np.testing.assert_allclose(policy.predict(np.ones(4), np.zeros(30), altered), expected, atol=1e-6)
    assert abs(float(actual[0, 0]-plan()[0, 0])) > .003
    assert abs(float(actual[0, 7]-plan()[0, 7])) > .4
    assert abs(float(actual[0, 3])) > .05


def test_random_actor_is_blocked_until_warmup_and_old_residual_checkpoint_rejected(tmp_path):
    policy = ChunkPolicy(config(), normalizer(), {})
    with pytest.raises(RuntimeError, match="not ready"):
        policy.predict(np.ones(4), np.zeros(30), plan())
    old = tmp_path/"old.npz"
    np.savez(old, metadata=np.asarray(json.dumps({"format": "fr3_base40k_h50_xyz_rlt_v1"})))
    with pytest.raises(ValueError, match="old residual"):
        ChunkPolicy.load(old)


def test_quantile_roundtrip_quaternion_sign_projection_and_invalid_pose():
    stats = normalizer()
    a = plan(); a[1, 3:7] *= -1
    decoded = stats.decode(stats.encode(a))
    np.testing.assert_allclose(decoded[:, :3], a[:, :3], atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(decoded[:, 3:7], axis=1), 1., atol=1e-6)
    assert np.all(np.sum(decoded[1:, 3:7]*decoded[:-1, 3:7], axis=1) > 0)
    zero = plan(); zero[:, 3:7] = 0
    with pytest.raises(ValueError, match="zero quaternion"):
        stats.decode(stats.encode(zero))
    bad = plan(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="Finite"):
        stats.encode(bad)


def test_reference_dropout_is_whole_chunk_per_sample():
    ref = jnp.ones((128, 10, 8))
    dropped = np.asarray(apply_reference_dropout(jax.random.key(3), ref, .5))
    assert 0 < np.count_nonzero(dropped[:, 0, 0]) < 128
    assert all(np.all(value == value[0, 0]) for value in dropped)
    np.testing.assert_array_equal(apply_reference_dropout(jax.random.key(3), ref, 0), ref)


def test_chunk_terminal_target_has_discounted_success_and_no_bootstrap():
    class Actor:
        def sample_action(self, params, key, z, p, ref, **kwargs): return ref
    class Critic:
        def q_values(self, params, z, p, action):
            return jnp.full(z.shape[0], 99.), jnp.full(z.shape[0], 33.)
    rewards = jnp.zeros((2, 10)).at[:, 9].set(1.)
    value = build_td_target(Actor(), None, Critic(), None, jnp.zeros((2, 4)),
                           jnp.zeros((2, 30)), jnp.zeros((2, 10, 8)), rewards,
                           jnp.array([True, False]), .99, jax.random.key(0))
    np.testing.assert_allclose(value[0], .99**9, rtol=1e-6)
    np.testing.assert_allclose(value[1], .99**9+.99**10*33, rtol=1e-6)


def test_bc_learns_full_reference_not_zero_and_critic_receives_whole_chunk():
    trainer = ChunkTrainer(config(reference_dropout_prob=0.), normalizer(), {"source": "test"})
    b = batch()
    encoded = trainer.prepare_batch(b)
    assert np.max(np.abs(np.asarray(encoded["ref_chunk"]))) > .1
    assert encoded["action_chunk"].shape == (2, 10, 8)
    losses = []
    for _ in range(50):
        stats = trainer.update(b, bc_weight=10., q_weight=0., consume_budget=False)
        if stats["actor_updated"]: losses.append(stats["bc_penalty"])
    assert np.mean(losses[-5:]) < np.mean(losses[:5])*.6


def test_checkpoint_restores_optimizer_rng_budget_and_replay_dedup(tmp_path):
    trainer = ChunkTrainer(config(), normalizer(), {"source": "test"})
    assert trainer.register_replay("episode_a.jsonl", "a"*64, 2)
    assert not trainer.ready
    assert not trainer.register_replay("episode_a.jsonl", "a"*64, 2)
    with pytest.raises(ValueError, match="changed"):
        trainer.register_replay("episode_a.jsonl", "b"*64, 2)
    for _ in range(4): trainer.update(batch())
    assert trainer.ready
    trainer.save(tmp_path)
    policy = ChunkPolicy.load(tmp_path/"actor.npz", expected_contract={"source": "test"})
    assert policy.ready and policy.version == 2
    restored = ChunkTrainer.load(tmp_path, expected_contract={"source": "test"})
    assert restored.step == trainer.step and restored.actor_version == trainer.actor_version
    assert restored.imported == trainer.imported and restored.update_budget == trainer.update_budget
    assert not restored.register_replay("episode_a.jsonl", "a"*64, 2)
    old_budget = restored.update_budget
    first, second = trainer.update(batch()), restored.update(batch())
    assert first == second
    for x, y in zip(jax.tree.leaves(trainer._state()), jax.tree.leaves(restored._state()), strict=True):
        np.testing.assert_array_equal(x, y)
    assert restored.update_budget == old_budget-1
    with pytest.raises(ValueError, match="contract"):
        ChunkPolicy.load(tmp_path/"actor.npz", expected_contract={"source": "other"})


def test_warmup_data_budget_is_enforced():
    trainer = ChunkTrainer(config(), normalizer(), {})
    trainer.register_replay("too_small", "a"*64, 1)
    with pytest.raises(RuntimeError, match="warmup"):
        trainer.update(batch())
    trainer.register_replay("enough", "b"*64, 1)
    assert trainer.update_budget >= trainer.config.warmup_updates


def test_masked_target_is_upstream_for_full_chunks_and_terminal_prefix_has_no_fake_tail():
    class Actor:
        def sample_action(self, params, key, z, p, ref, **kwargs): return ref
    class Critic:
        def q_values(self, params, z, p, action):
            return jnp.full(z.shape[0], 99.), jnp.full(z.shape[0], 33.)
    trainer = ChunkTrainer(config(), normalizer(), {})
    value = batch(); value["rewards"][:, 9] = 1
    prepared = trainer.prepare_batch(value)
    key = jax.random.key(0)
    expected = build_td_target(Actor(), None, Critic(), None,
        prepared["next_z_rl"], prepared["next_proprio"], prepared["next_ref_chunk"],
        prepared["rewards"], prepared["done"], .99, key)
    actual = masked_td_target(Actor(), None, Critic(), None, prepared, .99, key)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    value["valid_steps_mask"] = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1]*10])
    value["valid_steps"] = np.array([3, 10])
    value["rewards"][0] = 0; value["rewards"][0, 2] = 1
    actual = masked_td_target(Actor(), None, Critic(), None,
                             trainer.prepare_batch(value), .99, key)
    np.testing.assert_allclose(actual[0], .99**2, rtol=1e-6)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6)


def test_terminal_prefix_masks_bc_and_critic_actions_in_normalized_space():
    first = ChunkTrainer(config(reference_dropout_prob=0), normalizer(), {})
    second = ChunkTrainer(config(reference_dropout_prob=0), normalizer(), {})
    a = batch(); a["done"][:] = True
    a["valid_steps_mask"] = np.array([[1]*3+[0]*7, [1]*4+[0]*6])
    a["valid_steps"] = np.array([3, 4])
    a["source_chunk"] = np.full((2, 10), 2)
    b = {key: value.copy() for key, value in a.items()}
    # These valid but unexecuted physical targets cannot train Q or BC.
    b["action_chunk"][0, 3:, :3] += 20.
    b["action_chunk"][1, 4:, :3] -= 20.
    for _ in range(2):
        metrics1 = first.update(a, consume_budget=False)
        metrics2 = second.update(b, consume_budget=False)
        assert metrics1 == metrics2
    for left, right in zip(jax.tree.leaves(first._state()), jax.tree.leaves(second._state()), strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("mode", ["gap", "nonterminal", "count", "reward"])
def test_invalid_partial_execution_masks_are_rejected(mode):
    trainer = ChunkTrainer(config(), normalizer(), {})
    value = batch(); value["done"][:] = True
    value["valid_steps_mask"] = np.array([[1]*3+[0]*7, [1]*10])
    if mode == "gap": value["valid_steps_mask"][0, 1:3] = [0, 1]
    elif mode == "nonterminal": value["done"][0] = False
    elif mode == "count": value["valid_steps"] = [4, 10]
    elif mode == "reward": value["rewards"][0, 9] = 1.
    with pytest.raises(ValueError): trainer.prepare_batch(value)


def _owned_fixture(root):
    from examples.fr3_rlt_chunk import learn
    checkpoint = root/"checkpoints/base40k/39999"
    files = {"params/manifest.ocdbt": b"fixture-manifest",
        "assets/conversion_policy_metadata.json": json.dumps(dict(
            initialization_model="pi05_base", action_horizon=50, action_dim=8,
            action_space="absolute_cartesian_pose", orientation="quaternion_xyzw",
            gripper_convention="closed_fraction", policy_dt=1/15, action_dt=1/15,
            training_recipe="cartesian_flange_vision_full_action_full_language_lora_40k",
            optimizer_updates=40000)).encode(),
        f"assets/{learn.DATASET}/norm_stats.json": json.dumps(dict(norm_stats=dict(
            actions=dict(q01=normalizer().q01.tolist(), q99=normalizer().q99.tolist())))).encode()}
    for name, value in files.items():
        path = checkpoint/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(value)
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
    source = dict(config=learn.CONFIG, files_sha256=hashes,
                  id=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())
    token = root/learn.DEFAULT_TOKEN; token.parent.mkdir(parents=True, exist_ok=True)
    np.savez(token, __metadata__=np.asarray(json.dumps(dict(format="fr3_base40k_h50_rlt_token_v1",
        source=source, sft_frozen=True, rlt_alpha=0., steps=5000,
        feature_kind="post_transformer_image_prefix", image_only=True,
        config=dict(input_dim=2048, embed_dim=2048, num_rl_tokens=1)))))
    return learn


def test_owned_initialization_status_resume_and_old_replay_rejection(tmp_path):
    learn = _owned_fixture(tmp_path)
    initial = learn.initialize(tmp_path, config=config())
    assert initial["ready"] is False and initial["step"] == 0 and initial["valid_chunks"] == 0
    assert initial["execution_policy"] == "frozen Base only"
    with pytest.raises(ValueError, match="overwrite"):
        learn.initialize(tmp_path, config=config())
    trainer, directory = learn.load_owned(tmp_path)
    assert trainer.config == config()
    episodes = tmp_path/learn.DEFAULT_EPISODES; episodes.mkdir(parents=True)
    # A residual episode can never be silently counted as C10 replay.
    (episodes/"episode_old.jsonl").write_text(json.dumps(dict(event="episode_start",
        format="fr3_base40k_h50_xyz_rlt_episode_v1"))+"\n")
    with pytest.raises(ValueError, match="Old residual"):
        learn.import_replays(trainer, episodes, tmp_path)
    (episodes/"episode_old.jsonl").unlink()
    current = learn.watch(tmp_path, learn.DEFAULT_OUTPUT, episodes, learn.DEFAULT_TOKEN,
                          resume=True, once=True, updates=1, batch_size=1)
    assert current["step"] == 0 and current["ready"] is False
    with pytest.raises(ValueError, match="--resume"):
        learn.watch(tmp_path, learn.DEFAULT_OUTPUT, episodes, learn.DEFAULT_TOKEN, once=True)


def test_owned_assets_reject_symlink_escape_and_changed_source_or_quantiles(tmp_path):
    learn = _owned_fixture(tmp_path)
    outside = tmp_path.parent/(tmp_path.name+"_outside")
    outside.mkdir(exist_ok=True)
    (tmp_path/"escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="deployment root"):
        learn.owned("escape/new.npz", tmp_path)
    learn.initialize(tmp_path, config=config())
    checkpoint = tmp_path/"checkpoints/base40k/39999"
    (checkpoint/"params/manifest.ocdbt").write_text("changed-manifest")
    with pytest.raises(ValueError, match="bound"):
        learn.load_owned(tmp_path)


def test_cpu_cli_status_uses_own_runtime_and_writer_lock(tmp_path, monkeypatch):
    learn = _owned_fixture(tmp_path)
    learn.initialize(tmp_path, config=config())
    runtime = tmp_path/"runtime/bin/python"; runtime.parent.mkdir(parents=True); runtime.touch()
    monkeypatch.setattr(learn.sys, "executable", str(runtime))
    result = learn.main(["--root", str(tmp_path), "--check-status"])
    assert not result["ready"] and result["runtime_device"] == "cpu"
    directory = tmp_path/learn.DEFAULT_OUTPUT
    with learn.learner_lock(directory):
        with pytest.raises(RuntimeError, match="Another learner"):
            with learn.learner_lock(directory): pass
    monkeypatch.setattr(learn.sys, "executable", "/usr/bin/python")
    with pytest.raises(ValueError, match="runtime/bin/python"):
        learn.main(["--root", str(tmp_path), "--check-status"])
