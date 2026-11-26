"""Direct chunk RLT using the pinned openpi-RLT actor and critic.

The actor predicts the complete normalized absolute action.  There is no
reference-plus-residual path.  The frozen VLA is an input and a BC prior only.
Upstream network source: Yyshadow/openpi-RLT c1e40ac360185778c98cf20da2820e22d2d415e7.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .upstream_networks import ChunkActor, TwinCritic, apply_reference_dropout

FORMAT = "fr3_base40k_direct_chunk_rlt_v1"
UPSTREAM_COMMIT = "c1e40ac360185778c98cf20da2820e22d2d415e7"


@dataclass(frozen=True)
class ChunkConfig:
    chunk_len: int = 10
    action_dim: int = 8
    z_dim: int = 2048
    proprio_dim: int = 30
    hidden_dim: int = 256
    num_layers: int = 2
    fixed_std: float = .002
    reference_dropout_prob: float = .5
    gamma: float = .99
    tau: float = .005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    actor_update_period: int = 2
    warmup_min_size: int = 600
    warmup_updates: int = 20000
    updates_per_new_chunk: int = 5
    warmup_bc_weight: float = 10.
    warmup_q_weight: float = .1
    online_bc_weight: float = 5.
    online_q_weight: float = .1
    seed: int = 42

    def __post_init__(self):
        if self.chunk_len != 10 or self.action_dim != 8 or self.proprio_dim != 30:
            raise ValueError("This deployment requires C10 / full XYZ-xyzw-gripper / proprio30")
        for key in ["z_dim", "hidden_dim", "num_layers", "actor_update_period", "warmup_min_size",
                    "warmup_updates", "updates_per_new_chunk"]:
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"Positive integer required: {key}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Nonnegative integer seed required")
        values = [self.fixed_std, self.reference_dropout_prob, self.gamma, self.tau,
                  self.actor_lr, self.critic_lr, self.warmup_bc_weight, self.warmup_q_weight,
                  self.online_bc_weight, self.online_q_weight]
        if not np.isfinite(values).all() or self.fixed_std <= 0 or not 0 <= self.reference_dropout_prob <= 1:
            raise ValueError("Invalid stochastic actor settings")
        if not 0 < self.gamma <= 1 or not 0 < self.tau <= 1 or min(values[4:]) < 0 or min(self.actor_lr, self.critic_lr) <= 0:
            raise ValueError("Invalid optimizer or objective weights")


class ActionNormalizer:
    """The model's per-channel quantiles, not scales on a residual action."""
    def __init__(self, q01, q99):
        self.q01, self.q99 = np.asarray(q01, np.float32), np.asarray(q99, np.float32)
        if self.q01.shape != (8,) or self.q99.shape != (8,) or not np.isfinite([self.q01, self.q99]).all():
            raise ValueError("Finite eight-channel quantiles required")
        if np.any(self.q99 < self.q01):
            raise ValueError("Action quantiles are reversed")
        self.width = np.maximum(self.q99-self.q01, 1e-6)

    @classmethod
    def from_file(cls, path):
        stats = json.loads(Path(path).read_text())["norm_stats"]["actions"]
        return cls(stats["q01"], stats["q99"])

    def encode(self, physical):
        value = np.asarray(physical, np.float32)
        if value.shape[-1:] != (8,) or not np.isfinite(value).all():
            raise ValueError("Finite eight-channel physical actions required")
        return (value-self.q01)/self.width*2.-1.

    def decode(self, normalized):
        """Project directly generated quaternion/gripper into the wire contract."""
        value = np.asarray(normalized, np.float32)
        if value.ndim < 2 or value.shape[-1] != 8 or not np.isfinite(value).all():
            raise ValueError("Finite complete normalized action chunks required")
        physical = ((value+1.)*.5*self.width+self.q01).copy()
        norms = np.linalg.norm(physical[..., 3:7], axis=-1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("Direct actor generated a zero quaternion")
        physical[..., 3:7] /= norms
        # Hemisphere continuity is local to this complete generated chunk.
        for index in range(1, physical.shape[-2]):
            same = np.sum(physical[..., index-1, 3:7]*physical[..., index, 3:7], axis=-1)
            physical[..., index, 3:7] *= np.where(same < 0, -1., 1.)[..., None]
        physical[..., 7] = np.clip(physical[..., 7], 0., 1.)
        return physical

    def metadata(self):
        return {"q01": self.q01.tolist(), "q99": self.q99.tolist(), "representation": "absolute_pose8_quantiles"}


def _networks(config):
    common = dict(z_dim=config.z_dim, proprio_dim=config.proprio_dim, chunk_len=config.chunk_len,
                  action_dim=config.action_dim, hidden_dim=config.hidden_dim, num_layers=config.num_layers)
    return ChunkActor(**common, fixed_std=config.fixed_std), TwinCritic(**common)


def masked_td_target(actor, actor_params, critic, critic_params, batch, gamma, rng):
    """Upstream C-step backup, using n observed steps for terminal prefixes.

    Full C10 windows are numerically the upstream target. A labelled stop in
    the middle of a chunk is an FR3 adaptation: padded rows have no reward or
    critic/BC action and terminal prefixes never bootstrap into imagined work.
    """
    following = actor.sample_action(actor_params, rng, batch["next_z_rl"],
        batch["next_proprio"], batch["next_ref_chunk"], deterministic=False)
    q1, q2 = critic.q_values(critic_params, batch["next_z_rl"], batch["next_proprio"], following)
    mask = batch["valid_steps_mask"]
    reward = jnp.sum(batch["rewards"] * mask * gamma**jnp.arange(mask.shape[1]), axis=1)
    return jax.lax.stop_gradient(reward + (1-batch["done"])*gamma**jnp.sum(mask, axis=1)*jnp.minimum(q1, q2))


def _atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="."+path.name+".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def _read_metadata(archive, expected_contract=None):
    meta = json.loads(str(archive["metadata"]))
    if meta.get("format") != FORMAT or meta.get("actor_output") != "direct_absolute_action_chunk":
        raise ValueError("Not a direct chunk RLT checkpoint; old residual snapshots are incompatible")
    if meta.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError("Chunk RLT algorithm provenance mismatch")
    if expected_contract is not None and meta.get("contract") != expected_contract:
        raise ValueError("Chunk RLT frozen VLA/token contract mismatch")
    return meta


class ChunkPolicy:
    def __init__(self, config, normalizer, contract, params=None, *, version=0, ready=False):
        self.config, self.normalizer, self.contract = config, normalizer, dict(contract)
        self.actor, _ = _networks(config)
        self.params = self.actor.init_params(jax.random.key(config.seed)) if params is None else params
        self.version, self.ready = int(version), bool(ready)
        self._mean = jax.jit(self.actor.actor_mean)
        self._sample = jax.jit(lambda params, key, z, p, ref: self.actor.sample_action(params, key, z, p, ref))

    def predict(self, z_rl, proprio, ref_chunk, *, deterministic=True, rng=None):
        if not self.ready:
            raise RuntimeError("Direct Actor is not ready; execute frozen Base during warmup")
        z, p, ref = map(lambda x: np.asarray(x, np.float32), (z_rl, proprio, ref_chunk))
        if z.shape != (self.config.z_dim,) or p.shape != (30,) or ref.shape != (10, 8):
            raise ValueError("Expected z, proprio30 and reference C10x8")
        if not all(np.isfinite(value).all() for value in (z, p, ref)):
            raise ValueError("Actor inputs must be finite")
        args = (z[None], p[None], self.normalizer.encode(ref)[None])
        if deterministic:
            normalized = self._mean(self.params, *args)[0]
        else:
            if rng is None:
                raise ValueError("Stochastic collection requires an explicit numpy Generator")
            normalized = self._sample(self.params, jax.random.key(int(rng.integers(0, 2**31))), *args)[0]
        return self.normalizer.decode(np.asarray(normalized))

    def _metadata(self):
        return dict(format=FORMAT, upstream_commit=UPSTREAM_COMMIT, config=asdict(self.config),
                    normalizer=self.normalizer.metadata(), contract=self.contract, version=self.version,
                    ready=self.ready, actor_output="direct_absolute_action_chunk", vla_frozen=True,
                    token_frozen=True, untrained_random_actor=self.version == 0)

    def save(self, path):
        _atomic_npz(path, metadata=np.asarray(json.dumps(self._metadata())),
                    parameters=np.frombuffer(serialization.to_bytes(self.params), np.uint8))

    @classmethod
    def load(cls, path, *, expected_contract=None):
        with np.load(path, allow_pickle=False) as archive:
            meta = _read_metadata(archive, expected_contract)
            normalizer = ActionNormalizer(meta["normalizer"]["q01"], meta["normalizer"]["q99"])
            result = cls(ChunkConfig(**meta["config"]), normalizer, meta["contract"],
                         version=meta["version"], ready=meta["ready"])
            result.params = serialization.from_bytes(result.params, archive["parameters"].tobytes())
        return result


class ChunkTrainer:
    """Original direct chunk actor/twin-Q objectives with portable progress."""
    def __init__(self, config, normalizer, contract):
        self.config, self.normalizer, self.contract = config, normalizer, dict(contract)
        self.actor, self.critic = _networks(config)
        ak, ck, self.rng = jax.random.split(jax.random.key(config.seed), 3)
        self.actor_params, self.critic_params = self.actor.init_params(ak), self.critic.init_params(ck)
        self.target_actor, self.target_critic = self.actor_params, self.critic_params
        self.actor_tx, self.critic_tx = optax.adam(config.actor_lr), optax.adam(config.critic_lr)
        self.actor_opt, self.critic_opt = self.actor_tx.init(self.actor_params), self.critic_tx.init(self.critic_params)
        self.step, self.actor_version = 0, 0
        self.imported = {}
        self.valid_chunks, self.update_budget, self.warmup_budget_granted = 0, 0, False
        self._critic_update = jax.jit(self._critic_impl)
        self._actor_update = jax.jit(self._actor_impl)

    @property
    def ready(self):
        return self.valid_chunks >= self.config.warmup_min_size and self.step >= self.config.warmup_updates

    def register_replay(self, path, digest, interval_count):
        key = str(Path(path))
        if not isinstance(digest, str) or len(digest) != 64 or type(interval_count) is not int or interval_count < 0:
            raise ValueError("Stable replay digest and nonnegative chunk count required")
        if key in self.imported:
            if self.imported[key]["sha256"] != digest:
                raise ValueError("Finalized replay changed after import")
            return False
        self.imported[key] = dict(sha256=digest, chunks=interval_count)
        self.valid_chunks += interval_count
        self.update_budget += interval_count*self.config.updates_per_new_chunk
        if self.valid_chunks >= self.config.warmup_min_size and not self.warmup_budget_granted:
            self.update_budget = max(self.update_budget, self.config.warmup_updates-self.step)
            self.warmup_budget_granted = True
        return True

    def _critic_impl(self, critic_params, critic_opt, target_actor, target_critic, batch, rng):
        def objective(params):
            target = masked_td_target(self.actor, target_actor, self.critic, target_critic,
                                      batch, self.config.gamma, rng)
            actions = batch["action_chunk"] * batch["valid_steps_mask"][..., None]
            q1, q2 = self.critic.q_values(params, batch["z_rl"], batch["proprio"], actions)
            loss = jnp.mean((q1-target)**2) + jnp.mean((q2-target)**2)
            return loss, dict(critic_loss=loss, q1_mean=jnp.mean(q1), q2_mean=jnp.mean(q2),
                              target_q_mean=jnp.mean(target))
        (_, stats), gradients = jax.value_and_grad(objective, has_aux=True)(critic_params)
        updates, optimizer = self.critic_tx.update(gradients, critic_opt, critic_params)
        return optax.apply_updates(critic_params, updates), optimizer, stats

    def _actor_impl(self, actor_params, actor_opt, critic_params, batch, rng, bc_weight, q_weight):
        def objective(params):
            dropout_key, sample_key = jax.random.split(rng)
            ref = apply_reference_dropout(dropout_key, batch["ref_chunk"], self.config.reference_dropout_prob)
            predicted = self.actor.sample_action(params, sample_key, batch["z_rl"], batch["proprio"], ref)
            mask = batch["valid_steps_mask"]
            q1, _ = self.critic.q_values(critic_params, batch["z_rl"], batch["proprio"], predicted*mask[..., None])
            target = jnp.where(batch["human_mask"][..., None], batch["action_chunk"], batch["ref_chunk"])
            bc = jnp.sum(jnp.mean(jnp.square(predicted-target), axis=-1)*mask)/jnp.maximum(jnp.sum(mask), 1.)
            q = jnp.mean(q1)
            loss = bc_weight*bc-q_weight*q
            return loss, dict(actor_loss=loss, actor_q=q, bc_penalty=bc)
        (_, stats), gradients = jax.value_and_grad(objective, has_aux=True)(actor_params)
        updates, optimizer = self.actor_tx.update(gradients, actor_opt, actor_params)
        return optax.apply_updates(actor_params, updates), optimizer, stats

    def prepare_batch(self, batch):
        result = {name: np.asarray(value, np.float32) for name, value in batch.items()
                  if name in {"z_rl", "proprio", "ref_chunk", "action_chunk", "rewards", "done",
                              "next_z_rl", "next_proprio", "next_ref_chunk"}}
        n = len(result["z_rl"])
        shapes = dict(z_rl=(n, self.config.z_dim), proprio=(n, 30), ref_chunk=(n, 10, 8),
                      action_chunk=(n, 10, 8), rewards=(n, 10), done=(n,),
                      next_z_rl=(n, self.config.z_dim), next_proprio=(n, 30), next_ref_chunk=(n, 10, 8))
        if n == 0 or set(result) != set(shapes):
            raise ValueError("Complete nonempty chunk transition batch required")
        for key, shape in shapes.items():
            if result[key].shape != shape or not np.isfinite(result[key]).all():
                raise ValueError(f"Invalid replay field {key}; expected {shape}")
        if not np.isin(result["done"], [0., 1.]).all() or np.any(result["rewards"] < 0) or np.any(result["rewards"] > 1):
            raise ValueError("Binary done and bounded success reward required")
        mask = np.asarray(batch.get("valid_steps_mask", np.ones((n, 10))), np.float32)
        if mask.shape != (n, 10) or not np.isin(mask, [0., 1.]).all():
            raise ValueError("Valid-step mask must be binary Bx10")
        count = mask.sum(axis=1).astype(np.int32)
        if np.any(count < 1) or not np.array_equal(mask, np.arange(10)[None] < count[:, None]):
            raise ValueError("Valid steps must be a nonempty contiguous executed prefix")
        if np.any((count < 10) & (result["done"] != 1)):
            raise ValueError("Only confirmed terminal chunks may have partial executed prefixes")
        if "valid_steps" in batch and not np.array_equal(np.asarray(batch["valid_steps"]), count):
            raise ValueError("valid_steps does not match its prefix mask")
        if np.any(result["rewards"]*(1-mask)):
            raise ValueError("Unexecuted tail cannot carry reward")
        result["valid_steps_mask"] = mask
        for key in ["ref_chunk", "action_chunk", "next_ref_chunk"]:
            # Replay stores actual canonical executable absolute chunks.
            valid = result[key]
            if not np.allclose(np.linalg.norm(valid[..., 3:7], axis=-1), 1., atol=1e-4, rtol=0):
                raise ValueError(f"Replay {key} has a nonunit quaternion")
            if np.any((valid[..., 7] < 0) | (valid[..., 7] > 1)):
                raise ValueError(f"Replay {key} gripper must be in [0,1]")
            self.normalizer.decode(self.normalizer.encode(result[key]))
            result[key] = self.normalizer.encode(result[key])
        if "source_chunk" in batch:
            sources = np.asarray(batch["source_chunk"])
            if sources.shape != (n, 10): raise ValueError("Per-row source labels required")
            result["human_mask"] = np.isin(sources, [2, 3] if sources.dtype.kind in "iufb" else ["HUMAN", "MIXED"])
        else:
            result["human_mask"] = np.zeros((n, 10), bool)
        return jax.tree.map(jnp.asarray, result)

    def update(self, batch, *, bc_weight=None, q_weight=None, consume_budget=True):
        if consume_budget and self.update_budget <= 0:
            raise RuntimeError("No new replay or persisted warmup update budget")
        if consume_budget and self.valid_chunks < self.config.warmup_min_size:
            raise RuntimeError("Collect Base warmup chunks before learning")
        prepared = self.prepare_batch(batch)
        warmup = self.step < self.config.warmup_updates
        bc = (self.config.warmup_bc_weight if warmup else self.config.online_bc_weight) if bc_weight is None else bc_weight
        qw = (self.config.warmup_q_weight if warmup else self.config.online_q_weight) if q_weight is None else q_weight
        if not np.isfinite([bc, qw]).all() or min(bc, qw) < 0:
            raise ValueError("Nonnegative objective weights required")
        self.rng, ck, ak = jax.random.split(self.rng, 3)
        params, optimizer, stats = self._critic_update(self.critic_params, self.critic_opt,
                                                      self.target_actor, self.target_critic, prepared, ck)
        stats = {key: float(value) for key, value in stats.items()}
        if not np.isfinite(list(stats.values())).all():
            raise FloatingPointError("Nonfinite critic update; model not published")
        self.critic_params, self.critic_opt = params, optimizer
        self.step += 1
        stats["actor_updated"] = False
        if self.step % self.config.actor_update_period == 0:
            params, optimizer, actor_stats = self._actor_update(self.actor_params, self.actor_opt,
                                                               self.critic_params, prepared, ak, bc, qw)
            actor_stats = {key: float(value) for key, value in actor_stats.items()}
            if not np.isfinite(list(actor_stats.values())).all():
                raise FloatingPointError("Nonfinite actor update; model not published")
            self.actor_params, self.actor_opt = params, optimizer
            self.actor_version += 1
            self.target_actor = optax.incremental_update(self.actor_params, self.target_actor, self.config.tau)
            self.target_critic = optax.incremental_update(self.critic_params, self.target_critic, self.config.tau)
            stats.update(actor_stats, actor_updated=True)
        if consume_budget: self.update_budget -= 1
        stats.update(step=self.step, actor_version=self.actor_version, ready=self.ready,
                     valid_chunks=self.valid_chunks, update_budget=self.update_budget,
                     bc_weight=float(bc), q_weight=float(qw))
        return stats

    def policy(self):
        return ChunkPolicy(self.config, self.normalizer, self.contract, self.actor_params,
                           version=self.actor_version, ready=self.ready)

    def _state(self):
        return dict(actor=self.actor_params, critic=self.critic_params,
                    target_actor=self.target_actor, target_critic=self.target_critic,
                    actor_opt=self.actor_opt, critic_opt=self.critic_opt,
                    rng=jax.random.key_data(self.rng))

    def save(self, directory):
        directory = Path(directory)
        meta = self.policy()._metadata()
        meta.update(step=self.step, imported=self.imported, valid_chunks=self.valid_chunks,
                    update_budget=self.update_budget, warmup_budget_granted=self.warmup_budget_granted)
        _atomic_npz(directory/"learner.npz", metadata=np.asarray(json.dumps(meta)),
                    state=np.frombuffer(serialization.to_bytes(self._state()), np.uint8))
        self.policy().save(directory/"actor.npz")

    @classmethod
    def load(cls, directory, *, expected_contract=None):
        with np.load(Path(directory)/"learner.npz", allow_pickle=False) as archive:
            meta = _read_metadata(archive, expected_contract)
            result = cls(ChunkConfig(**meta["config"]),
                         ActionNormalizer(meta["normalizer"]["q01"], meta["normalizer"]["q99"]), meta["contract"])
            state = serialization.from_bytes(result._state(), archive["state"].tobytes())
        result.actor_params, result.critic_params = state["actor"], state["critic"]
        result.target_actor, result.target_critic = state["target_actor"], state["target_critic"]
        result.actor_opt, result.critic_opt = state["actor_opt"], state["critic_opt"]
        result.rng = jax.random.wrap_key_data(state["rng"])
        result.step, result.actor_version = int(meta["step"]), int(meta["version"])
        result.imported, result.valid_chunks = dict(meta["imported"]), int(meta["valid_chunks"])
        result.update_budget, result.warmup_budget_granted = int(meta["update_budget"]), bool(meta["warmup_budget_granted"])
        return result
