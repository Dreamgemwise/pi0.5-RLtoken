"""FR3-specific bounded XYZ residual policy; the frozen VLA is never updated.

Inspired by openpi-RLT's feature-conditioned actor/critic separation. This
residual head and tick-level critic are FR3 adaptations, not its stock actor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from flax import linen as nn, serialization
import jax
import jax.numpy as jnp
import numpy as np

FORMAT = "fr3_base40k_h50_xyz_rlt_v1"
PROPRIO_DIM = 30
PROPRIO_LAYOUT = "model_joints7_gripper1_reference_EE_xyz_xyzw7_chart_v6_chart_a6_phase_age_braking3"


@dataclass(frozen=True)
class ActorConfig:
    z_dim: int = 2048
    proprio_dim: int = PROPRIO_DIM
    horizon: int = 50
    max_residual_m: float = .003
    hidden_dim: int = 128
    seed: int = 42

    def __post_init__(self):
        if type(self.horizon) is not int or self.horizon != 50 or self.proprio_dim != PROPRIO_DIM:
            raise ValueError("FR3 RLT requires H50 and the versioned 30-value proprio layout")
        if (type(self.z_dim) is not int or self.z_dim <= 0
                or type(self.hidden_dim) is not int or self.hidden_dim < 8
                or type(self.seed) is not int or self.seed < 0
                or not np.isfinite(self.max_residual_m) or not 0 < self.max_residual_m <= .01):
            raise ValueError("Invalid actor dimensions or residual bound (maximum 0.01m per axis)")


def build_proprio(raw8, reference_pose7, chart_velocity6, chart_acceleration6,
                  phase: float, adoption_age: float, braking: bool) -> np.ndarray:
    """Pack and normalize currently observable values, never future durations.

    raw8 is the already convention-corrected *physical* model joint/gripper
    input, not SFT norm_stats output. reference_pose7 is base->EE XYZ+xyzw.
    v/a are in the server's fixed initial SO(3) chart. Scales are fixed and
    versioned so collection, replay and serving use the same representation.
    """
    groups = [np.asarray(raw8, dtype=np.float32), np.asarray(reference_pose7, dtype=np.float32),
              np.asarray(chart_velocity6, dtype=np.float32), np.asarray(chart_acceleration6, dtype=np.float32)]
    if [x.shape for x in groups] != [(8,), (7,), (6,), (6,)]:
        raise ValueError("proprio needs physical raw8, reference EE pose7, chart velocity6/acceleration6")
    if type(braking) is not bool:
        raise ValueError("braking must be bool")
    value = np.concatenate([*groups, np.array([phase, adoption_age, float(braking)], np.float32)])
    if not np.isfinite(value).all() or not 0 <= groups[0][7] <= 1:
        raise ValueError("Nonfinite proprio or invalid measured closed fraction")
    if abs(np.linalg.norm(groups[1][3:7])-1) > 1e-4:
        raise ValueError("Reference EE quaternion must be normalized xyzw")
    scale = np.array([np.pi]*7+[1]+[1]*7+[.05]*3+[.3]*3+[.15]*3+[.8]*3+[1, 1, 1], np.float32)
    return value/scale


def _z_features(z):
    return jnp.clip(z/jnp.maximum(jnp.sqrt(jnp.mean(z*z, axis=-1, keepdims=True)), 1e-6), -10, 10)


def _plan_features(reference):
    # Explicit metre scaling; no quaternion deltas or second SFT normalization.
    xyz_relative = (reference[..., :3]-reference[..., :1, :3])/.05
    return jnp.concatenate([xyz_relative, reference[..., 3:]], axis=-1).reshape((*reference.shape[:-2], -1))


class XYZResidualActor(nn.Module):
    config: ActorConfig

    @nn.compact
    def __call__(self, z, decision_proprio, reference):
        z = nn.tanh(nn.Dense(128, name="z_projection")(_z_features(z)))
        x = jnp.concatenate([z, jnp.clip(decision_proprio, -20, 20), _plan_features(reference)], axis=-1)
        for i in range(2):
            x = nn.tanh(nn.Dense(self.config.hidden_dim, name=f"hidden_{i}")(x))
        x = nn.Dense(self.config.horizon*3, kernel_init=nn.initializers.zeros_init(),
                     bias_init=nn.initializers.zeros_init(), name="residual")(x)
        return self.config.max_residual_m*jnp.tanh(x.reshape((*x.shape[:-1], self.config.horizon, 3)))


class _Critic(nn.Module):
    config: ActorConfig

    @nn.compact
    def __call__(self, z, current_proprio, reference_row, residual_xyz):
        z = nn.tanh(nn.Dense(64)(_z_features(z)))
        row = jnp.concatenate([reference_row[..., :3]/.5, reference_row[..., 3:]], axis=-1)
        x = jnp.concatenate([z, jnp.clip(current_proprio, -20, 20), row,
                             residual_xyz/self.config.max_residual_m], axis=-1)
        for _ in range(2):
            x = nn.tanh(nn.Dense(self.config.hidden_dim)(x))
        return nn.Dense(1)(x)[..., 0]


class TwinCritic(nn.Module):
    """Q over a real adopted control interval, not an unexecuted H50 suffix."""
    config: ActorConfig

    @nn.compact
    def __call__(self, z, current_proprio, reference_row, residual_xyz):
        return tuple(_Critic(self.config, name=f"q{i}")(z, current_proprio, reference_row, residual_xyz)
                     for i in range(2))


def phase_coordinates(capture_ts: float, timestamp: float, *, horizon: int = 50) -> tuple[int, int, float]:
    """Linear action interpolation: row i is due at capture+(i+1)/15.

    Before the first target and after the last, clamp to that endpoint.
    Teleop/reference rebuilding can choose a new decision anchor explicitly.
    """
    if not np.isfinite([capture_ts, timestamp]).all() or capture_ts <= 0 or timestamp < capture_ts:
        raise ValueError("Invalid decision/execution timestamps")
    coordinate = float(np.clip((timestamp-capture_ts)*15-1, 0, horizon-1))
    low = int(np.floor(coordinate))
    return low, min(low+1, horizon-1), coordinate-low


def sample_rows(plan, low, high, weight):
    """JAX batched linear XYZ sampling; indices are known at this tick."""
    n = jnp.arange(plan.shape[0])
    return plan[n, low]*(1-weight[..., None])+plan[n, high]*weight[..., None]


def _validate_inputs(config, z, proprio, reference):
    z, proprio, reference = (np.asarray(x, dtype=np.float32) for x in (z, proprio, reference))
    if z.shape != (config.z_dim,) or proprio.shape != (config.proprio_dim,) or reference.shape != (50, 8):
        raise ValueError("Actor feature/proprio/H50x8 shape mismatch")
    if not all(np.isfinite(x).all() for x in (z, proprio, reference)):
        raise ValueError("Nonfinite actor input")
    if not np.allclose(np.linalg.norm(reference[:, 3:7], axis=-1), 1, atol=1e-4, rtol=0):
        raise ValueError("Reference quaternion must be unit xyzw")
    if np.any(reference[:, 7] < 0) or np.any(reference[:, 7] > 1):
        raise ValueError("Reference gripper must be closed fraction")
    return z, proprio, reference


class ResidualPolicy:
    def __init__(self, config: ActorConfig = ActorConfig(), params=None, *, version: int = 0,
                 contract: dict | None = None):
        if type(version) is not int or version < 0:
            raise ValueError("Actor snapshot version must be a nonnegative integer")
        self.config, self.version = config, version
        self.contract = dict(contract or {})
        self.module = XYZResidualActor(config)
        if params is None:
            params = self.module.init(jax.random.key(config.seed), jnp.zeros((1, config.z_dim)),
                                      jnp.zeros((1, config.proprio_dim)), jnp.zeros((1, 50, 8)))['params']
        self.params = params
        self._apply = jax.jit(self.module.apply)

    def predict(self, z_rl, proprio, ref_chunk, *, noise_std_m: float = 0., rng=None) -> np.ndarray:
        z, state, reference = _validate_inputs(self.config, z_rl, proprio, ref_chunk)
        if not np.isfinite(noise_std_m) or not 0 <= noise_std_m <= self.config.max_residual_m:
            raise ValueError("Exploration noise must be finite and bounded by the residual limit")
        residual = np.asarray(self._apply({'params': self.params}, z[None], state[None], reference[None])[0])
        if noise_std_m:
            if rng is None:
                raise ValueError("Exploration requires an explicit numpy Generator")
            residual = residual+rng.normal(0, noise_std_m, residual.shape)
        residual = np.clip(residual, -self.config.max_residual_m, self.config.max_residual_m)
        result = reference.copy()
        result[:, :3] += residual
        if not np.isfinite(result).all():
            raise ValueError("Actor generated nonfinite output")
        return result

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {'format': FORMAT, 'config': asdict(self.config), 'version': self.version,
                    'contract': self.contract, 'proprio_layout': PROPRIO_LAYOUT,
                    'parameter_format': 'flax-msgpack', 'untrained_zero_policy': self.version == 0}
        # Write a complete snapshot before replacement; serving never reads half a file.
        temporary = path.with_name(path.name+'.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f, metadata=np.array(json.dumps(metadata)),
                                parameters=np.frombuffer(serialization.to_bytes(self.params), dtype=np.uint8))
        temporary.replace(path)

    @classmethod
    def load(cls, path, *, expected_contract: dict | None = None):
        with np.load(path, allow_pickle=False) as f:
            metadata = json.loads(str(f['metadata']))
            if metadata.get('format') != FORMAT or metadata.get('proprio_layout') != PROPRIO_LAYOUT:
                raise ValueError("Incompatible residual actor checkpoint")
            if expected_contract is not None and metadata.get('contract') != expected_contract:
                raise ValueError("Actor VLA/token contract mismatch")
            policy = cls(ActorConfig(**metadata['config']), version=metadata['version'], contract=metadata['contract'])
            policy.params = serialization.from_bytes(policy.params, f['parameters'].tobytes())
        return policy
