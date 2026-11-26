"""Isolated FR3 residual BC / tick-aligned twin-Q learner.

No robot, camera or gamepad imports. A watch process reads finalized episode
files and publishes atomic snapshots; rollout pins a snapshot per episode.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from examples.fr3_rlt_base40k.actor import ActorConfig, FORMAT, ResidualPolicy, TwinCritic, XYZResidualActor, sample_rows
from examples.fr3_rlt_base40k.replay import build_transitions, read_episode, stack_batch
from examples.fr3_rlt_base40k.contract import ROOT, owned_path, finalized_episode_paths, source_fingerprint


class RLTTrainer:
    def __init__(self, config=ActorConfig(), *, learning_rate=3e-4, gamma=.99, tau=.005,
                 contract=None, policy=None):
        if not 0 < gamma <= 1 or not 0 < tau <= 1 or learning_rate <= 0:
            raise ValueError("Invalid optimizer/TD settings")
        self.config, self.gamma, self.tau = config, gamma, tau
        self.learning_rate = learning_rate
        self.policy = policy or ResidualPolicy(config, contract=contract)
        if self.policy.config != config:
            raise ValueError("Trainer/policy configuration mismatch")
        self.actor, self.critic = XYZResidualActor(config), TwinCritic(config)
        self.actor_params = self.policy.params
        dummy = (jnp.zeros((1, config.z_dim)), jnp.zeros((1, config.proprio_dim)),
                 jnp.zeros((1, 8)), jnp.zeros((1, 3)))
        self.critic_params = self.critic.init(jax.random.key(config.seed+1), *dummy)['params']
        self.target_actor, self.target_critic = self.actor_params, self.critic_params
        self.actor_tx = optax.chain(optax.clip_by_global_norm(1.), optax.adam(learning_rate))
        self.critic_tx = optax.chain(optax.clip_by_global_norm(1.), optax.adam(learning_rate))
        self.actor_opt = self.actor_tx.init(self.actor_params)
        self.critic_opt = self.critic_tx.init(self.critic_params)
        self.step = 0
        self._update = jax.jit(self._update_impl)

    def _update_impl(self, actor_params, critic_params, target_actor, target_critic,
                     actor_opt, critic_opt, batch, rng, bc_weight, q_weight, smooth_weight):
        config = self.config
        # Actor decisions use their original decision-time state. Current tick
        # proprio is used only by Q; it must not regenerate the actor plan.
        next_plan = self.actor.apply({'params': target_actor}, batch['next_z_rl'],
                                     batch['next_decision_proprio'], batch['next_ref_chunk'])
        next_residual = sample_rows(next_plan, batch['next_low'], batch['next_high'], batch['next_weight'])
        noise = jnp.clip(jax.random.normal(rng, next_residual.shape)*.0001, -.0002, .0002)
        next_residual = jnp.clip(next_residual+noise, -config.max_residual_m, config.max_residual_m)
        next_q = self.critic.apply({'params': target_critic}, batch['next_z_rl'],
                                   batch['next_current_proprio'], batch['next_ref_row'], next_residual)
        discount = self.gamma**(15*batch['duration_sec'])
        target = jax.lax.stop_gradient(batch['reward']+(1-batch['done'])*discount*jnp.minimum(*next_q))

        def critic_loss_fn(params):
            q1, q2 = self.critic.apply({'params': params}, batch['z_rl'], batch['current_proprio'],
                                      batch['ref_row'], batch['residual_xyz'])
            loss = jnp.mean((q1-target)**2+(q2-target)**2)
            return loss, (jnp.mean(q1), jnp.mean(target))

        (critic_loss, (q_mean, target_mean)), cg = jax.value_and_grad(critic_loss_fn, has_aux=True)(critic_params)
        cu, critic_opt = self.critic_tx.update(cg, critic_opt, critic_params)
        critic_params = optax.apply_updates(critic_params, cu)

        def actor_loss_fn(params):
            plan = self.actor.apply({'params': params}, batch['z_rl'],
                                    batch['decision_proprio'], batch['ref_chunk'])
            selected = sample_rows(plan, batch['low'], batch['high'], batch['weight'])
            normalized_error = (selected-batch['bc_target_xyz'])/config.max_residual_m
            bc = jnp.sum(jnp.mean(normalized_error**2, axis=-1)*batch['bc_weight'])/jnp.maximum(jnp.sum(batch['bc_weight']), 1)
            q1, q2 = self.critic.apply({'params': critic_params}, batch['z_rl'],
                                      batch['current_proprio'], batch['ref_row'], selected)
            q = jnp.mean(jnp.minimum(q1, q2))
            # Only the sampled, adopted phase is penalized. Unexecuted H50 rows
            # receive no fabricated BC target or explicit trajectory penalty.
            row_delta = (plan[jnp.arange(plan.shape[0]), batch['high']]
                         -plan[jnp.arange(plan.shape[0]), batch['low']])/config.max_residual_m
            smooth = jnp.mean(row_delta**2)
            loss = bc_weight*bc-q_weight*q+smooth_weight*smooth
            return loss, (bc, q, smooth, jnp.max(jnp.abs(selected)))

        (actor_loss, (bc, actor_q, smooth, max_residual)), ag = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_params)
        au, actor_opt = self.actor_tx.update(ag, actor_opt, actor_params)
        actor_params = optax.apply_updates(actor_params, au)
        target_actor = optax.incremental_update(actor_params, target_actor, self.tau)
        target_critic = optax.incremental_update(critic_params, target_critic, self.tau)
        stats = dict(actor_loss=actor_loss, critic_loss=critic_loss, bc_loss=bc, actor_q=actor_q,
                     smooth_loss=smooth, q_mean=q_mean, target_mean=target_mean,
                     actor_grad_norm=optax.global_norm(ag), critic_grad_norm=optax.global_norm(cg),
                     max_residual_m=max_residual, mean_discount=jnp.mean(discount))
        return actor_params, critic_params, target_actor, target_critic, actor_opt, critic_opt, stats

    def update(self, batch, *, bc_weight=1., q_weight=0., smooth_weight=.01):
        if min(bc_weight, q_weight, smooth_weight) < 0 or not np.isfinite([bc_weight, q_weight, smooth_weight]).all():
            raise ValueError("Nonnegative finite loss weights required")
        if np.any(np.asarray(batch['duration_sec']) <= 0):
            raise ValueError("Positive real execution durations required")
        result = self._update(self.actor_params, self.critic_params, self.target_actor, self.target_critic,
                              self.actor_opt, self.critic_opt, jax.tree.map(jnp.asarray, batch),
                              jax.random.key(self.config.seed+self.step+2), bc_weight, q_weight, smooth_weight)
        stats = {k: float(v) for k, v in result[-1].items()}
        if not np.isfinite(list(stats.values())).all():
            raise FloatingPointError("Nonfinite learner update; snapshot unchanged")
        (self.actor_params, self.critic_params, self.target_actor, self.target_critic,
         self.actor_opt, self.critic_opt) = result[:-1]
        self.step += 1
        self.policy.params, self.policy.version = self.actor_params, self.step
        return stats

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = dict(actor=self.actor_params, critic=self.critic_params, target_actor=self.target_actor,
                     target_critic=self.target_critic, actor_opt=self.actor_opt, critic_opt=self.critic_opt)
        metadata = dict(format=FORMAT, config=asdict(self.config), step=self.step, gamma=self.gamma,
                        tau=self.tau, learning_rate=self.learning_rate, contract=self.policy.contract)
        temporary = directory/'learner.npz.tmp'
        with temporary.open('wb') as f:
            np.savez_compressed(f, metadata=np.array(json.dumps(metadata)),
                                state=np.frombuffer(serialization.to_bytes(state), dtype=np.uint8))
        temporary.replace(directory/'learner.npz')
        self.policy.save(directory/'actor.npz')

    def restore(self, directory):
        with np.load(Path(directory)/'learner.npz', allow_pickle=False) as f:
            metadata = json.loads(str(f['metadata']))
            if (metadata.get('format') != FORMAT or metadata['config'] != asdict(self.config)
                    or metadata['contract'] != self.policy.contract
                    or metadata['gamma'] != self.gamma or metadata['tau'] != self.tau
                    or metadata['learning_rate'] != self.learning_rate):
                raise ValueError("Learner configuration/contract mismatch")
            template = dict(actor=self.actor_params, critic=self.critic_params, target_actor=self.target_actor,
                            target_critic=self.target_critic, actor_opt=self.actor_opt, critic_opt=self.critic_opt)
            state = serialization.from_bytes(template, f['state'].tobytes())
        self.actor_params, self.critic_params = state['actor'], state['critic']
        self.target_actor, self.target_critic = state['target_actor'], state['target_critic']
        self.actor_opt, self.critic_opt = state['actor_opt'], state['critic_opt']
        self.step = int(metadata['step'])
        self.policy.params, self.policy.version = self.actor_params, self.step


def episode_paths(path):
    """Select finalized per-episode journals, excluding master/metrics logs."""
    return finalized_episode_paths(path)


def learning_contract(path, token_checkpoint=None):
    from examples.fr3_rlt_base40k.init_actor import token_identity
    path = owned_path(path, root=ROOT, must_exist=True)
    token_checkpoint = owned_path(token_checkpoint or ROOT /
        "checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz",
        root=ROOT, must_exist=True)
    contract = json.loads(path.read_text())
    source = source_fingerprint(ROOT / "checkpoints/base40k/39999")
    if contract != token_identity(token_checkpoint, source):
        raise ValueError("Learner contract must match this deployment's Base40k source and trained token")
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--episodes', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--contract', required=True, type=Path, help='JSON checkpoint/token identity binding')
    parser.add_argument('--token-checkpoint', type=Path, help='Owned trained token; default is this deployment Base40k token')
    parser.add_argument('--z-dim', type=int, default=2048)
    parser.add_argument('--max-residual-m', type=float, default=.003)
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--q-weight', type=float, default=0., help='0=BC first; online RL must be explicit')
    parser.add_argument('--bc-weight', type=float, default=1.)
    parser.add_argument('--human-sample-weight', type=float, default=4.)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--updates-per-new-interval', type=float, default=1.)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if (args.updates <= 0 or args.batch_size <= 0 or args.human_sample_weight < 1
            or args.updates_per_new_interval <= 0):
        parser.error('Positive updates/batch/update budget and human weight >=1 required')
    args.episodes = owned_path(args.episodes, root=ROOT, must_exist=True)
    args.output = owned_path(args.output, root=ROOT)
    contract = learning_contract(args.contract, args.token_checkpoint)
    config = ActorConfig(z_dim=args.z_dim, max_residual_m=args.max_residual_m, seed=args.seed)
    trainer = RLTTrainer(config, contract=contract, learning_rate=args.learning_rate)
    if args.resume:
        trainer.restore(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    rng, transitions, seen = np.random.default_rng(args.seed), [], set()
    budget = 0
    last_wait_report = float('-inf')
    with (args.output/'metrics.jsonl').open('a') as metrics:
        while True:
            new_count = 0
            paths = episode_paths(args.episodes)
            for path in paths:
                path = owned_path(path, root=ROOT, must_exist=True)
                if path in seen:
                    continue
                events = read_episode(path)
                if not any(e.get('event', e.get('type')) == 'episode_end' for e in events):
                    continue  # Never train a partially written episode.
                starts = [e for e in events if e.get('event', e.get('type')) == 'episode_start']
                if len(starts) != 1 or starts[0].get('contract') != contract:
                    raise ValueError(f'{path}: replay VLA/token contract mismatch or missing episode identity')
                new, report = build_transitions(events, max_residual_m=config.max_residual_m)
                for entry in new:
                    if entry['z_rl'].shape != (config.z_dim,):
                        raise ValueError(f'{path}: incompatible feature dimension')
                transitions.extend(new)
                new_count += len(new)
                seen.add(path)
                metrics.write(json.dumps(dict(event='replay_import', path=str(path), report=report))+'\n')
                metrics.flush()
            budget += int(new_count*args.updates_per_new_interval)
            requested = min(budget, args.updates-trainer.step) if args.watch else args.updates-trainer.step
            if not transitions:
                if not args.watch:
                    raise ValueError('No valid finalized execution replay; inspect import reports')
                current = time.monotonic()
                if current-last_wait_report >= 10:
                    print(json.dumps(dict(event='waiting_for_finalized_base40k_episodes',
                        episodes=str(args.episodes), learner_updates=trainer.step,
                        source_id=contract['rlt_source_id'])), flush=True)
                    last_wait_report = current
                time.sleep(2)
                continue
            weights = np.asarray([args.human_sample_weight if t['source'] == 'HUMAN' else 1 for t in transitions], float)
            weights /= weights.sum()
            for _ in range(max(0, requested)):
                indices = rng.choice(len(transitions), size=min(args.batch_size, len(transitions)), replace=True, p=weights)
                batch = stack_batch([transitions[i] for i in indices])
                stats = trainer.update(batch, bc_weight=args.bc_weight, q_weight=args.q_weight)
                budget -= 1
                if trainer.step == 1 or trainer.step % 10 == 0:
                    metrics.write(json.dumps(dict(event='update', step=trainer.step, **stats))+'\n')
                    metrics.flush()
                if trainer.step % 100 == 0:
                    trainer.save(args.output)
            trainer.save(args.output)
            if not args.watch or trainer.step >= args.updates:
                break
            time.sleep(2)
    print(json.dumps(dict(updates=trainer.step, intervals=len(transitions), actor=str(args.output/'actor.npz'))))


if __name__ == '__main__':
    main()
