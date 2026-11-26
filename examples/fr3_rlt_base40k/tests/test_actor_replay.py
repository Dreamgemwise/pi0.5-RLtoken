from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.fr3_rlt_base40k.actor import (ActorConfig, ResidualPolicy, build_proprio, phase_coordinates,
                   PROPRIO_DIM)
from examples.fr3_rlt_base40k.learn import RLTTrainer
from examples.fr3_rlt_base40k.replay import build_transitions, duration_discount, stack_batch


def plan():
    x = np.zeros((50, 8), np.float32)
    x[:, :3] = [.4, .1, .2]
    x[:, 6] = 1
    x[:, 7] = .5
    return x


def fixture_events(*, human=True, count=8, dz=.002):
    reference = plan()
    decision = dict(event='decision', decision_id='p1', epoch=2, capture_ts=1000.,
                    ref_chunk=reference.tolist(), z_rl=np.ones(16).tolist(),
                    decision_proprio=np.zeros(30).tolist(), critical=True, actor_version=0)
    events = [dict(event='episode_start'), decision,
              dict(event='adoption', decision_id='p1', epoch=2, accepted_ts=1000.09)]
    for i in range(count):
        command = reference[0].copy()
        command[2] += dz
        events.append(dict(event='execution', timestamp=1000.1+i/15,
                           target_timestamp=1000.18+i/15,
                           decision_id='p1', epoch=2, current_proprio=np.ones(30).tolist(),
                           pose_command=command.tolist(), measured_pose=reference[0, :7].tolist(),
                           source='HUMAN' if human else 'RL'))
    events.append(dict(event='episode_end', timestamp=events[-1]['timestamp']+.001,
                       success=True, done=True, reason='success'))
    return events


def test_zero_actor_is_exact_baseline_and_quaternion_gripper_unchanged():
    config = ActorConfig(z_dim=16, hidden_dim=16)
    actor = ResidualPolicy(config)
    reference = plan()
    result = actor.predict(np.ones(16), np.zeros(30), reference)
    np.testing.assert_array_equal(result, reference)
    noisy = actor.predict(np.ones(16), np.zeros(30), reference, noise_std_m=.003,
                          rng=np.random.default_rng(1))
    assert np.max(np.abs(noisy[:, :3]-reference[:, :3])) <= .0030001
    np.testing.assert_array_equal(noisy[:, 3:], reference[:, 3:])
    with pytest.raises(ValueError):
        actor.predict(np.ones(16), np.zeros(30), reference, noise_std_m=.001)


def test_checkpoint_contract_and_parameter_roundtrip(tmp_path):
    actor = ResidualPolicy(ActorConfig(z_dim=16, hidden_dim=16), version=7,
                           contract={'rlt_source_id': 'sft', 'rlt_token_id': 'token'})
    actor.save(tmp_path/'actor.npz')
    restored = ResidualPolicy.load(tmp_path/'actor.npz', expected_contract=actor.contract)
    assert restored.version == 7
    np.testing.assert_array_equal(actor.predict(np.ones(16), np.zeros(30), plan()),
                                  restored.predict(np.ones(16), np.zeros(30), plan()))
    with pytest.raises(ValueError, match='contract'):
        ResidualPolicy.load(tmp_path/'actor.npz', expected_contract={'other': 'bad'})


def test_proprio_layout_and_fixed_units():
    values = build_proprio([np.pi]*7+[.5], [.4, .1, .2, 0, 0, 0, 1],
                            [.05]*3+[.3]*3, [.15]*3+[.8]*3, .2, .1, False)
    assert values.shape == (PROPRIO_DIM,)
    np.testing.assert_allclose(values[:7], 1.)
    np.testing.assert_allclose(values[15:27], 1.)
    with pytest.raises(ValueError):
        build_proprio([0]*8, [0]*7, [0]*6, [0]*6, 0., 0., False)


def test_real_intervals_only_and_terminal_reward():
    transitions, report = build_transitions(fixture_events())
    assert len(transitions) == 7  # 8 real execution states, not 15 model rows.
    assert report['terminal_reward_attached']
    assert sum(t['reward'] for t in transitions) == 1
    assert transitions[-1]['done']
    assert not any(t['done'] for t in transitions[:-1])
    np.testing.assert_allclose([t['duration_sec'] for t in transitions], 1/15, atol=1e-9)
    np.testing.assert_allclose(transitions[0]['bc_target_xyz'], [0, 0, .002], atol=1e-7)
    assert transitions[0]['low'] == 1  # target at t+.08, not timestamp alone.
    np.testing.assert_array_equal(transitions[0]['decision_proprio'], np.zeros(30))
    np.testing.assert_array_equal(transitions[0]['current_proprio'], np.ones(30))


def test_baseline_rl_bc_uses_reference_not_rl_action():
    transitions, _ = build_transitions(fixture_events(human=False))
    np.testing.assert_array_equal(transitions[0]['bc_target_xyz'], [0, 0, 0])
    assert transitions[0]['residual_xyz'][2] > .0019


def test_unexecuted_tail_cannot_change_bc_targets():
    original = fixture_events(count=4)
    changed = copy.deepcopy(original)
    changed[1]['ref_chunk'][12][2] = .99
    a, _ = build_transitions(original)
    b, _ = build_transitions(changed)
    np.testing.assert_array_equal(stack_batch(a)['bc_target_xyz'], stack_batch(b)['bc_target_xyz'])
    assert max(t['high'] for t in b) < 12


def test_missing_adoption_and_state_are_not_fabricated():
    events = fixture_events()
    events = [e for e in events if e['event'] != 'adoption']
    transitions, report = build_transitions(events)
    assert not transitions and report['invalid_samples'] == 8
    events = fixture_events()
    del events[4]['current_proprio']
    transitions, report = build_transitions(events)
    assert report['invalid_samples'] == 1
    assert len(transitions) == 5  # no interval bridges the invalid sample.


def test_unsupported_rotation_and_outsize_corrections_are_separate():
    transitions, report = build_transitions(fixture_events(dz=.02))
    assert not transitions and report['excluded_unsupported_xyz'] == 7
    events = fixture_events()
    for event in events:
        if event['event'] == 'execution':
            event['pose_command'][3:7] = [0, 0, np.sin(.1), np.cos(.1)]
    transitions, report = build_transitions(events)
    assert not transitions and report['excluded_rotation_gripper'] == 7


def test_manual_hold_does_not_treat_unknown_initial_gripper_placeholder_as_open():
    events = fixture_events()
    # A physically held object at startup can have unknown command intent.
    # Its telemetry placeholder is zero, while VLA plans to keep it closed.
    events[1]['ref_chunk'] = plan().tolist()
    for row in events[1]['ref_chunk']:
        row[7] = 1.
    for event in events:
        if event['event'] == 'execution':
            event['pose_command'][7] = 0.
            event['gripper_intent'] = 'hold'
    transitions, report = build_transitions(events)
    assert len(transitions) == 7
    assert report['human_hold_gripper_placeholders_ignored'] == 7
    assert transitions[-1]['done'] and transitions[-1]['reward'] == 1.
    assert all(not t['gripper_value_compared'] and t['gripper_intent'] == 'hold' for t in transitions)
    # Legacy records with no explicit hold retain the strict old comparison.
    for event in events:
        if event['event'] == 'execution':
            del event['gripper_intent']
    assert not build_transitions(events)[0]
    # The hold exception must not hide an actual manual opening or rotation.
    for event in events:
        if event['event'] == 'execution':
            event['gripper_intent'] = 'open'
    assert not build_transitions(events)[0]
    for event in events:
        if event['event'] == 'execution':
            event['gripper_intent'] = 'hold'
            event['pose_command'][3:7] = [0., 0., np.sin(.1), np.cos(.1)]
    assert not build_transitions(events)[0]


def test_gap_and_handoff_do_not_form_wrong_control_intervals():
    events = fixture_events()
    events.insert(-1, dict(event='segment_end', decision_id='p1', timestamp=1000.2, reason='handoff'))
    transitions, report = build_transitions(events)
    assert len(transitions) == 6 and report['excluded_interval'] == 1
    events = fixture_events()
    events[-1]['timestamp'] += 10
    transitions, report = build_transitions(events)
    assert not report['terminal_reward_attached']
    assert sum(t['reward'] for t in transitions) == 0


def test_duration_discount_and_phase():
    np.testing.assert_allclose(duration_discount([1/15, 2/15, .5], .99), [.99, .99**2, .99**7.5])
    assert phase_coordinates(100, 100) == (0, 1, 0.)
    assert phase_coordinates(100, 102) == (29, 30, 0.)
    assert phase_coordinates(100, 104) == (49, 49, 0.)
    with pytest.raises(ValueError):
        duration_discount([-1])


def test_bc_updates_are_finite_reduce_error_and_leave_unexecuted_output_rows_zero(tmp_path):
    config = ActorConfig(z_dim=16, hidden_dim=16)
    trainer = RLTTrainer(config, contract={'rlt_source_id': 'sft', 'rlt_token_id': 'token'})
    transitions, _ = build_transitions(fixture_events(count=4))
    batch = stack_batch(transitions)
    stats = [trainer.update(batch) for _ in range(150)]
    assert all(np.isfinite(list(s.values())).all() for s in stats)
    assert stats[-1]['bc_loss'] < stats[0]['bc_loss']*.25
    command = trainer.policy.predict(np.ones(16), np.zeros(30), plan())
    np.testing.assert_array_equal(command[:, 3:], plan()[:, 3:])
    np.testing.assert_array_equal(command[12:, :3], plan()[12:, :3])
    trainer.save(tmp_path)
    restored = RLTTrainer(config, contract=trainer.policy.contract)
    restored.restore(tmp_path)
    assert restored.step == 150
    np.testing.assert_array_equal(command, restored.policy.predict(np.ones(16), np.zeros(30), plan()))
    # Explicit Q update uses true tick durations and can save a finite snapshot.
    stats = restored.update(batch, q_weight=.1)
    assert np.isfinite(list(stats.values())).all()
    assert abs(stats['mean_discount']-.99) < 1e-5


def test_terminal_td_does_not_bootstrap():
    config = ActorConfig(z_dim=16, hidden_dim=16)
    trainer = RLTTrainer(config)
    transitions, _ = build_transitions(fixture_events(count=2))
    batch = stack_batch(transitions)
    assert batch['done'][0] == 1
    stats = trainer.update(batch)
    assert stats['target_mean'] == pytest.approx(1.)


def test_delayed_result_after_observed_hold_preserves_confirmation_delay():
    events = fixture_events(count=4)
    end = events.pop()
    last_tick = events[-1]['timestamp']
    for offset in [.1, .3, .5, .7]:
        events.append(dict(event='execution_hold', timestamp=last_tick+offset,
                           epoch=3, owner='hold', decision_id='p1',
                           measured_pose=plan()[0, :7].tolist(), current_proprio=np.zeros(30).tolist()))
    end['timestamp'] = last_tick+.75
    events.append(end)
    transitions, report = build_transitions(events)
    assert report['terminal_reward_attached'] and report['terminal_confirmed_after_hold']
    assert transitions[-1]['reward'] == 1
    assert transitions[-1]['label_confirmation_delay_sec'] == pytest.approx(.75)
    assert transitions[-1]['next_timestamp'] == last_tick  # Never falsify capture timestamps.
    assert transitions[-1]['label_confirmation_timestamp'] == end['timestamp']


def test_delayed_success_cannot_jump_over_new_noncritical_base_motion():
    events = fixture_events(count=4)
    end = events.pop()
    last_tick = events[-1]['timestamp']
    wrong = copy.deepcopy(events[-1])
    wrong.update(timestamp=last_tick+.1, target_timestamp=last_tick+.18, source='BASE', decision_id='new')
    events.append(wrong)
    events.append(dict(event='execution_hold', timestamp=last_tick+.7, epoch=4, owner='hold',
                       decision_id='new', measured_pose=plan()[0, :7].tolist(), current_proprio=np.zeros(30).tolist()))
    end['timestamp'] = last_tick+.75
    events.append(end)
    transitions, report = build_transitions(events)
    assert not report['terminal_reward_attached']
    assert sum(t['reward'] for t in transitions) == 0


def test_hold_label_requires_actual_state_and_pause_is_not_terminal():
    events = fixture_events(count=4)
    end = events.pop()
    last_tick = events[-1]['timestamp']
    events.append(dict(event='execution_hold', timestamp=last_tick+.5, epoch=3, owner='hold'))
    end['timestamp'] = last_tick+.55
    events.append(end)
    _, report = build_transitions(events)
    assert not report['terminal_reward_attached']
    events[-2].update(measured_pose=plan()[0, :7].tolist(), current_proprio=np.zeros(30).tolist())
    events[-1].update(done=False, success=False, reason='pause')
    transitions, report = build_transitions(events)
    assert not report['terminal_reward_attached'] and not transitions[-1]['done']
