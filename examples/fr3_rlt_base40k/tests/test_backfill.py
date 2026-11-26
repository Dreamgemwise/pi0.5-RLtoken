import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.fr3_rlt_base40k.backfill import backfill_events, load_observation
from examples.fr3_rlt_base40k.replay import build_transitions


def reference():
    out = np.tile(np.array([.4, .1, .2, 0, 0, 0, 1., .5], np.float32), (50, 1))
    return out


def observation(path, timestamp, *, prompt=True):
    fields = dict(front=np.zeros((224, 224, 3), np.uint8), wrist=np.zeros((224, 224, 3), np.uint8),
                  joints=np.array([0, 0, 0, -2, 0, 2, 1.], np.float32), gripper=np.array([.5]),
                  proprio=np.zeros(30, np.float32), capture_ts=np.array(timestamp))
    if prompt:
        fields['prompt'] = np.array('Insert the red block into the green block')
    np.savez_compressed(path, **fields)


class FakeFeaturePolicy:
    metadata = dict(rlt_source_id='sft', rlt_token_id='trained-token', rlt_features_ready=True)

    def __init__(self):
        self.feature_calls, self.infer_calls = 0, 0

    def encode_observation(self, obs):
        self.feature_calls += 1
        assert obs['observation/joint_position'][6] == 1.  # No second J7 offset.
        return np.ones(2048, np.float32)

    def infer(self, obs, *, noise):
        self.infer_calls += 1
        assert noise.shape == (50, 32)
        out = reference()
        out[:, 6] = .2  # Real model raw quaternion norms need normalization.
        return dict(actions=out, z_rl=np.ones(2048, np.float32))


def events(tmp_path):
    obs = tmp_path/'policy.npz'
    observation(obs, 1000.)
    result = [dict(event='episode_start', timestamp=1000.,
                   contract=dict(rlt_source_id='sft', rlt_token_id='')),
              dict(event='decision', decision_id=1, source='BASE', epoch=2, capture_ts=1000.,
                   ref_chunk=reference().tolist(), proprio=np.zeros(30).tolist(),
                   observation_file=str(obs), z_rl=None, critical=False),
              dict(event='adoption', decision_id=1, accepted_ts=1000.1, epoch=2),
              dict(event='handoff_requested', timestamp=1001., owner='human', epoch=3)]
    for i in range(8):
        timestamp = 1001.+i/15
        path = tmp_path/f'manual_{i}.npz'
        observation(path, timestamp)
        command = reference()[0].copy()
        command[2] += .001
        result.append(dict(event='manual_observation', timestamp=timestamp, capture_ts=timestamp,
                           epoch=3, command_id=10+i, observation_file=str(path),
                           pose_command=command.tolist(), measured_pose=reference()[0, :7].tolist(),
                           current_proprio=np.zeros(30).tolist(), target_timestamp=timestamp+.08,
                           critical=True))
        # Existing unanchored logs and per-teleop IDs must not erase all data.
        result.append(dict(event='execution_unanchored_human', timestamp=timestamp))
        result.append(dict(event='segment_end', timestamp=timestamp+.01, decision_id=10+i))
    last = 1001.+7/15
    result.extend([dict(event='handoff_requested', timestamp=last+.01, owner='hold', epoch=4),
                   dict(event='execution_hold', timestamp=last+.5, epoch=4, owner='hold',
                        current_proprio=np.zeros(30).tolist(), measured_pose=reference()[0, :7].tolist()),
                   dict(event='episode_end', timestamp=last+.55, success=True, done=True, reason='human_success')])
    return result


def test_backfill_groups_real_manual_samples_and_preserves_original_policy_reference(tmp_path):
    original = events(tmp_path)
    before = copy.deepcopy(original)
    fake = FakeFeaturePolicy()
    filled, report = backfill_events(original, fake, dict(xyz_min_m=np.zeros(3), xyz_max_m=np.ones(3)))
    assert original == before
    assert report['human_samples'] == 8 and 1 < report['human_anchors'] < 8
    assert fake.feature_calls == 1 and fake.infer_calls == report['human_anchors']
    assert not report['action_reference_replaced'] and report['robot_commands_sent'] == 0
    active = [e for e in filled if e['event'] == 'decision']
    base = next(e for e in active if e['source'] == 'BASE')
    assert base['ref_chunk'] == before[1]['ref_chunk']
    assert base['capture_ts'] == before[1]['capture_ts']
    assert len(base['z_rl']) == 2048
    assert filled[1]['contract'] == dict(rlt_source_id='sft', rlt_token_id='trained-token')
    derived = [e for e in filled if e['event'] == 'execution' and e['source'] == 'HUMAN']
    assert len(derived) == 8
    original_ticks = [e['timestamp'] for e in original if e['event'] == 'manual_observation']
    assert [e['timestamp'] for e in derived] == original_ticks
    transitions, replay_report = build_transitions(filled)
    assert len(transitions) >= 4 and all(t['source'] == 'HUMAN' for t in transitions)
    assert replay_report['terminal_reward_attached']
    assert replay_report['terminal_confirmed_after_hold']
    assert replay_report['label_confirmation_delay_sec'] == pytest.approx(.55)


def test_source_mismatch_and_missing_lossless_prompt_refused(tmp_path):
    original = events(tmp_path)
    original[0]['contract']['rlt_source_id'] = 'other-vla'
    with pytest.raises(ValueError, match='different frozen SFT'):
        backfill_events(original, FakeFeaturePolicy(), {})
    path = tmp_path/'no_prompt.npz'
    observation(path, 1000., prompt=False)
    with pytest.raises(ValueError, match='missing fields'):
        load_observation(path, 1000.)


def test_capture_clocks_and_original_joint_input_are_not_refreshed(tmp_path):
    path = tmp_path/'observation.npz'
    observation(path, 1000.)
    with pytest.raises(ValueError, match='clock mismatch'):
        load_observation(path, 1000.2)
    obs, proprio, _ = load_observation(path, 1000.)
    assert obs['observation/joint_position'][6] == 1.
    assert proprio.shape == (30,)


def test_backfill_preserves_manual_hold_intent_and_original_gripper_value(tmp_path):
    original = events(tmp_path)
    for event in original:
        if event['event'] == 'manual_observation':
            event['gripper_intent'] = 'hold'
            event['pose_command'][7] = 0.
    filled, report = backfill_events(original, FakeFeaturePolicy(),
                                      dict(xyz_min_m=np.zeros(3), xyz_max_m=np.ones(3)))
    executed = [e for e in filled if e.get('event') == 'execution' and e.get('source') == 'HUMAN']
    assert len(executed) == 8
    assert all(e['gripper_intent'] == 'hold' and e['pose_command'][7] == 0. for e in executed)
    transitions, replay_report = build_transitions(filled)
    assert len(transitions) >= 4
    assert replay_report['human_hold_gripper_placeholders_ignored'] == len(transitions)
    assert replay_report['terminal_reward_attached']
