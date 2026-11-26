"""Offline lossless-observation feature backfill. Never sends robot commands.

Human control receives one counterfactual VLA anchor per <=0.4s window, not one
decision per sample. Original events remain archived alongside derived events.
Original BASE/RL reference actions are never replaced by resampled predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from examples.fr3_rlt_base40k.contract import owned_path, finalized_episode_paths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'examples/fr3_realtime'))
from cartesian_action_plan import load_cartesian_contract, normalize_cartesian_actions


def load_observation(path, expected_capture):
    path = Path(path).resolve(strict=True)
    with np.load(path, allow_pickle=False) as saved:
        required = {'front', 'wrist', 'joints', 'gripper', 'proprio', 'prompt', 'capture_ts'}
        if not required.issubset(saved.files):
            raise ValueError(f'{path}: lossless observation missing fields {sorted(required-set(saved.files))}')
        front, wrist = saved['front'].copy(), saved['wrist'].copy()
        if any(x.dtype != np.uint8 or x.shape != (224, 224, 3) for x in (front, wrist)):
            raise ValueError('Backfill needs the original uint8 RGB224 model inputs, not JPEG approximations')
        joints = np.asarray(saved['joints'], np.float32).reshape(-1)
        gripper = np.asarray(saved['gripper'], np.float32).reshape(-1)
        proprio = np.asarray(saved['proprio'], np.float32)
        capture = float(saved['capture_ts'])
        prompt = str(saved['prompt'])
    if (joints.shape != (7,) or gripper.shape != (1,) or proprio.shape != (30,)
            or not np.isfinite(np.r_[joints, gripper, proprio, capture]).all()
            or not 0 <= gripper[0] <= 1 or not prompt or abs(capture-expected_capture) > 1e-6):
        raise ValueError('Lossless observation state/prompt/capture clock mismatch')
    # joints already follow the model's J7 convention. Do not subtract again.
    obs = {'observation/exterior_image_1_left': front, 'observation/wrist_image_left': wrist,
           'observation/joint_position': joints, 'observation/gripper_position': gripper,
           'prompt': prompt, 'action_space': 'absolute_cartesian_pose'}
    return obs, proprio, hashlib.sha256(path.read_bytes()).hexdigest()


def _z(policy, observation):
    if hasattr(policy, 'encode_observation'):
        value = policy.encode_observation(observation)
    else:
        # Feature-only path: BASE reference action sampling and its RNG state
        # are not touched just to recover a missing representation.
        prefix, mask = policy.extract(observation)
        value = np.asarray(policy._encode(policy.params, prefix, mask))[0].reshape(-1)
    value = np.asarray(value, np.float32)
    if value.shape != (2048,) or not np.isfinite(value).all():
        raise ValueError('Backfill requires a real finite 2048-dimensional trained token feature')
    return value


def _original(event):
    return {'event': 'backfill_original_event', 'original_event': event}


def _manual_window_starts(events, window_sec):
    """Partition complete manual traces; avoid a singleton final anchor.

    This offline grouping never changes any decision input or timestamp. It
    only avoids throwing away the last valid pair at a feature-window edge.
    """
    groups, current = [], []
    for index, event in enumerate(events):
        if event.get('event') in {'handoff_requested', 'execution_hold'}:
            if current:
                groups.append(current)
                current = []
        if event.get('event') != 'manual_observation':
            continue
        if current:
            previous = events[current[-1]]
            if (event['epoch'] != previous['epoch'] or event['critical'] != previous['critical']
                    or float(event['timestamp'])-float(previous['timestamp']) > .15):
                groups.append(current)
                current = []
        current.append(index)
    if current:
        groups.append(current)
    starts, singleton = set(), 0
    for group in groups:
        windows = [[]]
        for index in group:
            if windows[-1] and (float(events[index]['timestamp'])
                                -float(events[windows[-1][0]]['timestamp']) > window_sec+1e-7):
                windows.append([])
            windows[-1].append(index)
        if len(windows) > 1 and len(windows[-1]) == 1 and len(windows[-2]) > 2:
            windows[-1].insert(0, windows[-2].pop())
        for window in windows:
            starts.add(window[0])
            singleton += len(window) == 1
    return starts, singleton


def backfill_events(events, policy, cartesian_contract, *, window_sec=.4, input_directory=None,
                    artifact_root=None):
    """Pure orchestration with injectable real/fake policy for offline tests."""
    if not 0 < window_sec <= .4:
        raise ValueError('Human feature-anchor windows must be positive and <=0.4 seconds')
    events = list(events)
    starts = [e for e in events if e.get('event') == 'episode_start']
    ends = [e for e in events if e.get('event') == 'episode_end']
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError('Backfill requires exactly one finalized episode')
    metadata = policy.metadata
    contract = {key: metadata.get(key, '') for key in ('rlt_source_id', 'rlt_token_id')}
    if metadata.get('rlt_features_ready') is not True or not all(contract.values()):
        raise ValueError('Backfill needs a trained matching token encoder')
    previous = starts[0].get('contract', {})
    if previous.get('rlt_source_id') != contract['rlt_source_id']:
        raise ValueError('Cannot backfill observations from a different frozen SFT source')
    policy_decisions = {str(e.get('decision_id')) for e in events
                        if e.get('event') == 'decision' and e.get('source') != 'HUMAN'}
    window_starts, singleton_windows = _manual_window_starts(events, window_sec)
    result, manual_anchor = [], None
    report = dict(policy_features=0, human_anchors=0, human_samples=0, archived_events=0,
                  source_id=contract['rlt_source_id'], token_id=contract['rlt_token_id'],
                  original_contract=previous, action_reference_replaced=False, robot_commands_sent=0,
                  human_singleton_windows=singleton_windows)

    def observation(event):
        path = Path(event.get('observation_file', ''))
        if not path.is_absolute():
            if input_directory is None:
                raise ValueError('Relative observation file requires explicit input directory')
            path = Path(input_directory)/path
        if artifact_root is not None:
            path = owned_path(path, root=artifact_root, must_exist=True)
        return load_observation(path, float(event['capture_ts']))

    for event_index, event in enumerate(events):
        kind = event.get('event')
        if kind == 'episode_start':
            result.append(_original(event))
            result.append({**event, 'contract': contract,
                           'backfill_original_contract': previous, 'backfill_window_sec': window_sec})
            report['archived_events'] += 1
        elif kind == 'decision' and event.get('source') != 'HUMAN':
            obs, proprio, sha = observation(event)
            recorded = event.get('decision_proprio', event.get('proprio'))
            if recorded is None or not np.allclose(recorded, proprio, atol=1e-6, rtol=0):
                raise ValueError('Decision proprio differs from its lossless observation')
            feature = _z(policy, obs)
            result.append(_original(event))
            result.append({**event, 'z_rl': feature.tolist(), 'contract': contract,
                           'backfill_observation_sha256': sha, 'backfill_feature_only': True})
            report['policy_features'] += 1
            report['archived_events'] += 1
        elif kind == 'manual_observation':
            result.append(event)  # Preserve the exact raw trace and its clocks.
            timestamp, capture = float(event['timestamp']), float(event['capture_ts'])
            if not np.isfinite([timestamp, capture]).all() or abs(timestamp-capture) > 1e-6:
                raise ValueError('Manual state/image anchor must preserve its original observation time')
            if type(event.get('epoch')) is not int or type(event.get('critical')) is not bool:
                raise ValueError('Manual anchor needs epoch and explicit critical flag')
            obs, proprio, sha = observation(event)
            if not np.allclose(proprio, event['current_proprio'], atol=1e-6, rtol=0):
                raise ValueError('Manual execution proprio differs from its actual captured state')
            new_anchor = event_index in window_starts
            if new_anchor:
                # Counterfactual only: inference never publishes this reference.
                seed = int(hashlib.sha256((sha+str(event['epoch'])).encode()).hexdigest()[:8], 16)
                noise = np.random.default_rng(seed).standard_normal((50, 32)).astype(np.float32)
                counterfactual = policy.infer(obs, noise=noise)
                reference, _ = normalize_cartesian_actions(counterfactual['actions'], cartesian_contract, 50)
                feature = np.asarray(counterfactual.get('z_rl'), np.float32)
                if feature.shape != (2048,) or not np.isfinite(feature).all():
                    raise ValueError('Counterfactual inference omitted trained token features')
                identity = f"backfill_human_e{event['epoch']}_{report['human_anchors']:06d}"
                manual_anchor = dict(decision_id=identity, epoch=event['epoch'], capture_ts=capture,
                                     critical=event['critical'], last_sample=timestamp)
                result.append(dict(event='decision', decision_id=identity, epoch=event['epoch'],
                                   capture_ts=capture, timestamp=timestamp, ref_chunk=reference.tolist(),
                                   command_chunk=reference.tolist(), decision_proprio=proprio.tolist(),
                                   z_rl=feature.tolist(), source='HUMAN', critical=event['critical'],
                                   actor_version=0, contract=contract, observation_file=event['observation_file'],
                                   backfill_observation_sha256=sha, counterfactual_reference_only=True,
                                   counterfactual_noise_seed=seed))
                result.append(dict(event='adoption', decision_id=identity, epoch=event['epoch'],
                                   accepted_ts=timestamp, timestamp=timestamp,
                                   meaning='offline_counterfactual_anchor_at_real_manual_observation'))
                report['human_anchors'] += 1
            manual_anchor['last_sample'] = timestamp
            result.append(dict(event='execution', timestamp=timestamp, capture_ts=capture,
                               target_timestamp=event['target_timestamp'], decision_id=manual_anchor['decision_id'],
                               command_id=event['command_id'], epoch=event['epoch'], source='HUMAN',
                               pose_command=event['pose_command'], measured_pose=event['measured_pose'],
                               gripper_intent=event.get('gripper_intent'),
                               current_proprio=event['current_proprio'],
                               backfill_from_lossless_manual_observation=True,
                               backfill_observation_sha256=sha))
            report['human_samples'] += 1
        elif ((kind == 'decision' and event.get('source') == 'HUMAN')
              or (kind in {'adoption', 'segment_end'} and str(event.get('decision_id')) not in policy_decisions)
              or (kind == 'execution' and event.get('source') == 'HUMAN')
              or kind == 'execution_unanchored_human'
              or (kind == 'execution_unanchored' and str(event.get('action_id')) not in policy_decisions)):
            result.append(_original(event))
            report['archived_events'] += 1
        else:
            result.append(event)
            if kind in {'handoff_requested', 'execution_hold'}:
                manual_anchor = None
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--token-checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--window-sec', type=float, default=.4)
    args = parser.parse_args()
    args.episodes = owned_path(args.episodes, root=ROOT, must_exist=True)
    args.output = owned_path(args.output, root=ROOT)
    args.token_checkpoint = owned_path(args.token_checkpoint, root=ROOT, must_exist=True)
    from examples.fr3_rlt_base40k.feature_policy import DEFAULT_CHECKPOINT, DEFAULT_DATASET, load_feature_policy
    checkpoint, dataset = args.checkpoint or DEFAULT_CHECKPOINT, args.dataset or DEFAULT_DATASET
    policy = load_feature_policy(checkpoint, dataset, args.token_checkpoint)
    contract = load_cartesian_contract(dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = finalized_episode_paths(args.episodes)
    if not paths:
        raise ValueError('No finalized episode files')
    for path in paths:
        path = owned_path(path, root=ROOT, must_exist=True)
        # Preserve the input run tree so repeated episode_0001 names cannot collide.
        relative = path.relative_to(args.episodes) if args.episodes.is_dir() else Path(path.name)
        output = owned_path(args.output/relative.parent/(path.stem+'.backfilled.jsonl'), root=ROOT)
        if output.exists() or path.resolve() == output.resolve():
            raise ValueError('Backfill must write a new file, never overwrite original logs')
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not any(e.get('event', e.get('type')) == 'episode_end' for e in events):
            continue
        filled, report = backfill_events(events, policy, contract, window_sec=args.window_sec,
                                         input_directory=path.parent, artifact_root=ROOT)
        def json_value(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value).__name__)
        temporary = output.with_suffix('.pending')
        output.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open('x') as stream:
            for event in filled:
                stream.write(json.dumps(event, default=json_value, allow_nan=False)+'\n')
        temporary.rename(output)
        report.update(input=str(path.resolve()), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      output=str(output.resolve()))
        output.with_suffix('.report.json').write_text(json.dumps(report, indent=2))
        (args.output/'rlt_contract.json').write_text(json.dumps(
            {key: policy.metadata[key] for key in ('rlt_source_id', 'rlt_token_id')}, indent=2))
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
