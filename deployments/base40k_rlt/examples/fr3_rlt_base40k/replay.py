"""Reconstruct real control intervals, never label an unexecuted H50 tail.

The actor evaluates a whole plan at decision time. The critic evaluates one
actually adopted target interval at a time, conditioned on the current
observable execution state. Future duration/masks do not enter either network.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from examples.fr3_rlt_base40k.actor import PROPRIO_DIM, phase_coordinates

SOURCES = {'BASE', 'RL', 'HUMAN'}


def _finite(value, shape, name):
    array = np.asarray(value, np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite {shape}")
    return array


def _stamp(event, key='timestamp'):
    value = event.get(key)
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be an original finite positive timestamp")
    return float(value)


def _identity(event):
    value = event.get('decision_id')
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value):
        raise ValueError("Missing decision_id")
    return str(value)


def _reference_row(plan, coordinates):
    low, high, weight = coordinates
    row = plan[low]*(1-weight)+plan[high]*weight
    # This row is used for critic conditioning, not robot quaternion commands.
    row[3:7] /= max(float(np.linalg.norm(row[3:7])), 1e-8)
    return row


def _context(execution, decisions, adoptions):
    identity = _identity(execution)
    if identity not in decisions or identity not in adoptions:
        raise ValueError("Execution requires matching decision and C++ adoption acknowledgement")
    decision, adoption = decisions[identity], adoptions[identity]
    stamp = _stamp(execution)
    if stamp < _stamp(adoption, 'accepted_ts') or stamp < _stamp(decision, 'capture_ts'):
        raise ValueError("Execution precedes its actual observation/adoption")
    if stamp > _stamp(decision, 'capture_ts') + 50/15 + 1e-6:
        raise ValueError("Execution exceeds the original Base H50 prediction horizon")
    epoch = execution.get('epoch')
    if type(epoch) is not int or epoch <= 0 or epoch != adoption.get('epoch', decision.get('epoch')):
        raise ValueError("Execution epoch does not match adopted control ownership")
    if execution.get('source') not in SOURCES:
        raise ValueError("Each execution needs an explicit BASE/RL/HUMAN source")
    gripper_intent = execution.get('gripper_intent')
    if gripper_intent is not None and (not isinstance(gripper_intent, str)
                                       or gripper_intent not in {'hold', 'open', 'close'}):
        raise ValueError("Manual gripper intent must be hold, open or close")
    reference = _finite(decision.get('ref_chunk'), (50, 8), 'ref_chunk')
    if (not np.allclose(np.linalg.norm(reference[:, 3:7], axis=-1), 1, atol=1e-4, rtol=0)
            or np.any(reference[:, 7] < 0) or np.any(reference[:, 7] > 1)):
        raise ValueError("Replay reference must preserve normalized quaternion/closed-fraction contract")
    z = np.asarray(decision.get('z_rl'), np.float32)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all():
        raise ValueError("Decision requires real finite frozen-encoder features")
    proprio = _finite(decision.get('decision_proprio', decision.get('proprio')),
                       (PROPRIO_DIM,), 'decision_proprio')
    current = _finite(execution.get('current_proprio'), (PROPRIO_DIM,), 'current_proprio')
    command = _finite(execution.get('pose_command'), (8,), 'pose_command')
    measured = _finite(execution.get('measured_pose'), (7,), 'measured_pose')
    if abs(np.linalg.norm(command[3:7])-1) > 1e-4 or abs(np.linalg.norm(measured[3:7])-1) > 1e-4:
        raise ValueError("Execution command/measurement quaternion must be unit xyzw")
    target_stamp = execution.get('target_timestamp', stamp)
    if (isinstance(target_stamp, bool) or not isinstance(target_stamp, (int, float))
            or not np.isfinite(target_stamp) or not stamp <= target_stamp <= stamp+.5):
        raise ValueError("Target timestamp must preserve the known execution lookahead")
    coordinates = phase_coordinates(_stamp(decision, 'capture_ts'), float(target_stamp))
    row = _reference_row(reference, coordinates)
    return dict(decision=decision, identity=identity, timestamp=stamp, reference=reference, z=z,
                decision_proprio=proprio, current_proprio=current, command=command,
                ref_row=row, coordinates=coordinates, source=execution['source'], epoch=epoch,
                measured_pose=measured, gripper_intent=gripper_intent)


def _confirmed_hold_tail(events, final, end_stamp):
    """Verify a delayed label refers to the last real action, not later motion.

    Confirmation time stays intact. Holding/braking is a separate observed
    interval; it is not fabricated as another XYZ actor action.
    """
    tail, holds = [], []
    for event in events:
        kind = event.get('event', event.get('type'))
        if kind in {'handoff_requested', 'teleop_sent', 'decision'}:
            # Proposal capture clocks can precede issuance by an inference.
            # Use real command/log issue time when available to detect motion
            # requests between the last action and delayed human confirmation.
            stamp = event.get('sent_ts', event.get('unix_s', event.get('timestamp')))
        else:
            stamp = event.get('timestamp', event.get('accepted_ts'))
        if isinstance(stamp, (int, float)) and final['next_timestamp'] < stamp <= end_stamp:
            tail.append((kind, event, float(stamp)))
    for kind, event, _ in tail:
        if kind in {'execution', 'execution_unanchored', 'execution_unanchored_human', 'teleop_sent', 'adoption'}:
            return False, 'A newer action/observation intervened after the last learnable interval'
        if kind == 'decision' and str(event.get('decision_id')) != str(final['decision_id']):
            return False, 'A new policy proposal intervened before delayed confirmation'
        if kind == 'handoff_requested' and event.get('owner') != 'hold':
            return False, 'Control resumed after the candidate terminal interval'
        if kind == 'execution_hold':
            if event.get('owner') != 'hold':
                return False, 'Delayed confirmation requires explicit hold ownership'
            if type(event.get('epoch')) is not int or event['epoch'] <= 0:
                return False, 'Hold sample lacks a valid ownership epoch'
            try:
                pose = _finite(event.get('measured_pose', event.get('actualpose')), (7,), 'hold measured pose')
                _finite(event.get('current_proprio'), (PROPRIO_DIM,), 'hold current proprio')
                if abs(np.linalg.norm(pose[3:7])-1) > 1e-4:
                    raise ValueError('Invalid held-state quaternion')
            except ValueError as error:
                return False, str(error)
            holds.append(event)
    if not holds or end_stamp-_stamp(holds[-1]) > .15:
        return False, 'Delayed terminal label needs a fresh real hold-state observation'
    # Epoch changes among hold samples could hide another control takeover.
    if len({event['epoch'] for event in holds}) != 1:
        return False, 'Hold confirmation spans multiple ownership epochs'
    return True, ''


def build_transitions(events, *, max_residual_m=.003, max_interval_sec=.15,
                      max_terminal_lag_sec=.25) -> tuple[list[dict], dict]:
    """Return tick-aligned transitions and explicit rejected/unsupported counts.

    Event schema:
      decision: decision_id, epoch, capture_ts, ref_chunk50x8,
                z_rl, decision_proprio30, critical(bool), actor_version
      adoption: decision_id, epoch, accepted_ts
      execution: timestamp, decision_id, epoch, current_proprio30,
                 pose_command8(base->flange), measured_pose7, source
      segment_end: decision_id, timestamp, reason
      episode_end: timestamp, success(bool), done(bool), reason

    Training uses adjacent real execution samples. A missing sample, stale
    interval or ownership change cuts the sequence. Unsupported rotation,
    gripper and >bound human corrections are logged and excluded from this
    XYZ-only learner, rather than silently pretending the actor can copy them.
    """
    events = list(events)
    if not 0 < max_residual_m <= .01 or not 0 < max_interval_sec <= .5:
        raise ValueError("Invalid replay bounds")
    decisions, adoptions, contexts, transitions = {}, {}, [], []
    report = dict(decisions=0, adopted=0, execution_samples=0, transitions=0,
                  invalid_samples=0, excluded_interval=0, excluded_noncritical=0,
                  excluded_unsupported_xyz=0, excluded_rotation_gripper=0,
                  human_hold_gripper_placeholders_ignored=0,
                  terminal_reward_attached=False, terminal_confirmed_after_hold=False,
                  label_confirmation_delay_sec=None, errors=[])
    end_event = None
    boundaries = []
    episode_count = 0
    for event in events:
        kind = event.get('event', event.get('type'))
        if kind == 'episode_start':
            episode_count += 1
            if episode_count > 1:
                raise ValueError("build_transitions consumes one episode at a time")
        elif kind == 'decision':
            identity = _identity(event)
            if identity in decisions:
                raise ValueError("Duplicate decision_id in episode")
            if type(event.get('critical')) is not bool:
                raise ValueError("Decision critical flag must be explicit")
            decisions[identity] = event
            report['decisions'] += 1
        elif kind == 'adoption':
            identity = _identity(event)
            if identity not in decisions:
                raise ValueError("Adoption precedes decision")
            _stamp(event, 'accepted_ts')
            adoptions[identity] = event
            report['adopted'] += 1
        elif kind == 'execution':
            report['execution_samples'] += 1
            try:
                context = _context(event, decisions, adoptions)
                if contexts and contexts[-1] is not None and context['timestamp'] <= contexts[-1]['timestamp']:
                    raise ValueError("Execution timestamps must strictly increase")
                contexts.append(context)
            except ValueError as error:
                report['invalid_samples'] += 1
                if len(report['errors']) < 20:
                    report['errors'].append(str(error))
                # Invalid records cannot bridge two otherwise valid samples.
                contexts.append(None)
        elif kind == 'segment_end':
            boundaries.append(_stamp(event))
        elif kind in {'execution_hold', 'execution_unanchored', 'execution_unanchored_human'}:
            contexts.append(None)  # A hold or missing feature cannot bridge action intervals.
        elif kind == 'episode_end':
            _stamp(event)
            if type(event.get('success')) is not bool or type(event.get('done')) is not bool:
                raise ValueError("Episode result needs explicit success and done booleans")
            if event['success'] and not event['done']:
                raise ValueError("Success must be a terminal episode")
            end_event = event
    for start, end in zip(contexts[:-1], contexts[1:]):
        if start is None or end is None:
            continue
        duration = end['timestamp']-start['timestamp']
        if not 0 < duration <= max_interval_sec:
            report['excluded_interval'] += 1
            continue
        if (start['identity'] != end['identity'] or start['epoch'] != end['epoch']
                or any(start['timestamp'] < stamp < end['timestamp'] for stamp in boundaries)):
            # Never attribute a handoff/replan-straddling sample to one owner.
            report['excluded_interval'] += 1
            continue
        if not start['decision']['critical'] or not end['decision']['critical']:
            report['excluded_noncritical'] += 1
            continue
        # An ownership switch is allowed only at the next observed state. The
        # start action governs this real interval; source is never whole-chunk.
        residual = start['command'][:3]-start['ref_row'][:3]
        if np.any(np.abs(residual) > max_residual_m+1e-6):
            report['excluded_unsupported_xyz'] += 1
            continue
        dot = abs(float(np.dot(start['command'][3:7], start['ref_row'][3:7])))
        human = start['source'] == 'HUMAN'
        # In a human hold command, pose[7] is telemetry/placeholding only. In
        # particular an initially held object must not be labelled "opened"
        # because the controller has not issued a gripper command this run.
        # This exception never changes the raw command, and never exempts a
        # manual rotation or an explicit open/close correction.
        hold_gripper = human and start['gripper_intent'] == 'hold'
        gripper_mismatch = abs(start['command'][7]-start['ref_row'][7]) > .02
        if dot < np.cos(np.deg2rad(.5)/2) or (gripper_mismatch and not hold_gripper):
            report['excluded_rotation_gripper'] += 1
            continue
        if hold_gripper and gripper_mismatch:
            report['human_hold_gripper_placeholders_ignored'] += 1
        low, high, weight = start['coordinates']
        next_low, next_high, next_weight = end['coordinates']
        transitions.append(dict(
            decision_id=start['identity'], next_decision_id=end['identity'],
            actor_version=int(start['decision'].get('actor_version', 0)), source=start['source'],
            z_rl=start['z'], decision_proprio=start['decision_proprio'], ref_chunk=start['reference'],
            current_proprio=start['current_proprio'], ref_row=start['ref_row'],
            low=low, high=high, weight=weight, residual_xyz=residual,
            bc_target_xyz=residual if human else np.zeros(3, np.float32), bc_weight=1.,
            next_z_rl=end['z'], next_decision_proprio=end['decision_proprio'], next_ref_chunk=end['reference'],
            next_current_proprio=end['current_proprio'], next_ref_row=end['ref_row'],
            next_low=next_low, next_high=next_high, next_weight=next_weight,
            timestamp=start['timestamp'], next_timestamp=end['timestamp'], duration_sec=duration,
            measured_pose=start['measured_pose'], next_measured_pose=end['measured_pose'],
            gripper_intent=start['gripper_intent'], gripper_value_compared=not hold_gripper,
            reward=0., done=False))
    if end_event is not None and transitions and end_event['done']:
        final = transitions[-1]
        lag = _stamp(end_event)-final['next_timestamp']
        # A late label cannot jump over a later (possibly unsupported) action.
        later_actions = [e for e in events if e.get('event', e.get('type')) in
                         {'execution', 'execution_unanchored', 'execution_unanchored_human'}
                         and isinstance(e.get('timestamp'), (int, float))
                         and final['next_timestamp'] < e['timestamp'] <= _stamp(end_event)]
        direct = 0 <= lag <= max_terminal_lag_sec and not later_actions
        delayed, reason = (False, '') if direct else _confirmed_hold_tail(events, final, _stamp(end_event))
        if direct or (lag >= 0 and delayed):
            final['reward'] = float(end_event['success'])
            final['done'] = True
            final['label_confirmation_delay_sec'] = lag
            final['label_confirmation_timestamp'] = _stamp(end_event)
            final['terminal_confirmed_after_hold'] = not direct
            report['terminal_reward_attached'] = True
            report['terminal_confirmed_after_hold'] = not direct
            report['label_confirmation_delay_sec'] = lag
        else:
            report['errors'].append(reason or "Terminal label has no sufficiently recent real execution interval; not attached")
    report['transitions'] = len(transitions)
    return transitions, report


TRAIN_FIELDS = ('z_rl', 'decision_proprio', 'ref_chunk', 'current_proprio', 'ref_row',
                'low', 'high', 'weight', 'residual_xyz', 'bc_target_xyz', 'bc_weight',
                'next_z_rl', 'next_decision_proprio', 'next_ref_chunk', 'next_current_proprio', 'next_ref_row',
                'next_low', 'next_high', 'next_weight', 'duration_sec', 'reward', 'done')


def stack_batch(transitions):
    if not transitions:
        raise ValueError("No valid adopted execution intervals to train")
    result = {}
    for key in TRAIN_FIELDS:
        dtype = np.int32 if key in {'low', 'high', 'next_low', 'next_high'} else np.float32
        result[key] = np.asarray([entry[key] for entry in transitions], dtype=dtype)
        if not np.isfinite(result[key]).all():
            raise ValueError(f"Nonfinite replay batch field {key}")
    return result


def read_episode(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def duration_discount(duration_sec, gamma=.99):
    duration = np.asarray(duration_sec)
    if not np.isfinite(duration).all() or np.any(duration <= 0) or not 0 < gamma <= 1:
        raise ValueError("Invalid duration or discount")
    return np.power(gamma, 15*duration)
