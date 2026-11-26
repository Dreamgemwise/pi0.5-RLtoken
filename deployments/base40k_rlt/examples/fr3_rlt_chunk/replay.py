"""Chunk-boundary RLT replay for the FR3 absolute-pose action interface.

The VLA predicts H50. The controller executes exactly C10 selected targets,
starting its clock at adoption. Each learning transition ends at a *new*
camera/state/VLA anchor captured after those ten steps completed. Replanning
to another decision is the normal next state, rather than a reason to delete
the transition. No controller, camera, gamepad, JAX or network IO lives here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


EPISODE_FORMAT = "fr3_base40k_chunk_rlt_episode_v1"
CHUNK_LEN = 10
ACTION_DIM = 8
VLA_HORIZON = 50
Z_DIM = 2048
PROPRIO_DIM = 30
ACTION_DT = 1. / 15.
SOURCES = {"BASE": 0, "RL": 1}
TRAIN_FIELDS = (
    "z_rl", "proprio", "ref_chunk", "action_chunk", "rewards", "done",
    "next_z_rl", "next_proprio", "next_ref_chunk", "bc_target_chunk", "source_chunk",
    "valid_steps_mask", "valid_steps",
)


def _kind(event):
    return event.get("event", event.get("type"))


def _array(value, shape, name):
    result = np.asarray(value, np.float32)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite {shape}")
    return result.copy()


def _actions(value, rows, name):
    result = _array(value, (rows, ACTION_DIM), name)
    if not np.allclose(np.linalg.norm(result[:, 3:7], axis=1), 1., atol=1e-4, rtol=0):
        raise ValueError(f"{name} requires unit xyzw quaternions")
    if np.any(result[:, 7] < 0.) or np.any(result[:, 7] > 1.):
        raise ValueError(f"{name} requires gripper closed fractions in [0,1]")
    return result


def _stamp(event, key):
    result = event.get(key)
    if (isinstance(result, bool) or not isinstance(result, (int, float))
            or not np.isfinite(result) or result <= 0):
        raise ValueError(f"{key} must be an original finite positive timestamp")
    return float(result)


def _identity(event, key):
    value = event.get(key)
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value):
        raise ValueError(f"Missing {key}")
    return str(value)


def _epoch(event):
    value = event.get("epoch")
    if type(value) is not int or value <= 0:
        raise ValueError("Chunk epoch must be an explicit positive integer")
    return value


def _anchor(event, index):
    return dict(
        anchor_id=_identity(event, "anchor_id"), capture_ts=_stamp(event, "capture_ts"),
        z_rl=_array(event.get("z_rl"), (Z_DIM,), "z_rl"),
        proprio=_array(event.get("proprio"), (PROPRIO_DIM,), "proprio"),
        ref_chunk=_actions(event.get("ref_chunk"), VLA_HORIZON, "ref_chunk"),
        index=index, epoch=event.get("epoch"),
        stop_confirmed=event.get("stop_confirmed") is True,
        stop_confirmed_ts=event.get("stop_confirmed_ts"),
    )


def read_episode(path: Path):
    path = Path(path)
    if not path.name.startswith("episode_") or path.suffix != ".jsonl":
        raise ValueError("Only atomically finalized episode_*.jsonl journals may be trained")
    with path.open() as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    if any(not isinstance(event, dict) for event in events):
        raise ValueError("Episode events must be JSON objects")
    return events


def finalized_episode_paths(path: Path):
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.rglob("episode_*.jsonl") if p.is_file() and not p.is_symlink())
    if path.name.startswith("episode_") and path.suffix == ".jsonl" and path.is_file() and not path.is_symlink():
        return [path]
    raise ValueError("Replay input must be a finalized episode file or directory")


def _boundary(kind, event):
    if kind in {"reset_requested", "reset_command_sent", "reset_started", "reset_progress",
                "planner_recovery_hold", "control_fault", "episode_pause", "chunk_cancelled",
                "chunk_aborted", "teleop_sent", "manual_observation"}:
        return True
    return kind == "handoff_requested" and event.get("owner") not in {"hold", "policy"}


def build_transitions(events: Iterable[dict], *, expected_contract: dict | None = None,
                      max_observation_age_sec: float = .5,
                      max_next_observation_gap_sec: float = 5.) -> tuple[list[dict], dict]:
    """Build real C10 TD links from a finalized autonomous episode.

    Required events are ``episode_start(format,contract)``,
    ``anchor(anchor_id,capture_ts,z_rl,proprio,ref_chunk[50,8])``,
    ``chunk_sent(decision_id,anchor_id,epoch,sent_ts,actions[10,8],source,critical)``,
    ``chunk_ack(decision_id,adopted_ts,first_row=0,total_rows=10)``,
    ``chunk_complete(decision_id,completed_rows=10,complete_ts)`` and
    ``episode_end(timestamp,success,done)``. A completion may name
    ``next_anchor_id``; otherwise the first fresh later anchor is selected.

    A terminal next anchor may be a final feature-only observation. Its
    reference is never claimed to have been executed. A terminal prefix of
    1..9 controller-confirmed rows can be retained only with a confirmed HOLD
    and fresh post-HOLD anchor. The unexecuted suffix is explicitly masked;
    a reflex/abort with no trustworthy next state cannot receive fake credit.
    """
    if (not np.isfinite([max_observation_age_sec, max_next_observation_gap_sec]).all()
            or not 0 < max_observation_age_sec <= 1.
            or not 0 < max_next_observation_gap_sec <= 30.):
        raise ValueError("Invalid replay freshness bounds")
    events = list(events)
    if any(not isinstance(event, dict) for event in events):
        raise ValueError("Episode events must be mappings")
    starts = [(i, e) for i, e in enumerate(events) if _kind(e) == "episode_start"]
    ends = [(i, e) for i, e in enumerate(events) if _kind(e) == "episode_end"]
    if starts and starts[0][1].get("format") != EPISODE_FORMAT:
        raise ValueError("Old residual replay is incompatible with full-action chunk RLT")
    if len(starts) != 1 or len(ends) != 1 or starts[0][0] >= ends[0][0]:
        raise ValueError("Replay requires exactly one finalized episode with a start and end")
    start_index, start = starts[0]
    end_index, end = ends[0]
    if start.get("format") != EPISODE_FORMAT:
        raise ValueError("Old residual replay is incompatible with full-action chunk RLT")
    contract = start.get("contract")
    if not isinstance(contract, dict) or not contract:
        raise ValueError("Episode must bind its VLA/token/action contract")
    if expected_contract is not None and contract != expected_contract:
        raise ValueError("Episode VLA/token/action contract mismatch")
    end_stamp = _stamp(end, "timestamp")
    if type(end.get("success")) is not bool or type(end.get("done")) is not bool:
        raise ValueError("Episode result requires explicit success/done booleans")
    if end["success"] and not end["done"]:
        raise ValueError("Success must be a terminal result")

    report = dict(anchors=0, sent_chunks=0, transitions=0, invalid_chunks=0,
                  partial_chunks=0, missing_next_anchor=0, excluded_noncritical=0,
                  crossed_decision_links=0, accepted_terminal_partial_chunks=0,
                  terminal_reward_attached=False,
                  positive_rewards=0, truncated=not end["done"], errors=[])
    anchors, sent, acknowledgements, completions = {}, [], {}, {}
    hold_acknowledgements = []
    sent_ids = set()
    barriers = []
    for index in range(start_index + 1, end_index):
        event = events[index]
        kind = _kind(event)
        if _boundary(kind, event):
            barriers.append(index)
        if kind == "handoff_acknowledged" and event.get("owner") == "hold":
            hold_acknowledgements.append((index, _stamp(event, "timestamp")))
        if kind == "anchor":
            anchor = _anchor(event, index)
            if anchor["anchor_id"] in anchors:
                raise ValueError("Duplicate anchor_id in episode")
            anchors[anchor["anchor_id"]] = anchor
        elif kind == "chunk_sent":
            identity = _identity(event, "decision_id")
            if identity in sent_ids:
                raise ValueError("Duplicate decision_id in episode")
            sent_ids.add(identity)
            sent.append((index, event))
        elif kind in {"chunk_ack", "chunk_complete"}:
            identity = _identity(event, "decision_id")
            target = acknowledgements if kind == "chunk_ack" else completions
            if identity in target:
                raise ValueError(f"Duplicate {kind} for decision_id")
            target[identity] = (index, event)
    report.update(anchors=len(anchors), sent_chunks=len(sent))
    transitions = []

    def reject(reason, identity, field="invalid_chunks"):
        report[field] += 1
        if len(report["errors"]) < 30:
            report["errors"].append(f"{identity}: {reason}")

    for sequence_index, (sent_index, command) in enumerate(sent):
        identity = _identity(command, "decision_id")
        try:
            anchor_id = _identity(command, "anchor_id")
            if anchor_id not in anchors:
                raise ValueError("Command has no matching observation anchor")
            current = anchors[anchor_id]
            sent_stamp = _stamp(command, "sent_ts")
            epoch = _epoch(command)
            source = command.get("source")
            if source not in SOURCES:
                raise ValueError("New autonomous RLT accepts BASE/RL sources only")
            if type(command.get("critical")) is not bool:
                raise ValueError("critical flag must be explicit")
            actions = _actions(command.get("actions", command.get("action_chunk")), CHUNK_LEN, "actions")
            if current["index"] >= sent_index or not 0 <= sent_stamp-current["capture_ts"] <= max_observation_age_sec:
                raise ValueError("Command observation was not fresh before dispatch")
            if current["epoch"] is not None and current["epoch"] != epoch:
                raise ValueError("Command epoch differs from its observation anchor")
            if identity not in acknowledgements or identity not in completions:
                reject("Missing adoption or completion acknowledgement", identity, "partial_chunks")
                continue
            ack_index, ack = acknowledgements[identity]
            complete_index, complete = completions[identity]
            adopted_stamp = _stamp(ack, "adopted_ts")
            complete_stamp = _stamp(complete, "complete_ts")
            if not sent_index < ack_index < complete_index or adopted_stamp < sent_stamp:
                raise ValueError("Completion/adoption did not follow command issuance")
            if (type(ack.get("first_row")) is not int or ack["first_row"] != 0
                    or type(ack.get("total_rows")) is not int or ack["total_rows"] != CHUNK_LEN):
                raise ValueError("Chunk adoption must start row zero and contain exactly ten steps")
            valid_steps = complete.get("completed_rows")
            if type(valid_steps) is not int or not 1 <= valid_steps <= CHUNK_LEN:
                reject("Completion requires 1..10 controller-confirmed rows", identity, "partial_chunks")
                continue
            partial = valid_steps < CHUNK_LEN
            if partial and not (
                sequence_index == len(sent)-1 and end["done"]
                and end.get("stop_confirmed") is True
                and complete.get("terminal_partial") is True
                and complete.get("stop_confirmed") is True
            ):
                reject("Partial rows require a final terminal label and confirmed stop", identity, "partial_chunks")
                continue
            if complete_stamp-adopted_stamp < valid_steps*ACTION_DT-.003:
                raise ValueError("Completion clock precedes its confirmed 15Hz action steps")
            if complete_stamp > end_stamp:
                raise ValueError("Completion occurs after the episode result")
            for event in [ack, complete]:
                if "epoch" in event and event["epoch"] != epoch:
                    raise ValueError("Adoption/completion epoch mismatch")
            next_sent_index = sent[sequence_index+1][0] if sequence_index+1 < len(sent) else end_index
            if complete_index >= next_sent_index:
                raise ValueError("A new chunk replaced this chunk before full completion")
            explicit_next = complete.get("next_anchor_id")
            candidates = ([anchors[str(explicit_next)]] if explicit_next is not None and str(explicit_next) in anchors
                          else [] if explicit_next is not None else sorted(anchors.values(), key=lambda a: a["index"]))
            next_anchor = next((a for a in candidates
                                if complete_index < a["index"] < next_sent_index
                                and complete_stamp <= a["capture_ts"] <= end_stamp
                                and a["capture_ts"]-complete_stamp <= max_next_observation_gap_sec), None)
            if next_anchor is None:
                reject("No fresh post-completion next observation/reference", identity, "missing_next_anchor")
                continue
            if partial:
                # Explicit evidence is required. A Python request to HOLD is
                # insufficient: the servo must have acknowledged it before
                # this next camera/state anchor was captured.
                hold_confirmed = any(
                    complete_index < index < next_anchor["index"]
                    and complete_stamp <= stamp <= next_anchor["capture_ts"]
                    for index, stamp in hold_acknowledgements)
                stamped_stop = next_anchor["stop_confirmed_ts"]
                if (next_anchor["stop_confirmed"] and not isinstance(stamped_stop, bool)
                        and isinstance(stamped_stop, (int, float)) and np.isfinite(stamped_stop)
                        and complete_stamp <= stamped_stop <= next_anchor["capture_ts"]):
                    hold_confirmed = True
                if not hold_confirmed:
                    raise ValueError("Terminal partial next anchor lacks an acknowledged HOLD")
                if any(complete_index < boundary < end_index for boundary in barriers):
                    raise ValueError("Terminal partial is followed by reset, fault or manual activity")
            if any(sent_index < boundary < next_anchor["index"] for boundary in barriers):
                raise ValueError("Reset, cancellation, fault or manual action interrupts the transition")
            if (next_anchor["epoch"] is not None and next_anchor["epoch"] != epoch
                    and sequence_index+1 < len(sent)):
                raise ValueError("Nonterminal next observation crosses ownership epochs")
            if sequence_index+1 < len(sent):
                following = sent[sequence_index+1][1]
                if str(following.get("anchor_id")) != next_anchor["anchor_id"]:
                    raise ValueError("Next command did not use the recorded fresh next observation")
                next_decision_id = _identity(following, "decision_id")
            else:
                next_decision_id = None
            if not command["critical"]:
                report["excluded_noncritical"] += 1
                continue
            reference = current["ref_chunk"][:CHUNK_LEN].copy()
            collection_phase = command.get("collection_phase", "warmup" if source == "BASE" else "online")
            if collection_phase not in {"warmup", "online", "evaluation"}:
                raise ValueError("Unknown collection phase")
            transitions.append(dict(
                decision_id=identity, next_decision_id=next_decision_id,
                anchor_id=anchor_id, next_anchor_id=next_anchor["anchor_id"],
                z_rl=current["z_rl"].copy(), proprio=current["proprio"].copy(),
                ref_chunk=reference, action_chunk=actions,
                bc_target_chunk=reference.copy(),
                source=source, source_chunk=np.full(CHUNK_LEN, SOURCES[source], np.int32),
                rewards=np.zeros(CHUNK_LEN, np.float32), done=False,
                valid_steps_mask=(np.arange(CHUNK_LEN) < valid_steps).astype(np.float32),
                valid_steps=valid_steps,
                next_z_rl=next_anchor["z_rl"].copy(), next_proprio=next_anchor["proprio"].copy(),
                next_ref_chunk=next_anchor["ref_chunk"][:CHUNK_LEN].copy(),
                capture_ts=current["capture_ts"], adopted_ts=adopted_stamp,
                complete_ts=complete_stamp, next_capture_ts=next_anchor["capture_ts"],
                duration_sec=valid_steps*ACTION_DT,
                elapsed_observation_sec=next_anchor["capture_ts"]-current["capture_ts"],
                epoch=epoch, actor_version=int(command.get("actor_version", 0)),
                collection_phase=collection_phase, truncated=False,
                terminal_partial=partial,
            ))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            reject(str(error), identity)

    # Only the final *issued* chunk can own a terminal label. In particular a
    # later partial/cancelled motion cannot donate its success to an older
    # completed action. Failure is a true zero-reward terminal, not an abort.
    if transitions:
        last = transitions[-1]
        final_sent = _identity(sent[-1][1], "decision_id") if sent else None
        no_tail_barrier = not any(
            index > completions[last["decision_id"]][0] for index in barriers)
        if end["done"] and last["decision_id"] == final_sent and no_tail_barrier:
            last["done"] = True
            last["rewards"][last["valid_steps"]-1] = float(end["success"])
            last["success"] = end["success"]
            report["terminal_reward_attached"] = True
            report["positive_rewards"] = int(end["success"])
            report["accepted_terminal_partial_chunks"] = int(last["terminal_partial"])
        elif not end["done"]:
            last["truncated"] = True
    report["transitions"] = len(transitions)
    report["crossed_decision_links"] = sum(
        t["next_decision_id"] is not None and t["next_decision_id"] != t["decision_id"]
        for t in transitions)
    return transitions, report


def stack_batch(transitions):
    transitions = list(transitions)
    if not transitions:
        raise ValueError("No complete chunk transitions to train")
    result = {}
    for key in TRAIN_FIELDS:
        result[key] = np.stack([t[key] for t in transitions])
    return result
