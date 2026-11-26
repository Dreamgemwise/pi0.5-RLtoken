from copy import deepcopy

import numpy as np
import pytest

from examples.fr3_rlt_chunk.replay import build_transitions, stack_batch, read_episode, finalized_episode_paths


def _episode(*, second=False, terminal=True):
    z=np.ones(2048,np.float32); p=np.zeros(30,np.float32)
    ref=np.tile(np.array([.5,.15,.2,0,0,0,1,.2],np.float32),(50,1)); action=ref[:10].copy()
    events=[{"event":"episode_start","format":"fr3_base40k_chunk_rlt_episode_v1","contract":{"id":"c"}}]
    events += [{"event":"anchor","anchor_id":"a0","capture_ts":100.,"z_rl":z,"proprio":p,"ref_chunk":ref,"epoch":1},
      {"event":"chunk_sent","decision_id":1,"anchor_id":"a0","epoch":1,"sent_ts":100.01,"actions":action,"source":"BASE","critical":True},
      {"event":"chunk_ack","decision_id":1,"adopted_ts":100.02,"first_row":0,"total_rows":10,"epoch":1},
      {"event":"chunk_complete","decision_id":1,"completed_rows":10,"complete_ts":100.02+10/15,"epoch":1}]
    events += [{"event":"anchor","anchor_id":"a1","capture_ts":101.,"z_rl":z*2,"proprio":p,"ref_chunk":ref,"epoch":1}]
    if second:
        events += [{"event":"chunk_sent","decision_id":2,"anchor_id":"a1","epoch":1,"sent_ts":101.01,"actions":action,"source":"RL","critical":True},
          {"event":"chunk_ack","decision_id":2,"adopted_ts":101.02,"first_row":0,"total_rows":10,"epoch":1},
          {"event":"chunk_complete","decision_id":2,"completed_rows":10,"complete_ts":101.02+10/15,"epoch":1},
          {"event":"anchor","anchor_id":"a2","capture_ts":102.,"z_rl":z*3,"proprio":p,"ref_chunk":ref,"epoch":1}]
    events += [{"event":"episode_end","timestamp":102.1 if second else 101.1,"success":True,"done":terminal}]
    return events


def test_cross_chunk_next_anchor_and_terminal_reward():
    transitions, report = build_transitions(_episode(second=True), expected_contract={"id":"c"})
    assert len(transitions)==2 and report["crossed_decision_links"]==1
    assert transitions[-1]["done"] and transitions[-1]["rewards"][-1]==1
    assert not np.array_equal(transitions[0]["next_z_rl"], transitions[0]["z_rl"])
    np.testing.assert_array_equal(transitions[0]["next_z_rl"], transitions[1]["z_rl"])
    assert transitions[0]["next_decision_id"] == "2"
    assert transitions[0]["valid_steps"] == 10
    np.testing.assert_array_equal(transitions[0]["valid_steps_mask"], np.ones(10))


def test_partial_chunk_cannot_receive_fake_credit():
    events=_episode(); events[4]["completed_rows"]=7
    transitions,report=build_transitions(events,expected_contract={"id":"c"})
    assert not transitions and report["partial_chunks"]==1 and not report["terminal_reward_attached"]


def test_old_residual_episode_rejected():
    with pytest.raises(ValueError,match="Old residual"):
        build_transitions([{"event":"episode_start","format":"fr3_base40k_h50_xyz_rlt_v1","contract":{}}])


def _terminal_partial(rows=4):
    events = _episode()
    completion = events[4]
    completion.update(completed_rows=rows, complete_ts=100.02+rows/15,
                      terminal_partial=True, interrupted=True, stop_confirmed=True)
    events[5].update(stop_confirmed=True, stop_confirmed_ts=completion["complete_ts"]+.1, epoch=2)
    events[-1]["stop_confirmed"] = True
    return events


def test_terminal_partial_keeps_only_real_prefix_and_reward_last_real_step():
    events = _terminal_partial(4)
    transitions, report = build_transitions(events, expected_contract={"id":"c"})
    assert len(transitions) == 1 and report["accepted_terminal_partial_chunks"] == 1
    transition = transitions[0]
    assert transition["done"] and transition["terminal_partial"]
    assert transition["valid_steps"] == 4
    assert transition["duration_sec"] == 4/15
    np.testing.assert_array_equal(transition["valid_steps_mask"], [1,1,1,1,0,0,0,0,0,0])
    np.testing.assert_array_equal(transition["rewards"], [0,0,0,1,0,0,0,0,0,0])
    batch = stack_batch(transitions)
    assert batch["valid_steps_mask"].shape == (1, 10)
    np.testing.assert_array_equal(batch["valid_steps"], [4])


def test_hold_ack_event_is_alternative_terminal_stop_evidence():
    events = _terminal_partial(7)
    for key in ["stop_confirmed", "stop_confirmed_ts"]: events[5].pop(key)
    events.insert(5, {"event":"handoff_acknowledged", "owner":"hold", "epoch":2,
                      "timestamp":100.02+7/15+.1})
    transitions, report = build_transitions(events)
    assert len(transitions) == 1 and report["terminal_reward_attached"]


@pytest.mark.parametrize("variant", ["not_terminal", "not_last", "no_complete_stop", "no_end_stop", "no_actual_hold", "zero_rows", "negative_rows", "later_reset", "later_teleop"])
def test_partial_without_terminal_evidence_cannot_receive_credit(variant):
    events = _terminal_partial()
    if variant == "not_terminal": events[-1].update(done=False,success=False)
    elif variant == "not_last":
        events.insert(-1,{"event":"chunk_sent","decision_id":2,"anchor_id":"a1","epoch":2,
                          "sent_ts":101.01,"actions":events[2]["actions"],"source":"RL","critical":True})
    elif variant == "no_complete_stop": events[4]["stop_confirmed"] = False
    elif variant == "no_end_stop": events[-1]["stop_confirmed"] = False
    elif variant == "no_actual_hold":
        events[5].pop("stop_confirmed"); events[5].pop("stop_confirmed_ts")
    elif variant == "zero_rows": events[4]["completed_rows"] = 0
    elif variant == "negative_rows": events[4]["completed_rows"] = -1
    elif variant == "later_reset": events.insert(-1, {"event":"reset_requested"})
    elif variant == "later_teleop": events.insert(-1, {"event":"teleop_sent"})
    transitions, report = build_transitions(events)
    assert not transitions
    assert not report["terminal_reward_attached"]


def test_failure_is_zero_reward_terminal_and_abort_is_truncated():
    events = _episode()
    events[-1]["success"] = False
    transitions, report = build_transitions(events)
    assert transitions[0]["done"] and not transitions[0]["rewards"].any()
    assert report["terminal_reward_attached"] and report["positive_rewards"] == 0
    events[-1]["done"] = False
    transitions, report = build_transitions(events)
    assert not transitions[0]["done"] and transitions[0]["truncated"]
    assert not report["terminal_reward_attached"]


@pytest.mark.parametrize("variant", ["missing_ack", "missing_completion", "stale_current", "stale_next", "wrong_clock", "early_completion", "wrong_epoch", "reset", "manual", "noncritical"])
def test_rejects_untrusted_or_ineligible_chunks(variant):
    events = _episode()
    if variant == "missing_ack": events.pop(3)
    elif variant == "missing_completion": events.pop(4)
    elif variant == "stale_current": events[2]["sent_ts"] = 100.6
    elif variant == "stale_next":
        events[5]["capture_ts"] = 110.; events[-1]["timestamp"] = 111.
    elif variant == "wrong_clock": events[3]["first_row"] = 2
    elif variant == "early_completion": events[4]["complete_ts"] = 100.2
    elif variant == "wrong_epoch": events[3]["epoch"] = 2
    elif variant == "reset": events.insert(5,{"event":"reset_requested"})
    elif variant == "manual": events[2]["source"] = "HUMAN"
    elif variant == "noncritical": events[2]["critical"] = False
    transitions, report = build_transitions(events)
    assert not transitions and not report["terminal_reward_attached"]


def test_contract_and_duplicate_identifiers_are_not_silently_accepted():
    with pytest.raises(ValueError, match="contract mismatch"):
        build_transitions(_episode(), expected_contract={"id":"another"})
    events = _episode(); events.insert(3,deepcopy(events[2]))
    with pytest.raises(ValueError, match="Duplicate decision_id"):
        build_transitions(events)


def test_reset_after_final_completion_cannot_receive_success_credit():
    events = _episode(); events.insert(-1,{"event":"reset_requested"})
    transitions, report = build_transitions(events)
    assert len(transitions) == 1 and not transitions[0]["done"]
    assert not report["terminal_reward_attached"]


def test_finalized_journal_selection_skips_pending_and_symlinks(tmp_path):
    import json
    def plain(value):
        if isinstance(value, np.ndarray): return value.tolist()
        raise TypeError(type(value))
    complete = tmp_path/"episode_0001.jsonl"
    complete.write_text("\n".join(json.dumps(e, default=plain) for e in _episode())+"\n")
    (tmp_path/"episode_0002.pending").write_text("{}\n")
    (tmp_path/"episode_0003.jsonl").symlink_to(complete)
    assert finalized_episode_paths(tmp_path) == [complete]
    assert len(read_episode(complete)) == 7
    with pytest.raises(ValueError, match="finalized"):
        read_episode(tmp_path/"episode_0002.pending")
