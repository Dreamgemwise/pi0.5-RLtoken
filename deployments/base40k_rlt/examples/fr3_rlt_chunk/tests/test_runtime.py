from copy import deepcopy

import pytest

from examples.fr3_rlt_chunk.runtime import CHUNK, DT, ChunkCycle


def _status(*, completion="running", rows=0, adopted=100.02):
    return {
        "action_id": 42, "first_row": 0, "total_rows": CHUNK,
        "completed_rows": rows,
        "rlt_control": {
            "chunk_clock": "adoption", "adoption_ts_unix": adopted,
            "chunk_completion": completion,
            "completion_ts_unix": adopted + (CHUNK if completion == "horizon_consumed" else rows) * DT,
        },
    }


def _pending():
    cycle = ChunkCycle()
    cycle.submitted(42, 100.01)
    return cycle


def test_full_horizon_acknowledges_once_and_releases_next_capture():
    cycle = _pending()
    assert not cycle.can_request()
    ack = cycle.observe(_status())
    assert [e["event"] for e in ack] == ["chunk_ack"]
    assert ack[0]["first_row"] == 0 and ack[0]["total_rows"] == 10
    assert cycle.observe(_status(rows=4)) == []
    with pytest.raises(RuntimeError, match="unfinished"):
        cycle.submitted(43, 100.3)
    complete = _status(completion="horizon_consumed", rows=10)
    assert [e["event"] for e in cycle.observe(complete)] == ["chunk_complete"]
    assert cycle.pending_id is None and cycle.can_request()
    assert cycle.completed_at == complete["rlt_control"]["completion_ts_unix"]
    assert cycle.observe(complete) == []
    assert not cycle.accept_anchor(cycle.completed_at - .001, cycle.generation, now=101.)
    assert cycle.accept_anchor(cycle.completed_at, cycle.generation, now=101.)


def test_completion_first_packet_retains_ack_then_complete():
    events = _pending().observe(_status(completion="horizon_consumed", rows=10))
    assert [e["event"] for e in events] == ["chunk_ack", "chunk_complete"]


@pytest.mark.parametrize("first_row", [None, 1, 3, False, "0"])
def test_missing_or_nonzero_prefix_cannot_masquerade_as_full_chunk(first_row):
    status = _status()
    if first_row is None:
        status.pop("first_row")
    else:
        status["first_row"] = first_row
    cycle = _pending()
    with pytest.raises(RuntimeError, match="first_row zero"):
        cycle.observe(status)
    assert cycle.pending_id == 42 and not cycle.acknowledged


@pytest.mark.parametrize("adopted", [float("nan"), float("inf"), -float("inf"), True, "100.02", None, 0., 99.])
def test_adoption_clock_must_be_finite_original_numeric_timestamp(adopted):
    status = _status()
    status["rlt_control"]["adoption_ts_unix"] = adopted
    cycle = _pending()
    with pytest.raises(RuntimeError, match="finite real adoption"):
        cycle.observe(status)
    assert cycle.pending_id == 42 and not cycle.acknowledged


@pytest.mark.parametrize("completion", ["horizon_consumed", "interrupted"])
@pytest.mark.parametrize("stamp", [float("nan"), float("inf"), -float("inf"), True, "101", None, 100.])
def test_terminal_clock_rejects_nonfinite_or_pre_adoption_without_mutation(completion, stamp):
    status = _status(completion=completion, rows=10 if completion == "horizon_consumed" else 4)
    status["rlt_control"]["completion_ts_unix"] = stamp
    cycle = _pending()
    with pytest.raises(RuntimeError, match="finite clock after adoption"):
        cycle.observe(status)
    assert cycle.pending_id == 42 and not cycle.acknowledged and cycle.completed_at == 0.


@pytest.mark.parametrize("acked", [False, True])
def test_interruption_releases_pending_without_false_completion(acked):
    cycle = _pending()
    cycle.completed_at = 99.
    if acked:
        cycle.observe(_status())
    interrupted = _status(completion="interrupted", rows=4)
    events = cycle.observe(interrupted)
    assert [e["event"] for e in events] == (["chunk_interrupted"] if acked else ["chunk_ack", "chunk_interrupted"])
    assert events[-1] == {
        "event": "chunk_interrupted", "decision_id": 42, "completed_rows": 4,
        "interrupted_ts": interrupted["rlt_control"]["completion_ts_unix"],
    }
    assert cycle.pending_id is None and cycle.completed_at == 99.
    assert not any(e["event"] == "chunk_complete" for e in events)
    assert cycle.observe(interrupted) == []


@pytest.mark.parametrize("rows,elapsed", [(9, CHUNK * DT), (10, .2)])
def test_completion_requires_ten_rows_and_elapsed_horizon(rows, elapsed):
    status = _status(completion="horizon_consumed", rows=rows)
    status["rlt_control"]["completion_ts_unix"] = 100.02 + elapsed
    with pytest.raises(RuntimeError, match="all ten elapsed rows"):
        _pending().observe(status)


def test_late_or_changed_identity_cannot_complete_current_chunk():
    cycle = _pending()
    other = _status(completion="horizon_consumed", rows=10)
    other["action_id"] = 41
    assert cycle.observe(other) == [] and cycle.pending_id == 42
    cycle.observe(_status())
    moved_clock = deepcopy(_status(rows=2))
    moved_clock["rlt_control"]["adoption_ts_unix"] += .01
    with pytest.raises(RuntimeError, match="changed an adopted"):
        cycle.observe(moved_clock)


def test_cancel_invalidates_inflight_generation_without_fabricated_completion():
    cycle = _pending()
    generation = cycle.generation
    cycle.anchor_inflight = True
    cycle.cancel()
    assert cycle.pending_id is None and not cycle.anchor_inflight and cycle.completed_at == 0.
    assert not cycle.accept_anchor(101., generation, now=101.1)
    assert cycle.accept_anchor(101., cycle.generation, now=101.1)
