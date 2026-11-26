"""Synchronous arm completion tests; no cameras, sockets or robot connection."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "fr3_realtime"))
import synchronous_execution as sync


def state(stamp=100.0, *, action_id=88, rows=16, total=16, active=False,
          speed=0.0, error=0.0, control_error=False):
    return SimpleNamespace(
        capture_ts=stamp,
        joint_position=np.full(7, error),
        execution_status={
            "action_id": action_id, "action_seq": 3,
            "completed_rows": rows, "total_rows": total,
            "trajectory_active": active, "control_error": control_error,
            "commanded_joint_position": [0.0] * 7,
            "joint_velocity": [speed] * 7,
        },
    )


def tracker(**overrides):
    arguments = dict(action_id=88, total_rows=16, timeout=2.0, state_timeout=0.25,
                     position_tolerance=0.01, velocity_tolerance=0.02,
                     settle_time=0.1, start_time=0.0)
    arguments.update(overrides)
    return sync.ExecutionCompletionTracker(**arguments)


def observe(subject, sample, elapsed):
    return subject.observe(sample, wall_time=100.0 + elapsed, monotonic_time=elapsed)


def test_consuming_rows_is_not_physical_settling():
    subject = tracker()
    assert not observe(subject, state(rows=15, active=True), 0.0)
    assert not observe(subject, state(100.1, speed=0.1), 0.1)
    assert not observe(subject, state(100.2, error=0.03), 0.2)
    assert not observe(subject, state(100.3), 0.3)
    assert not observe(subject, state(100.35), 0.35)
    assert observe(subject, state(100.4), 0.4)


def test_settling_resets_if_robot_moves_again():
    subject = tracker()
    assert not observe(subject, state(), 0.0)
    assert not observe(subject, state(100.07, speed=0.03), 0.07)
    assert not observe(subject, state(100.1), 0.1)
    assert not observe(subject, state(100.15), 0.15)
    assert observe(subject, state(100.2), 0.2)


def test_cached_state_cannot_complete_and_eventually_is_stale():
    subject = tracker()
    cached = state()
    assert not observe(subject, cached, 0.0)
    assert not observe(subject, cached, 0.1)
    assert not observe(subject, cached, 0.2)
    with pytest.raises(TimeoutError, match="state stale"):
        observe(subject, cached, 0.3)


def test_old_action_is_allowed_before_ack_but_never_completes_new_action():
    subject = tracker()
    assert not observe(subject, state(action_id=44), 0.0)
    assert not observe(subject, state(100.11, action_id=44), 0.11)
    assert not observe(subject, state(100.12), 0.12)
    assert observe(subject, state(100.22), 0.22)


def test_replacement_after_ack_is_an_error():
    subject = tracker()
    assert not observe(subject, state(rows=1, active=True), 0.0)
    with pytest.raises(RuntimeError, match="was replaced"):
        observe(subject, state(100.01, action_id=89), 0.01)


def test_legacy_server_requires_rebuild_before_waiting():
    sample = state()
    del sample.execution_status
    with pytest.raises(RuntimeError, match="rebuild and restart"):
        observe(tracker(), sample, 0.0)


def test_reflex_or_control_error_is_not_completion():
    with pytest.raises(RuntimeError, match="Robot control error"):
        observe(tracker(), state(control_error=True), 0.0)


@pytest.mark.parametrize("change", [
    {"completed_rows": 17},
    {"total_rows": 15, "completed_rows": 15},
    {"joint_velocity": [float("nan")] * 7},
    {"commanded_joint_position": [0.0] * 6},
    {"trajectory_active": "false"},
    {"action_id": True},
])
def test_invalid_feedback_fails_closed(change):
    sample = state()
    sample.execution_status.update(change)
    with pytest.raises(RuntimeError):
        observe(tracker(), sample, 0.0)


def test_missing_status_field_is_an_error():
    sample = state()
    del sample.execution_status["control_error"]
    with pytest.raises(RuntimeError, match="Incomplete"):
        observe(tracker(), sample, 0.0)


def test_feedback_clock_jump_cannot_fake_settling_time():
    subject = tracker(state_timeout=1.0)
    assert not observe(subject, state(), 0.0)
    assert not subject.observe(state(100.2), wall_time=100.2, monotonic_time=0.01)
    assert subject.observe(state(100.3), wall_time=100.3, monotonic_time=0.11)


def test_robot_timestamp_regression_is_an_error():
    subject = tracker()
    assert not observe(subject, state(100.02), 0.02)
    with pytest.raises(RuntimeError, match="timestamp moved backwards"):
        observe(subject, state(100.01), 0.03)


class FakeEvent:
    def __init__(self, clock):
        self.clock = clock
        self.cancelled = False

    def is_set(self):
        return self.cancelled

    def wait(self, timeout):
        self.clock.elapsed += timeout
        return self.cancelled


def wait_arguments(event, **overrides):
    arguments = dict(action_id=88, total_rows=16, timeout=1.0, state_timeout=0.25,
                     position_tolerance=0.01, velocity_tolerance=0.02,
                     settle_time=0.02, quit_event=event)
    arguments.update(overrides)
    return arguments


def test_wait_returns_advancing_feedback_without_real_sleep(monkeypatch):
    clock = SimpleNamespace(elapsed=0.0)
    monkeypatch.setattr(sync.time, "monotonic", lambda: clock.elapsed)
    monkeypatch.setattr(sync.time, "time", lambda: 100.0 + clock.elapsed)
    subscriber = SimpleNamespace(latest=lambda: state(100.0 + clock.elapsed))
    result = sync.wait_for_execution(subscriber, **wait_arguments(FakeEvent(clock)))
    assert result.execution_status["action_id"] == 88
    assert clock.elapsed == pytest.approx(0.02)


def test_timeout_uses_monotonic_clock_even_if_wall_clock_does_not_move(monkeypatch):
    clock = SimpleNamespace(elapsed=0.0)
    monkeypatch.setattr(sync.time, "monotonic", lambda: clock.elapsed)
    monkeypatch.setattr(sync.time, "time", lambda: 100.0)
    subscriber = SimpleNamespace(latest=lambda: state(rows=7, active=True))
    with pytest.raises(TimeoutError, match=r"rows=7/16.*max_q_error"):
        sync.wait_for_execution(subscriber, **wait_arguments(FakeEvent(clock), timeout=0.03))
    assert clock.elapsed == pytest.approx(0.03)


def test_poll_callback_can_cancel_without_waiting_or_reading_hardware():
    event = FakeEvent(SimpleNamespace(elapsed=0.0))

    def cancel():
        event.cancelled = True

    def no_read():
        raise AssertionError("Cancellation must be checked before reading a state")

    with pytest.raises(InterruptedError):
        sync.wait_for_execution(SimpleNamespace(latest=no_read),
                                **wait_arguments(event), on_poll=cancel)


@pytest.mark.parametrize("static_error", [0.014967, 0.022164])
def test_logged_joint4_static_error_can_settle_without_claiming_target_reached(static_error):
    settled = tracker(completion_mode="settled")
    reached = tracker(completion_mode="reached")

    def sample(elapsed):
        result = state(100.0 + elapsed, speed=0.001)
        result.joint_position[3] = static_error
        return result

    for elapsed in (0.0, 0.05):
        assert not observe(settled, sample(elapsed), elapsed)
        assert not observe(reached, sample(elapsed), elapsed)
    assert observe(settled, sample(0.1), 0.1)
    assert not observe(reached, sample(0.1), 0.1)
    assert "completion_mode=reached" in reached.last_detail
    assert f"max_q_error={static_error:g}rad" in reached.last_detail
    assert "max_tracking_error=0.03rad" in reached.last_detail


@pytest.mark.parametrize("completion_mode", ["settled", "reached"])
def test_tracking_guard_cannot_be_bypassed_by_relaxed_position_tolerance(completion_mode):
    subject = tracker(completion_mode=completion_mode, position_tolerance=0.1)
    for elapsed in (0.0, 0.05, 0.1, 0.2):
        assert not observe(subject, state(100.0 + elapsed, error=0.03001), elapsed)
    # A transient excess error resets the window instead of aborting the run.
    assert not observe(subject, state(100.21, error=0.02), 0.21)
    assert not observe(subject, state(100.26, error=0.02), 0.26)
    assert observe(subject, state(100.31, error=0.02), 0.31)


@pytest.mark.parametrize("completion_mode", ["settled", "reached"])
def test_tracking_guard_resets_existing_stability_window(completion_mode):
    subject = tracker(completion_mode=completion_mode)
    assert not observe(subject, state(), 0.0)
    assert not observe(subject, state(100.05, error=0.04), 0.05)
    assert not observe(subject, state(100.1), 0.1)
    assert not observe(subject, state(100.15), 0.15)
    assert observe(subject, state(100.2), 0.2)


@pytest.mark.parametrize("completion_mode", ["settled", "reached"])
@pytest.mark.parametrize("moving", ["actual", "commanded", "both"])
def test_low_velocity_or_zero_tracking_error_does_not_hide_slow_drift(completion_mode, moving):
    subject = tracker(completion_mode=completion_mode)

    def sample(elapsed):
        # Each 30 ms increment is below stability_tolerance; the fixed-window
        # anchor must catch their cumulative motion before the 100 ms dwell.
        amount = min(elapsed, 0.12) * 0.01
        result = state(100.0 + elapsed, speed=0.01 if elapsed <= 0.12 else 0.0)
        if moving in {"actual", "both"}:
            result.joint_position[3] = amount
        if moving in {"commanded", "both"}:
            result.execution_status["commanded_joint_position"][3] = amount
        return result

    for elapsed in (0.0, 0.03, 0.06, 0.09, 0.12):
        assert not observe(subject, sample(elapsed), elapsed)
    assert not observe(subject, sample(0.17), 0.17)
    assert observe(subject, sample(0.22), 0.22)


@pytest.mark.parametrize("overrides", [
    {"completion_mode": "timer"},
    {"max_tracking_error": 0.0},
    {"max_tracking_error": float("nan")},
    {"stability_tolerance": -0.01},
])
def test_invalid_completion_options_are_rejected(overrides):
    with pytest.raises(ValueError):
        tracker(**overrides)


def test_wait_for_execution_passes_settled_options_to_tracker(monkeypatch):
    clock = SimpleNamespace(elapsed=0.0)
    monkeypatch.setattr(sync.time, "monotonic", lambda: clock.elapsed)
    monkeypatch.setattr(sync.time, "time", lambda: 100.0 + clock.elapsed)
    subscriber = SimpleNamespace(latest=lambda: state(100.0 + clock.elapsed, error=0.022164))
    result = sync.wait_for_execution(
        subscriber, **wait_arguments(FakeEvent(clock)), completion_mode="settled",
        max_tracking_error=0.03, stability_tolerance=0.0005,
    )
    assert result.joint_position[3] == pytest.approx(0.022164)
    assert clock.elapsed == pytest.approx(0.02)


@pytest.mark.parametrize("error", [0.0325704, 0.2])
def test_consumed_returns_immediately_after_six_rows_without_settling(error):
    subject = tracker(total_rows=6, completion_mode="consumed", settle_time=10.0)
    assert not observe(subject, state(rows=5, total=6, active=True, speed=0.4, error=error), 0.0)
    assert not observe(subject, state(100.01, rows=6, total=6, active=True, speed=0.4, error=error), 0.01)
    # The first matching inactive 6/6 sample completes even with large finite
    # residuals and high speed; the 10-second dwell is intentionally unused.
    assert observe(subject, state(100.02, rows=6, total=6, speed=0.4, error=error), 0.02)


def test_consumed_only_accepts_matching_chunk_and_detects_replacement():
    subject = tracker(total_rows=6, completion_mode="consumed")
    assert not observe(subject, state(action_id=77, rows=6, total=6), 0.0)
    assert not observe(subject, state(100.01, rows=5, total=6, active=True), 0.01)
    with pytest.raises(RuntimeError, match="was replaced"):
        observe(subject, state(100.02, action_id=77, rows=6, total=6), 0.02)


def test_consumed_rejects_stale_completed_feedback():
    with pytest.raises(TimeoutError, match="state stale"):
        observe(tracker(total_rows=6, completion_mode="consumed"), state(rows=6, total=6), 0.3)


def test_consumed_rejects_control_error_even_when_all_rows_consumed():
    with pytest.raises(RuntimeError, match="Robot control error"):
        observe(tracker(total_rows=6, completion_mode="consumed"),
                state(rows=6, total=6, control_error=True), 0.0)


def test_consumed_preserves_monotonic_timeout_before_completion():
    subject = tracker(total_rows=6, completion_mode="consumed", timeout=0.1)
    assert not observe(subject, state(rows=5, total=6, active=True), 0.0)
    with pytest.raises(TimeoutError, match="Timed out waiting"):
        observe(subject, state(100.1, rows=5, total=6, active=True), 0.1)


def test_wait_consumed_returns_first_completed_sample_without_sleep(monkeypatch):
    clock = SimpleNamespace(elapsed=0.0)
    monkeypatch.setattr(sync.time, "monotonic", lambda: clock.elapsed)
    monkeypatch.setattr(sync.time, "time", lambda: 100.0)
    subscriber = SimpleNamespace(latest=lambda: state(rows=6, total=6, speed=0.4, error=0.2))
    result = sync.wait_for_execution(
        subscriber, **wait_arguments(FakeEvent(clock), total_rows=6), completion_mode="consumed",
    )
    assert result.execution_status["completed_rows"] == 6
    assert clock.elapsed == 0.0
