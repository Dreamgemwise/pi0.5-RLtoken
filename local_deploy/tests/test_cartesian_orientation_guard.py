"""Rotation-quality checks on trajectories, without hardware or GPU IO."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/fr3_realtime"))
from cartesian_action_plan import normalize_cartesian_actions
from cartesian_orientation import (
    OrientationLimits,
    OrientationValidationError,
    flange_quaternion_from_state,
    normalize_quaternions,
    validate_orientation_plan,
)

CONTRACT = {
    "xyz_min_m": np.array([.3, 0., .1]),
    "xyz_max_m": np.array([.6, .3, .5]),
    "workspace_margin_m": .05,
}


def actions_for_z_angles(degrees):
    degrees = np.asarray(degrees, dtype=np.float64)
    result = np.repeat(np.array([[.45, .1, .3, 0., 0., 0., 1., .75]]), len(degrees), axis=0)
    result[:, 3:7] = Rotation.from_euler("z", degrees[:, None], degrees=True).as_quat()
    return result


@pytest.mark.parametrize("scale", [.25, 3.])
def test_finite_scaled_quaternions_preserve_rotation_and_other_columns(scale):
    actions = actions_for_z_angles(np.linspace(20., 24., 50))
    actions[:, 3:7] *= scale
    saved = actions.copy()
    normalized, info = normalize_cartesian_actions(actions, CONTRACT)
    np.testing.assert_array_equal(actions, saved)
    np.testing.assert_allclose(np.linalg.norm(normalized[:, 3:7], axis=1), 1., atol=1e-7)
    expected = Rotation.from_euler("z", np.linspace(20., 24., 50)[:, None], degrees=True)
    difference = (Rotation.from_quat(normalized[:, 3:7]).inv() * expected).magnitude()
    assert np.max(difference) < 1e-6
    np.testing.assert_array_equal(normalized[:, :3], actions[:, :3].astype(np.float32))
    np.testing.assert_array_equal(normalized[:, 7], actions[:, 7].astype(np.float32))
    assert info["raw_quaternion_norm_min"] == pytest.approx(scale)
    assert info["raw_quaternion_norm_max"] == pytest.approx(scale)


def test_quaternion_sign_changes_are_equivalent_rotations_not_large_jumps():
    actions = actions_for_z_angles(np.linspace(179., 181., 50))
    actions[1::2, 3:7] *= -1
    actions[:, 3:7] *= .25
    normalized, _ = normalize_cartesian_actions(actions, CONTRACT)
    assert np.min(np.sum(normalized[:-1, 3:7] * normalized[1:, 3:7], axis=1)) > .99
    target = Rotation.from_euler("z", np.linspace(179., 181., 50)[:, None], degrees=True)
    assert np.max((Rotation.from_quat(normalized[:, 3:7]).inv() * target).magnitude()) < 1e-6


@pytest.mark.parametrize("invalid", [0., 1e-15, np.nan, np.inf])
def test_zero_near_zero_and_nonfinite_quaternions_are_rejected(invalid):
    actions = actions_for_z_angles(np.zeros(50))
    actions[17, 3:7] = [0., 0., 0., invalid]
    with pytest.raises(ValueError):
        normalize_cartesian_actions(actions, CONTRACT)


def z_quaternion(degrees):
    return Rotation.from_euler("z", degrees, degrees=True).as_quat()


def check(actions, **changes):
    return validate_orientation_plan(actions,
        **{"reference_quaternion": z_quaternion(0.), "capture_ts": 100., "now_ts": 100.1, **changes})


def test_stable_normalization_of_large_finite_components():
    expected = z_quaternion(37.)
    normalized, norms = normalize_quaternions(expected * 1e200)
    assert np.isfinite(normalized).all()
    assert norms == pytest.approx(1e200)
    assert (Rotation.from_quat(normalized).inv() * Rotation.from_quat(expected)).magnitude() < 1e-12


def test_flange_reference_removes_nonidentity_tool_rotation():
    from types import SimpleNamespace

    flange = Rotation.from_euler("xyz", [175., -4., 11.], degrees=True)
    tool_rotation = Rotation.from_euler("z", 45., degrees=True)
    tool = np.eye(4)
    tool[:3, :3] = tool_rotation.as_matrix()
    tool[2, 3] = .1034
    ee = flange * tool_rotation
    state = SimpleNamespace(eef_quat_xyzw=ee.as_quat(), execution_status={
        "F_T_EE": tool.reshape(-1, order="F").tolist()})
    recovered = flange_quaternion_from_state(state)
    assert (Rotation.from_quat(recovered).inv() * flange).magnitude() < 1e-12
    # A mistaken EE-as-flange reference would disagree by 45 degrees.
    assert np.degrees((Rotation.from_quat(recovered).inv() * ee).magnitude()) == pytest.approx(45.)


def test_flange_reference_requires_tool_feedback_instead_of_identity_fallback():
    from types import SimpleNamespace

    state = SimpleNamespace(eef_quat_xyzw=z_quaternion(0.), execution_status={})
    with pytest.raises(ValueError, match="F_T_EE"):
        flange_quaternion_from_state(state)


def test_flange_reference_rejects_nonrigid_tool_feedback():
    from types import SimpleNamespace

    tool = np.eye(4)
    tool[0, 0] = 1.1
    state = SimpleNamespace(eef_quat_xyzw=z_quaternion(0.), execution_status={
        "F_T_EE": tool.reshape(-1, order="F").tolist()})
    with pytest.raises(ValueError, match="rigid F_T_EE"):
        flange_quaternion_from_state(state)


def test_raw_small_scale_same_physical_rotation_passes_geometry_after_normalization():
    actions = actions_for_z_angles(np.linspace(1., 3., 50))
    actions[:, 3:7] *= .25
    normalized, _ = normalize_cartesian_actions(actions, CONTRACT)
    result = check(normalized)
    assert result["accepted"] is True
    assert 1. < result["start_angle_deg"] < 3.


def test_sign_flip_and_crossing_180_degrees_are_not_rotation_discontinuities():
    actions = actions_for_z_angles(np.linspace(179., 181., 50))
    actions[1::2, 3:7] *= -1
    result = check(actions, reference_quaternion=z_quaternion(179.))
    assert result["accepted"] is True
    assert result["max_step_angle_deg"] == pytest.approx(2 / 49, abs=1e-8)


@pytest.mark.parametrize("degrees", [12., 180.])
def test_first_unexpired_target_too_far_from_actual_orientation_is_rejected(degrees):
    with pytest.raises(OrientationValidationError, match="orientation start") as exc:
        check(actions_for_z_angles(np.full(50, degrees)))
    assert exc.value.metrics["start_angle_deg"] == pytest.approx(degrees)
    assert exc.value.metrics["accepted"] is False
    assert exc.value.metrics["limits"]["max_start_angle_deg"] == 5.


@pytest.mark.parametrize("jump", [8., 180.])
def test_adjacent_unexpired_rotation_jump_rejects_complete_plan(jump):
    degrees = np.zeros(50)
    degrees[6:] = jump
    with pytest.raises(OrientationValidationError, match="orientation step") as exc:
        check(actions_for_z_angles(degrees))
    result = exc.value.metrics
    assert result["max_step_angle_deg"] == pytest.approx(jump)
    assert result["max_step_from_row"] == 5
    assert result["max_step_to_row"] == 6
    assert result["accepted"] is False


def test_expired_prefix_rotation_does_not_poison_valid_suffix():
    degrees = np.zeros(50)
    degrees[:2] = [170., -90.]
    result = check(actions_for_z_angles(degrees), now_ts=100.14)
    assert result["first_unexpired_row"] == 2
    assert result["start_angle_deg"] == pytest.approx(0.)
    assert result["max_step_angle_deg"] == pytest.approx(0.)


def test_expired_prefix_still_cannot_contain_a_zero_quaternion():
    actions = actions_for_z_angles(np.zeros(50))
    actions[0, 3:7] = 0.
    with pytest.raises(ValueError):
        normalize_cartesian_actions(actions, CONTRACT)


def test_replanning_compares_the_same_absolute_deadline_not_same_row_number():
    previous = actions_for_z_angles(np.arange(50, dtype=float))
    current = actions_for_z_angles(np.arange(50, dtype=float) + 5.)
    # The new capture is five action intervals later: new row i is physically
    # the same target as old row i+5. Same-row comparison would report 5 degrees.
    result = check(current, capture_ts=100. + 5 / 15, now_ts=100. + 5 / 15 + .1,
          reference_quaternion=z_quaternion(6.), previous_actions=previous,
          previous_capture_ts=100., limits=OrientationLimits(max_replan_angle_deg=1.))
    assert result["replan_compared_rows"] > 0
    assert result["max_replan_angle_deg"] == pytest.approx(0., abs=1e-5)


def test_replanning_interpolates_previous_orientation_at_fractional_deadlines():
    previous = actions_for_z_angles(np.arange(50, dtype=float) * 3.)
    current = actions_for_z_angles((np.arange(50, dtype=float) + 5.25) * 3.)
    result = check(current, capture_ts=100. + 5.25 / 15, now_ts=100. + 5.25 / 15 + .1,
          reference_quaternion=z_quaternion(18.75), previous_actions=previous,
          previous_capture_ts=100., limits=OrientationLimits(max_replan_angle_deg=.1))
    assert result["replan_compared_rows"] > 0
    assert result["max_replan_angle_deg"] == pytest.approx(0., abs=1e-4)


@pytest.mark.parametrize("angle", [9.3, 180.])
def test_replanning_rejects_new_orientation_despite_smooth_within_chunk_targets(angle):
    previous = actions_for_z_angles(np.zeros(50))
    current = actions_for_z_angles(np.full(50, angle))
    with pytest.raises(OrientationValidationError, match="orientation replan") as exc:
        check(current, reference_quaternion=z_quaternion(angle), previous_actions=previous,
              previous_capture_ts=100.)
    result = exc.value.metrics
    assert result["start_angle_deg"] == pytest.approx(0., abs=1e-5)
    assert result["max_step_angle_deg"] == pytest.approx(0., abs=1e-5)
    assert result["max_replan_angle_deg"] == pytest.approx(angle)
    assert result["accepted"] is False
    assert result["limits"]["max_replan_angle_deg"] == 5.


def test_distant_future_change_is_not_mistaken_for_immediate_replanning_jump():
    previous = actions_for_z_angles(np.zeros(50))
    degrees = np.zeros(50)
    degrees[10:] = np.arange(40) * .5
    result = check(actions_for_z_angles(degrees), previous_actions=previous, previous_capture_ts=100.,
                   limits=OrientationLimits(max_replan_angle_deg=1., replan_window_sec=.5))
    assert result["replan_last_row"] < 10
    assert result["max_replan_angle_deg"] == pytest.approx(0.)


def test_previous_plan_is_not_extrapolated_beyond_its_recorded_horizon():
    previous = actions_for_z_angles(np.zeros(50))
    current = actions_for_z_angles(np.full(50, 30.))
    result = check(current, capture_ts=103.4, now_ts=103.5, reference_quaternion=z_quaternion(30.),
                   previous_actions=previous, previous_capture_ts=100.,
                   limits=OrientationLimits(max_replan_angle_deg=1.))
    assert result["replan_compared_rows"] == 0
    assert result["max_replan_angle_deg"] is None


def test_h15_orientation_expires_at_its_actual_one_second_horizon():
    actions = actions_for_z_angles(np.zeros(15))
    result = check(actions, now_ts=100.99)
    assert result["accepted"] is True and result["first_unexpired_row"] == 14
    with pytest.raises(ValueError, match="horizon expired"):
        check(actions, now_ts=101.)


def test_h15_previous_plan_is_not_extrapolated_or_padded_past_one_second():
    previous = actions_for_z_angles(np.zeros(15))
    result = check(actions_for_z_angles(np.full(15, 30.)), capture_ts=101., now_ts=101.1,
                   reference_quaternion=z_quaternion(30.), previous_actions=previous,
                   previous_capture_ts=100., limits=OrientationLimits(max_replan_angle_deg=1.))
    assert result["replan_compared_rows"] == 0 and result["max_replan_angle_deg"] is None


def test_h15_replanning_preserves_absolute_deadlines_and_five_degree_limit():
    previous = actions_for_z_angles(np.arange(15, dtype=float))
    current = actions_for_z_angles(np.arange(15, dtype=float) + 5.)
    result = check(current, capture_ts=100. + 5 / 15, now_ts=100. + 5 / 15 + .1,
                   reference_quaternion=z_quaternion(6.), previous_actions=previous,
                   previous_capture_ts=100.)
    assert result["accepted"] is True and result["replan_compared_rows"] > 0
    assert result["max_replan_angle_deg"] == pytest.approx(0., abs=1e-5)
    assert result["replan_last_row"] < 10
    assert result["limits"]["max_replan_angle_deg"] == 5.


@pytest.mark.parametrize("changes", [
    {"capture_ts": np.nan}, {"now_ts": np.inf}, {"policy_dt": 1 / 30},
    {"capture_ts": 100.3}, {"now_ts": 104.},
    {"previous_actions": actions_for_z_angles(np.zeros(50)), "previous_capture_ts": None},
    {"previous_actions": actions_for_z_angles(np.zeros(50)), "previous_capture_ts": np.nan},
])
def test_orientation_validation_requires_valid_clocks_and_unexpired_horizon(changes):
    with pytest.raises(ValueError):
        check(actions_for_z_angles(np.zeros(50)), **changes)


def test_orientation_validation_requires_normalized_quaternions():
    actions = actions_for_z_angles(np.zeros(50))
    actions[:, 3:7] *= .25
    with pytest.raises(ValueError, match="normalized"):
        check(actions)


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("horizon", [15, 50])
def test_client_accepts_scaled_valid_rotation_but_never_sends_geometry_rejected_second_chunk(
        monkeypatch, preview, horizon):
    # Reuse actual run-loop fake IO, not a fake orientation validator.
    import test_cartesian_client as baseline
    from types import SimpleNamespace
    client = baseline.client
    args, events, requests, sent, created, _, _, clock = baseline.harness(monkeypatch, preview=preview, horizon=horizon)

    def infer(element):
        requests.append(element)
        clock["now"] += .11
        degrees = np.zeros(horizon)
        if len(requests) == 2:
            degrees[6:] = 8.
        actions = actions_for_z_angles(degrees)
        actions[:, 3:7] *= .25
        actions[1::2, 3:7] *= -1
        return {"actions": actions}

    policy = SimpleNamespace(get_server_metadata=lambda: baseline.metadata(action_horizon=horizon), infer=infer,
                             _ws=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *a: policy)
    with pytest.raises(OrientationValidationError, match="orientation step"):
        client.run(args)
    assert len(requests) == 2
    chunks = [e for e in events if e["event"] == (
        "cartesian_chunk_preview" if preview else "cartesian_chunk_sent")]
    assert len(chunks) == 1
    assert chunks[0]["orientation_validation"]["accepted"] is True
    expected, _ = normalize_cartesian_actions(actions_for_z_angles(np.zeros(horizon)), CONTRACT, horizon)
    np.testing.assert_array_equal(chunks[0]["normalized_cartesian_actions"], expected)
    assert any(e["event"] == "cartesian_output_rejected" for e in events)
    if preview:
        assert not sent and not created
    else:
        assert len(sent) == 2
        assert [chunk.stop_requested for chunk in sent] == [False, True]
        np.testing.assert_array_equal(sent[0].actions, expected)


@pytest.mark.parametrize("invalid", [0., 1e-15, np.nan, np.inf])
def test_native_client_still_rejects_invalid_quaternions_and_brakes(monkeypatch, invalid):
    import test_cartesian_client as baseline
    from types import SimpleNamespace

    client = baseline.client
    args, events, requests, sent, _, _, _, clock = baseline.harness(monkeypatch)

    def infer(element):
        requests.append(element)
        clock["now"] += .11
        actions = actions_for_z_angles(np.zeros(50))
        if len(requests) == 2:
            actions[6, 3:7] = [0., 0., 0., invalid]
        return {"actions": actions}

    policy = SimpleNamespace(get_server_metadata=baseline.metadata, infer=infer,
                             _ws=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *a: policy)
    with pytest.raises(ValueError):
        client.run(args)
    assert len(requests) == 2
    assert len(sent) == 2 and not sent[0].stop_requested and sent[1].stop_requested
    assert any(e["event"] == "cartesian_output_rejected" for e in events)


@pytest.mark.parametrize("horizon", [15, 50])
@pytest.mark.parametrize("preview", [False, True])
def test_native_client_rejects_invalid_orientation_feedback_and_brakes(monkeypatch, horizon, preview):
    import test_cartesian_client as baseline
    from types import SimpleNamespace

    args, events, requests, sent, _, status, _, clock = baseline.harness(monkeypatch, horizon=horizon, preview=preview)
    if preview:
        status.pop("controller_supported_horizons")

    def infer(element):
        requests.append(element)
        clock["now"] += .11
        if len(requests) == 2:
            status["F_T_EE"] = []
        return {"actions": baseline.poses(horizon)}

    policy = SimpleNamespace(get_server_metadata=lambda: baseline.metadata(action_horizon=horizon), infer=infer,
                             _ws=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(baseline.client.websocket_client_policy, "WebsocketClientPolicy", lambda *a: policy)
    with pytest.raises(ValueError, match="F_T_EE"):
        baseline.client.run(args)
    assert len(requests) == 2
    if preview:
        assert not sent
    else:
        assert len(sent) == 2 and not sent[0].stop_requested and sent[1].stop_requested
        np.testing.assert_array_equal(sent[0].actions, baseline.poses(horizon).astype(np.float32))
    assert any(e["event"] == "cartesian_output_rejected" and "F_T_EE" in e["error"] for e in events)


def test_native_client_command_line_angle_limits_are_applied_in_preview(monkeypatch):
    import test_cartesian_client as baseline
    from types import SimpleNamespace

    _, events, requests, sent, created, _, _, clock = baseline.harness(monkeypatch, preview=True)

    def infer(element):
        requests.append(element)
        clock["now"] += .11
        return {"actions": actions_for_z_angles(np.full(50, .1))}

    policy = SimpleNamespace(get_server_metadata=baseline.metadata, infer=infer,
                             _ws=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(baseline.client.websocket_client_policy, "WebsocketClientPolicy", lambda *a: policy)
    monkeypatch.setattr(sys, "argv", ["inference_cartesian_client.py", "--no-send",
        "--front-camera", "fake-front", "--wrist-camera", "fake-wrist",
        "--max-orientation-start-deg", "0.01", "--max-orientation-step-deg", "0.01",
        "--max-orientation-replan-deg", "0.01", "--orientation-replan-window-sec", "0.001"])
    with pytest.raises(OrientationValidationError, match="orientation start") as exc:
        baseline.client.main()
    assert len(requests) == 1 and not sent and not created
    assert exc.value.metrics["limits"]["max_start_angle_deg"] == .01
    assert any(e["event"] == "cartesian_output_rejected" for e in events)


def test_logged_1551_request34_normalizes_but_is_rejected_by_angle_limits():
    # Optional local incident replay; the portable synthetic regressions above
    # cover the same contract when deployment logs are absent from a checkout.
    log = ROOT / "logs/cartesian_native_20k_3hz/terminal4_cartesian_inference_155017_844f33/cartesian_inference.jsonl"
    if not log.is_file():
        pytest.skip("Local 15:51 deployment log is unavailable")
    previous = request = rejected = None
    with log.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("request_id") == 33 and event["event"] == "cartesian_chunk_sent":
                previous = event
            elif event.get("request_id") == 34 and event["event"] == "cartesian_request_start":
                request = event
            elif event.get("request_id") == 34 and event["event"] == "cartesian_output_rejected":
                rejected = event
                break
    assert previous is not None and request is not None and rejected is not None
    actions, info = normalize_cartesian_actions(rejected["raw_cartesian_actions"], CONTRACT)
    old, _ = normalize_cartesian_actions(previous["raw_cartesian_actions"], CONTRACT)
    # The old plan's row 16 is its flange target near the new first deadline;
    # the rejected event does not record the measured reference quaternion.
    with pytest.raises(OrientationValidationError, match="start=.*replan=") as exc:
        check(actions, capture_ts=request["capture_ts"], now_ts=rejected["unix_s"],
              reference_quaternion=old[16, 3:7], previous_actions=old,
              previous_capture_ts=previous["capture_ts"])
    result = exc.value.metrics
    assert .16 < info["raw_quaternion_norm_min"] < .17
    assert .20 < info["raw_quaternion_norm_max"] < .21
    assert result["accepted"] is False
    assert result["start_angle_deg"] > 5.
    assert result["max_step_angle_deg"] == pytest.approx(3.467927, abs=1e-4)
    assert result["max_replan_angle_deg"] == pytest.approx(9.281253, abs=1e-4)
