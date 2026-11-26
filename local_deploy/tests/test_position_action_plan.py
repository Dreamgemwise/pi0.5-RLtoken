"""Offline checks for action units, trajectory clocks and the position client."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/fr3_realtime"))
from common import ActionChunk, RobotState
import inference_position_client as client
from position_action_plan import (
    ConstrainedPositionPlan, ExecutedPositionPlan, PositionPlan, ReferenceUnavailable,
    bidirectional_ema, blend_boundary, delay_budget_seconds, delay_steps,
    validate_actions, validate_policy_metadata,
)


ORIGIN = np.array([0.1, 0.2, 0.3, -2.2, 0.1, 2.2, 1.1, 0], np.float32)


def actions(count=50):
    result = np.repeat(ORIGIN[None], count, axis=0)
    result[:, 0] += np.arange(1, count + 1) * 0.001
    return result


def metadata(**changes):
    return {
        "action_space": "joint_position", "action_horizon": 50,
        "policy_dt": 1 / 15, "joint7_output_offset_rad": 0,
        "rtc_enabled": True, **changes,
    }


def joint_droid_metadata(**changes):
    """Contract saved by the downloaded joint DROID H15/39999 checkpoint."""
    return {
        "action_space": "joint_position", "policy_dt": 1 / 15, "action_dt": 1 / 15,
        "action_horizon": 15, "action_dim": 8, "wire_action_dim": 8, "model_action_dim": 32,
        "joint7_input_offset_rad": 0.7853981852531433, "joint7_output_offset_rad": 0.0,
        "gripper_convention": "closed_fraction", "rtc_enabled": False,
        "joint_action_units": "raw_hardware_radians", "initialization_model": "pi05_droid",
        "training_recipe": "joint_droid_vision_full_action_full_language_lora_40k",
        "training_image_encoder_full": True, "training_action_expert_full": True,
        "training_language_backbone_frozen": True, "image_lora_rank": 0,
        "language_lora_rank": 16, "optimizer_updates": 40000, **changes,
    }


@pytest.mark.parametrize("horizon", [15, 50])
def test_position_metadata_accepts_supported_horizons_and_raw_joint_contract(horizon):
    assert validate_policy_metadata(joint_droid_metadata(action_horizon=horizon)) == (horizon, 1 / 15)


def test_legacy_h50_metadata_keeps_defaults_for_omitted_coordinate_fields():
    legacy = metadata()
    del legacy["joint7_output_offset_rad"]
    assert validate_policy_metadata(legacy) == (50, 1 / 15)


@pytest.mark.parametrize("horizon", [True, False, 15.0, 50.0, "15", None, 0, -1, 16, np.int64(15)])
def test_position_metadata_rejects_coerced_or_unsupported_horizons(horizon):
    with pytest.raises(ValueError, match="action_horizon"):
        validate_policy_metadata(joint_droid_metadata(action_horizon=horizon))


@pytest.mark.parametrize("horizon", [15, 50])
@pytest.mark.parametrize("changes", [
    {"action_dim": 7}, {"action_dim": 32}, {"action_dim": 8.0}, {"action_dim": True},
    {"wire_action_dim": 32}, {"wire_action_dim": "8"},
    {"policy_dt": 1 / 30}, {"policy_dt": "0.06666666666666667"}, {"policy_dt": True},
    {"policy_dt": float("nan")}, {"action_dt": 1 / 30}, {"action_dt": None},
    {"joint7_input_offset_rad": 0.0}, {"joint7_input_offset_rad": float("inf")},
    {"joint7_output_offset_rad": np.pi / 4}, {"joint7_output_offset_rad": "0"},
    {"joint7_output_offset_rad": False}, {"joint7_output_offset_rad": float("nan")},
    {"joint_action_units": "delta_radians"}, {"gripper_convention": "open_fraction"},
])
def test_position_metadata_rejects_incompatible_explicit_coordinate_fields(horizon, changes):
    with pytest.raises(ValueError, match="metadata mismatch"):
        validate_policy_metadata(joint_droid_metadata(action_horizon=horizon, **changes))


@pytest.mark.parametrize("field", [
    "policy_dt", "action_dt", "action_dim", "wire_action_dim", "gripper_convention",
    "joint_action_units", "joint7_input_offset_rad", "joint7_output_offset_rad",
])
def test_h15_metadata_requires_the_declared_physical_action_contract(field):
    contract = joint_droid_metadata()
    del contract[field]
    with pytest.raises(ValueError, match=field):
        validate_policy_metadata(contract)


@pytest.mark.parametrize("horizon,output_horizon", [(15, 50), (50, 15)])
def test_position_output_must_match_declared_horizon_without_padding(horizon, output_horizon):
    with pytest.raises(ValueError, match=f"Expected finite \\[{horizon},8\\]"):
        validate_actions(actions(output_horizon), horizon)


@pytest.mark.parametrize("horizon", [True, 15.0, "15", None, 0, -1])
def test_action_validation_rejects_invalid_horizon_types(horizon):
    with pytest.raises(ValueError, match="positive integer"):
        validate_actions(actions(15), horizon)


def fused_status(action_id=77):
    points = np.stack((ORIGIN[:7], ORIGIN[:7] + np.array([.02, 0, 0, 0, 0, 0, 0])))
    return {"action_space": "joint_position", "action_id": action_id, "action_seq": 5,
            "position_reference_backend": "native", "control_error": False,
            "position_plan": {"version": "time_aligned_queue_v1", "action_id": action_id,
                              "start_ts": 100., "policy_dt": .1, "blend_duration": .2,
                              "times": [.15, .35], "positions": points.tolist(),
                              "velocities": np.zeros_like(points).tolist(),
                              "gripper_targets": [0., .2, .5, .8], "gripper_origin": 0.}}


def constrained_status(action_id=77, action_seq=5, *, tail_hold=False):
    """A constrained prediction deliberately different from the fused goal."""
    status = fused_status(action_id)
    status.update(position_reference_backend="otg", action_seq=action_seq)
    times = np.arange(64, dtype=np.float64) / 15
    positions = np.repeat(ORIGIN[None, :7].astype(np.float64), len(times), axis=0)
    positions[:, 0] += .04 * times
    positions[:, 1] += .02 * np.sin(times)
    status["position_reference"] = {
        "version": "constrained_reference_v1", "prediction_kind": "no_future_replans",
        "action_id": action_id, "action_seq": action_seq,
        "start_ts": 100., "policy_dt": 1 / 15, "times": times.tolist(),
        "positions": positions.tolist(), "gripper": (.1 * times).tolist(),
        "tail_hold": tail_hold, "valid_until_ts": 100. + times[-1],
    }
    return status


def test_constrained_prefix_uses_outgoing_prediction_at_new_observation_clock():
    status = constrained_status()
    plan = ConstrainedPositionPlan.from_status(status, observation_ts=100.2)
    prefix = plan.prefix_at(100.2, 50)
    assert prefix.shape == (50, 8) and prefix.dtype == np.float32
    future = .2 + (np.arange(50) + 1) / 15
    np.testing.assert_allclose(prefix[:, 0], ORIGIN[0] + .04 * future, atol=2e-7)
    np.testing.assert_allclose(prefix[:, 7], .1 * future, atol=2e-7)
    # The legacy fused plan's terminal J1 is origin+.02, whereas the outgoing
    # prediction continues. An implementation that silently falls back fails.
    assert prefix[-1, 0] > ORIGIN[0] + .1
    assert plan.action_id == 77 and plan.action_seq == 5


def test_constrained_prediction_supports_initial_hold_and_exact_uint64_ids():
    plan = ConstrainedPositionPlan.from_status(constrained_status(0, 0), observation_ts=100.)
    assert plan.action_id == 0 and plan.action_seq == 0
    maximum = 2**64 - 1
    plan = ConstrainedPositionPlan.from_status(constrained_status(maximum, maximum))
    assert plan.action_id == maximum and plan.action_seq == maximum
    status = constrained_status()
    status["position_reference"]["action_id"] = float(77)
    with pytest.raises(ValueError, match="exact unsigned"):
        ConstrainedPositionPlan.from_status(status)


@pytest.mark.parametrize("field", ["action_id", "action_seq"])
def test_reference_id_mismatch_is_retryable_without_raw_fallback(field):
    status = constrained_status()
    status["position_reference"][field] += 1
    with pytest.raises(ReferenceUnavailable, match="active action"):
        ConstrainedPositionPlan.from_status(status)


def test_pending_or_stale_prediction_is_retryable_but_old_versions_are_not():
    status = constrained_status()
    del status["position_reference"]
    with pytest.raises(ReferenceUnavailable, match="Waiting"):
        ConstrainedPositionPlan.from_status(status)
    for observation_ts in (99.999, 100.251):
        with pytest.raises(ReferenceUnavailable, match="stale or ahead"):
            ConstrainedPositionPlan.from_status(constrained_status(), observation_ts)
    status = constrained_status()
    status["position_reference"]["version"] = "old_version"
    with pytest.raises(ValueError, match="Rebuild") as caught:
        ConstrainedPositionPlan.from_status(status)
    assert not isinstance(caught.value, ReferenceUnavailable)
    with pytest.raises(ValueError, match="OTG"):
        ConstrainedPositionPlan.from_status(fused_status())


def test_prediction_tail_only_holds_after_explicit_settled_flag():
    plan = ConstrainedPositionPlan.from_status(constrained_status())
    with pytest.raises(ReferenceUnavailable, match="does not cover"):
        plan.sample([plan.valid_until_ts + .1])
    with pytest.raises(ReferenceUnavailable, match="precedes"):
        plan.sample([plan.start_ts - .01])
    held = ConstrainedPositionPlan.from_status(constrained_status(tail_hold=True))
    np.testing.assert_array_equal(held.sample([200.])[0, :7], held.positions[-1].astype(np.float32))
    np.testing.assert_allclose(held.sample([200.])[0, 7], held.gripper[-1])


@pytest.mark.parametrize("corruption", [
    "nan_position", "nan_clock", "unordered_times", "missing_anchor", "bad_shape",
    "bad_gripper_shape", "bad_gripper_value", "bad_validity", "bad_tail_flag", "bad_kind",
])
def test_malformed_constrained_predictions_are_rejected(corruption):
    status = constrained_status()
    reference = status["position_reference"]
    if corruption == "nan_position": reference["positions"][0][0] = float("nan")
    elif corruption == "nan_clock": reference["start_ts"] = float("inf")
    elif corruption == "unordered_times": reference["times"][1] = 0.
    elif corruption == "missing_anchor": reference["times"][0] = .01
    elif corruption == "bad_shape": reference["positions"][0].append(0.)
    elif corruption == "bad_gripper_shape": reference["gripper"].pop()
    elif corruption == "bad_gripper_value": reference["gripper"][1] = 1.1
    elif corruption == "bad_validity": reference["valid_until_ts"] += .01
    elif corruption == "bad_tail_flag": reference["tail_hold"] = "true"
    elif corruption == "bad_kind": reference["prediction_kind"] = "raw_model_proposal"
    with pytest.raises(ValueError):
        ConstrainedPositionPlan.from_status(status)


def test_constrained_prediction_rejects_nonfinite_queries_and_invalid_ages():
    plan = ConstrainedPositionPlan.from_status(constrained_status())
    with pytest.raises(ValueError, match="finite vector"):
        plan.sample([float("nan")])
    with pytest.raises(ValueError, match="positive integer"):
        plan.prefix_at(100., 0)
    with pytest.raises(ValueError, match="positive and finite"):
        ConstrainedPositionPlan.from_status(constrained_status(), max_age=0)


def test_control_plan_feedback_interpolates_at_its_actual_clock():
    plan = ExecutedPositionPlan.from_status(fused_status())
    values = plan.sample([100., 100.15, 100.25, 100.35, 101.])
    np.testing.assert_allclose(values[:, 0], [ORIGIN[0], ORIGIN[0], ORIGIN[0]+.01, ORIGIN[0]+.02, ORIGIN[0]+.02])
    prefix = plan.prefix_at(100.15, 50)
    np.testing.assert_allclose(prefix[0, 0], ORIGIN[0]+.01)
    np.testing.assert_allclose(prefix[-1, 7], .8)
    status = fused_status()
    status["position_plan"]["action_id"] = 4
    with pytest.raises(ValueError, match="action ID"):
        ExecutedPositionPlan.from_status(status)
    status = fused_status()
    status["position_plan"]["times"] = [.35, .15]
    with pytest.raises(ValueError, match="time"):
        ExecutedPositionPlan.from_status(status)
    with pytest.raises(ValueError, match="Rebuild"):
        ExecutedPositionPlan.from_status({"action_id": 77})


def test_position_values_are_not_clipped_as_velocity():
    result = validate_actions(actions())
    assert result[0, 3] == np.float32(-2.2)
    with pytest.raises(ValueError, match="velocity"):
        validate_policy_metadata(metadata(action_space="joint_velocity"))
    with pytest.raises(ValueError, match="outside"):
        validate_actions(actions() + np.array([0, 0, 0, 5, 0, 0, 0, 0]))


def test_plan_row_zero_is_next_step_and_final_value_holds():
    target = actions(3)
    plan = PositionPlan(100, 0.1, ORIGIN, target)
    sampled = plan.sample([99, 100, 100.05, 100.1, 100.3, 200])
    np.testing.assert_allclose(sampled[0], ORIGIN)
    np.testing.assert_allclose(sampled[1], ORIGIN)
    np.testing.assert_allclose(sampled[2], (ORIGIN + target[0]) / 2)
    np.testing.assert_allclose(sampled[3], target[0])
    np.testing.assert_allclose(sampled[4], target[-1])
    np.testing.assert_allclose(sampled[5], target[-1])


def test_next_rtc_prefix_is_resampled_at_new_observation_clock():
    target = actions(5)
    plan = PositionPlan(100, 0.1, ORIGIN, target)
    # New observation arrives between old action rows.
    prefix = plan.prefix_at(100.15, 3)
    np.testing.assert_allclose(prefix[0], (target[1] + target[2]) / 2)
    np.testing.assert_allclose(prefix[1], (target[2] + target[3]) / 2)
    np.testing.assert_allclose(prefix[2], (target[3] + target[4]) / 2)
    assert delay_steps([0.071], 1 / 15, 50) == 2


def test_suffix_delay_includes_observation_and_submission_age():
    # RTT alone says two rows, although the complete observation-to-submit
    # path has already consumed more than 133.3 ms before adoption margin.
    kwargs = dict(capture_to_send_ages=[.141, .146],
                  observation_age_seconds=.025, adoption_margin_seconds=.01)
    assert delay_steps([.105, .11], 1 / 15, 50) == 2
    assert delay_budget_seconds([.105, .11], **kwargs) == pytest.approx(.1555)
    assert delay_steps([.105, .11], 1 / 15, 50, **kwargs) == 3
    # A newly older observation can exceed the historical end-to-end P90.
    assert delay_budget_seconds([.11], capture_to_send_ages=[.12],
                                observation_age_seconds=.08, adoption_margin_seconds=.01) == pytest.approx(.2)


def test_suffix_delay_discards_jit_warmup_and_reserves_first_request_margin():
    kwargs = dict(capture_to_send_ages=[12.5, float("nan"), .14],
                  observation_age_seconds=.025, adoption_margin_seconds=.01)
    assert delay_budget_seconds([12.4, -.2, .11], **kwargs) == pytest.approx(.15)
    assert delay_steps([12.4, -.2, .11], 1 / 15, 50, **kwargs) == 3
    assert delay_budget_seconds([], capture_to_send_ages=[],
                                observation_age_seconds=.025, adoption_margin_seconds=.01) == pytest.approx(.135)
    with pytest.raises(ValueError, match="Observation age"):
        delay_budget_seconds([.1], observation_age_seconds=float("nan"))


def test_bidirectional_ema_reproduces_reference_and_preserves_constant():
    values = np.array([0, 0, 0.1, 0, 0], np.float32)[:, None]
    expected = [0.0025878125, 0.00398125, 0.07725, 0.00398125, 0.0025878125]
    np.testing.assert_allclose(bidirectional_ema(values)[:, 0], expected, atol=1e-8)
    constant = np.repeat(ORIGIN[None], 50, axis=0)
    np.testing.assert_allclose(bidirectional_ema(constant), constant, atol=1e-6)


def test_boundary_fade_does_not_use_a_fifty_row_overlap():
    previous = PositionPlan(100, 0.1, ORIGIN, actions())
    proposed = actions().copy()
    proposed[:, 0] += 0.1
    candidate = PositionPlan(100, 0.1, ORIGIN, proposed)
    blended = blend_boundary(candidate, previous, 100.15, 4)
    # Row zero expired; exactly rows 1..4 are the requested transition window.
    np.testing.assert_array_equal(blended.actions[0], proposed[0])
    np.testing.assert_allclose(blended.actions[1], previous.actions[1])
    np.testing.assert_allclose(blended.actions[4:], proposed[4:])
    assert blend_boundary(candidate, previous, 100.15, 0) is candidate


@pytest.mark.parametrize("horizon", [15, 50])
@pytest.mark.parametrize("stop_requested", [False, True])
def test_position_wire_roundtrip_preserves_angles_and_origin_array(horizon, stop_requested):
    state = RobotState(np.zeros(3), np.array([0, 0, 0, 1]), 0.08, ORIGIN[:7], 100)
    plan = PositionPlan(100, 1 / 15, ORIGIN, actions(horizon))
    chunk = client.make_chunk(plan, state, 77, stop_requested=stop_requested)
    wire = msgpack.unpackb(msgpack.packb(chunk.to_msg(), use_bin_type=True), raw=False)
    assert wire["action_space"] == "joint_position"
    assert wire["actions_shape"] == [horizon, 8]
    assert len(wire["actions"]) == horizon * 8 * 4
    assert wire.get("stop_requested", False) is stop_requested
    assert wire["policy_dt"] == 1 / 15
    assert isinstance(wire["origin_joint_position"], list)
    restored = ActionChunk.from_msg(wire)
    assert restored.trajectory_start_ts == 100
    np.testing.assert_array_equal(restored.origin_joint_position, ORIGIN[:7])
    np.testing.assert_array_equal(restored.actions, plan.actions)
    assert restored.stop_requested is stop_requested


@pytest.mark.parametrize("horizon", [15, 50])
def test_ordinary_position_client_uses_declared_rows_with_otg_blend_and_exit_stop(monkeypatch, horizon):
    """Exercise ordinary generation, constrained feedback and real wire packing with fake IO."""
    frames = np.zeros((32, 32, 3), np.uint8)
    sent, requests = [], []
    status = constrained_status(0, 0)
    status["position_queue_mode"] = "blend"
    state = RobotState(np.zeros(3), np.array([0, 0, 0, 1]), 0.08, ORIGIN[:7], 100., status)
    status["gripper_feedback"] = {
        "version": "gripper_feedback_v1", "available": True, "valid": True, "fresh": True,
        "state_ts": state.capture_ts, "age_sec": 0., "device_time_ms": 1,
        "is_grasped": False, "command_pending": False, "close_latched": False, "fault_latched": False,
    }

    class FakePolicy:
        _ws = SimpleNamespace(close=lambda: None)

        def get_server_metadata(self):
            return joint_droid_metadata(action_horizon=horizon)

        def infer(self, observation):
            requests.append(observation)
            if len(requests) == 2:
                raise KeyboardInterrupt
            return {"actions": actions(horizon)}

    class FakePusher:
        def bound_send(self, timeout):
            assert timeout == 1000

        def send(self, chunk):
            # Use the same msgpack round trip as the network sender, without opening a socket.
            wire = msgpack.unpackb(msgpack.packb(chunk.to_msg(), use_bin_type=True), raw=False)
            assert wire["actions_shape"] == [horizon, 8]
            sent.append(ActionChunk.from_msg(wire))
            status["action_id"] = chunk.action_id
            status["action_seq"] += 1
            status["position_reference"].update(action_id=chunk.action_id, action_seq=status["action_seq"])

        def close(self):
            pass

    sub = SimpleNamespace(latest=lambda: state, close=lambda: None)
    stream = SimpleNamespace(latest=lambda: frames.copy(), close=lambda: None)
    monkeypatch.setattr(client, "now", lambda: 100.03)
    monkeypatch.setattr(client.time, "sleep", lambda _: None)
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *args: FakePolicy())
    monkeypatch.setattr(client, "RobotStateSubscriber", lambda *args: sub)
    monkeypatch.setattr(client, "ActionPusher", lambda *args: FakePusher())
    monkeypatch.setattr(client, "ZedStream", lambda *args: stream)
    monkeypatch.setattr(client, "validate_camera_pair", lambda *args: {})
    arguments = SimpleNamespace(
        request_hz=1.5, max_chunk_age=0.5, state_timeout=0.25,
        ema_alpha=0.35, ema_blend=0.35, action_scale=1.0, boundary_blend_steps=0,
        diagnostic_log=None, diagnostic_image_every=0, policy_host="fake", policy_port=8012,
        no_rtc=True, robot_ip="fake", front_camera="fake", wrist_camera="fake",
        camera_mode="HD720", camera_eye="LEFT", camera_fourcc="YUYV",
        front_transform="none", wrist_transform="none", rtc_execute_horizon=15,
        prompt="Insert the red block into the green block", rtc_guidance=0.3,
        no_send=False, display=False, position_reference_mode="otg", position_queue_mode="blend",
    )
    client.run(arguments)
    assert len(requests) == 2
    assert not any(key in request for request in requests for key in
                   ("enable_rtc", "prev_action_chunk", "execute_horizon", "inference_delay"))
    assert requests[0]["observation/joint_position"][6] == pytest.approx(float(ORIGIN[6]) - np.pi / 4)
    assert len(sent) == 2
    assert not sent[0].stop_requested and sent[1].stop_requested
    np.testing.assert_array_equal(sent[0].actions, bidirectional_ema(actions(horizon), .35, .35))
    np.testing.assert_allclose(sent[0].actions[:, 6], actions(horizon)[:, 6], rtol=0, atol=2e-7)
    np.testing.assert_array_equal(sent[1].actions, np.repeat(ORIGIN[None], horizon, axis=0))


def test_position_client_uses_raw_prefix_and_model_input_offset(monkeypatch):
    frames = np.zeros((32, 32, 3), np.uint8)
    sent, requests = [], []
    state = RobotState(
        np.zeros(3), np.array([0, 0, 0, 1]), 0.08, ORIGIN[:7], time.time(),
        {"action_space": "joint_position", "action_id": 0, "control_error": False,
         "position_reference_backend": "native", "action_seq": 0,
         "position_plan": {"version": "time_aligned_queue_v1"}},
    )
    state.execution_status["gripper_feedback"] = {
        "version":"gripper_feedback_v1", "available":True, "valid":True, "fresh":True,
        "state_ts":state.capture_ts, "age_sec":0., "device_time_ms":1,
        "is_grasped":False, "command_pending":False, "close_latched":False, "fault_latched":False,
    }

    class FakePolicy:
        _ws = SimpleNamespace(close=lambda: None)

        def get_server_metadata(self):
            return metadata()

        def infer(self, observation):
            requests.append(observation)
            if len(requests) == 2:
                raise KeyboardInterrupt
            return {"actions": actions()}

    class FakePusher:
        def bound_send(self, timeout):
            pass

        def send(self, chunk):
            sent.append(chunk)
            state.execution_status["action_id"] = chunk.action_id
            feedback = fused_status(chunk.action_id)["position_plan"]
            feedback["start_ts"] = state.capture_ts
            state.execution_status["position_plan"] = feedback

        def close(self):
            pass

    sub = SimpleNamespace(latest=lambda: state, close=lambda: None)
    stream = SimpleNamespace(latest=lambda: frames.copy(), close=lambda: None)
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", lambda *args: FakePolicy())
    monkeypatch.setattr(client, "RobotStateSubscriber", lambda *args: sub)
    monkeypatch.setattr(client, "ActionPusher", lambda *args: FakePusher())
    monkeypatch.setattr(client, "ZedStream", lambda *args: stream)
    monkeypatch.setattr(client, "validate_camera_pair", lambda *args: {})
    arguments = SimpleNamespace(
        request_hz=1000, max_chunk_age=0.5, state_timeout=0.25,
        ema_alpha=0.35, ema_blend=0.35, boundary_blend_steps=0,
        diagnostic_log=None, diagnostic_image_every=0, policy_host="fake", policy_port=8012,
        no_rtc=False, robot_ip="fake", front_camera="fake", wrist_camera="fake",
        camera_mode="HD720", camera_eye="LEFT", camera_fourcc="YUYV",
        front_transform="none", wrist_transform="none", rtc_execute_horizon=15,
        prompt="Insert the red block into the green block", rtc_guidance=0.3,
        no_send=False, display=False,
        position_reference_mode="native",
    )
    client.run(arguments)
    assert len(sent) == 2  # First trajectory and acknowledged exit hold.
    assert sent[0].action_space == "joint_position"
    assert sent[0].actions[0, 3] == pytest.approx(-2.2)
    assert requests[0]["observation/joint_position"][6] == pytest.approx(float(ORIGIN[6]) - np.pi / 4)
    assert requests[0]["prev_action_chunk"][0, 6] == ORIGIN[6]
    assert len(requests) == 2
    np.testing.assert_allclose(sent[-1].actions, np.repeat(ORIGIN[None], 50, axis=0))
    assert sent[-1].stop_requested
