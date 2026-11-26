"""FIRe relative-pose semantics, independent of hardware and model weights."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openpi import transforms
from openpi.models import model
from openpi.policies import fr3_fire_policy as fire


def pose(position=(0, 0, 0), angles=(0, 0, 0)):
    quaternion_xyzw = Rotation.from_euler("xyz", angles).as_quat()
    return np.concatenate([position, quaternion_xyzw[[3, 0, 1, 2]]])


def sample(horizon=15):
    state = fire.observation_state_from_pose(pose(), 0.5).astype(np.float32)
    targets = np.stack([pose((0.001 * (i + 1), 0, 0)) for i in range(horizon)])
    return {
        "observation.state": state,
        "observation.images.exterior_image_1_left": np.full((8, 10, 3), 31, np.uint8),
        "observation.images.wrist_image_left": np.full((3, 8, 10), 0.5, np.float32),
        "target.eef_pose": targets,
        "target.eef_pose_is_pad": np.zeros(horizon, dtype=bool),
        "target.gripper_position": np.linspace(0.1, 0.9, horizon, dtype=np.float32)[:, None],
        "target.gripper_position_is_pad": np.zeros(horizon, dtype=bool),
        # Deliberately wrong audit column: never use this for H-step labels.
        "action": np.full((horizon, 8), 999, np.float32),
        "prompt": b"Insert the red block into the green block",
    }


def test_request_anchor_is_shared_and_translation_is_in_body_frame():
    anchor = pose((0.4, 0.2, 0.3), (0, 0, np.pi / 2))
    targets = np.stack([pose((0.4, 0.21, 0.3), (0, 0, np.pi / 2)), pose((0.4, 0.23, 0.3), (0, 0, np.pi / 2))])
    delta_si = fire.relative_pose_si(anchor, targets)
    np.testing.assert_allclose(delta_si[:, :3], [[0.01, 0, 0], [0.03, 0, 0]], atol=1e-12)
    native = fire.si_to_native_actions(delta_si)
    np.testing.assert_allclose(native[:, 0], [0.2, 0.6], atol=1e-12)
    # The second value is 3 cm from the observation anchor, not 2 cm from row1.
    np.testing.assert_allclose(
        fire.pose7_wxyz_to_matrix(fire.compose_relative_pose_si(anchor, delta_si)),
        fire.pose7_wxyz_to_matrix(targets),
        atol=1e-12,
    )


def test_relative_rotation_crossing_180_degrees_uses_small_local_angle():
    anchor = pose(angles=(0, 0, np.deg2rad(179)))
    target = pose(angles=(0, 0, np.deg2rad(-179)))
    delta = fire.relative_pose_si(anchor, target)
    np.testing.assert_allclose(delta[3:6], [0, 0, np.deg2rad(2)], atol=1e-12)
    np.testing.assert_allclose(
        fire.pose7_wxyz_to_matrix(fire.compose_relative_pose_si(anchor, delta)),
        fire.pose7_wxyz_to_matrix(target),
        atol=1e-12,
    )


def test_relative_euler_is_not_absolute_euler_subtraction():
    anchor = pose(angles=(0.6, -0.7, 1.1))
    expected = np.array([0.008, -0.003, 0.005, 0.07, -0.04, 0.09])
    target = fire.compose_relative_pose_si(anchor, expected)
    actual = fire.relative_pose_si(anchor, target)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    abs_anchor = Rotation.from_matrix(fire.pose7_wxyz_to_matrix(anchor)[:3, :3]).as_euler("xyz")
    abs_target = Rotation.from_matrix(fire.pose7_wxyz_to_matrix(target)[:3, :3]).as_euler("xyz")
    assert not np.allclose(abs_target - abs_anchor, expected[3:])


def test_si_native_roundtrip_leaves_rotation_unscaled_and_inputs_unchanged():
    actions = np.array([[0.05, -0.025, 0.01, 0.2, -0.1, 0.3]])
    before = actions.copy()
    native = fire.si_to_native_actions(actions)
    np.testing.assert_allclose(native, [[1, -0.5, 0.2, 0.2, -0.1, 0.3]])
    np.testing.assert_allclose(fire.native_to_si_actions(native), actions)
    np.testing.assert_array_equal(actions, before)


def test_wxyz_pose_conversion_supports_normalization_and_batched_horizons():
    anchors = np.stack([pose((0.3, 0.1, 0.2)), pose((0.2, 0.2, 0.3), (0.1, 0.2, 0.3))])[:, None]
    offsets = np.zeros((2, 15, 6))
    offsets[..., 0] = np.arange(15)[None] * 0.001
    offsets[..., 5] = 0.05
    targets = fire.compose_relative_pose_si(anchors, offsets)
    np.testing.assert_allclose(fire.relative_pose_si(anchors, targets), offsets, atol=1e-12)
    scaled = targets.copy()
    scaled[..., 3:] *= -2
    np.testing.assert_allclose(fire.pose7_wxyz_to_matrix(scaled), fire.pose7_wxyz_to_matrix(targets), atol=1e-12)


def test_finger_values_are_explicit_symmetric_width_derivatives():
    poses = np.stack([pose(), pose(), pose()])
    state = fire.observation_state_from_pose(poses, np.array([0, 0.5, 0.9375]))
    np.testing.assert_allclose(state[:, 7:], [[0.04, 0.04], [0.02, 0.02], [0.0025, 0.0025]])
    assert state.shape == (3, 9)
    assert "derived" in fire.OBSERVATION_STATE_NAMES[-1]


@pytest.mark.parametrize("horizon", [1, 8, 15, 50])
def test_repack_builds_any_horizon_from_absolute_targets_and_preserves_padding(horizon):
    data = sample(horizon)
    data["target.eef_pose_is_pad"][-1] = True
    data["target.gripper_position_is_pad"][-1] = True
    result = fire.FR3FIReRepack()(data)
    assert result["actions"].shape == (horizon, 7)
    np.testing.assert_allclose(result["actions"][:, 0], np.arange(1, horizon + 1) * 0.001 / 0.05)
    np.testing.assert_array_equal(result["actions"][:, 6:], data["target.gripper_position"])
    np.testing.assert_array_equal(result["action_is_pad"], data["target.eef_pose_is_pad"])
    assert not np.any(result["actions"] == 999)
    assert "action_is_pad" not in data
    assert "observation/images/right_view" not in result


def test_model_input_two_camera_masks_seven_dimensional_loss_and_padding():
    data = sample(15)
    data["target.eef_pose_is_pad"][-2:] = True
    data["target.gripper_position_is_pad"][-2:] = True
    data_before = data["observation.state"].copy()
    inputs = fire.FR3FIReInputs(model.ModelType.PI05)(fire.FR3FIReRepack()(data))
    assert inputs["state"].shape == (9,)
    assert inputs["image"]["left_wrist_0_rgb"].shape == (8, 10, 3)
    assert inputs["image"]["left_wrist_0_rgb"].dtype == np.uint8
    assert inputs["image_mask"] == dict(zip(fire.IMAGE_KEYS, [True, True, False], strict=True))
    assert not inputs["image"]["right_wrist_0_rgb"].any()
    assert inputs["prompt"] == "Insert the red block into the green block"
    padded = transforms.PadStatesAndActions(32)(transforms.MakeActionLossMask(32)(inputs))
    assert padded["actions"].shape == (15, 32)
    assert padded["state"].shape == (32,)
    assert padded["action_loss_mask"][:13, :7].all()
    assert not padded["action_loss_mask"][:, 7:].any()
    assert not padded["action_loss_mask"][-2:].any()
    np.testing.assert_array_equal(data["observation.state"], data_before)


def test_fi_re_wire_inputs_accept_optional_real_right_camera():
    data = sample()
    repacked = fire.FR3FIReRepack()(data)
    repacked["observation/images/right_view"] = np.full((8, 10, 3), 7, np.uint8)
    inputs = fire.FR3FIReInputs(model.ModelType.PI05)(repacked)
    assert inputs["image_mask"]["right_wrist_0_rgb"]
    assert (inputs["image"]["right_wrist_0_rgb"] == 7).all()
    np.testing.assert_allclose(inputs["state"][3:7], [1, 0, 0, 0])


def test_outputs_preserve_arm_clip_gripper_and_regenerate_wire_padding():
    values = np.arange(15 * 32, dtype=np.float32).reshape(15, 32)
    values[:, 6] = np.linspace(-0.2, 1.2, 15)
    before = values.copy()
    result = fire.FR3FIReOutputs()({"actions": values})
    np.testing.assert_array_equal(result["actions"][:, :6], values[:, :6])
    np.testing.assert_array_equal(result["actions"][:, 6], np.clip(values[:, 6], 0, 1))
    np.testing.assert_array_equal(result["actions"][:, 7], np.zeros(15, np.float32))
    np.testing.assert_array_equal(values, before)
    assert result["actions"].shape == (15, 8)
    assert not np.shares_memory(result["actions"], values)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_outputs_reject_nonfinite_physical_channels(bad):
    values = np.zeros((15, 32), np.float32)
    values[2, 6] = bad
    with pytest.raises(ValueError, match="finite"):
        fire.FR3FIReOutputs()({"actions": values})


def test_gripper_targets_are_absolute_and_both_future_masks_must_match():
    data = sample(15)
    # A gripper target is a closed fraction, never integrated or scaled by .05.
    data["target.gripper_position"][:] = 0.9375
    result = fire.FR3FIReRepack()(data)
    np.testing.assert_array_equal(result["actions"][:, 6], np.full(15, 0.9375, np.float32))
    data["target.gripper_position_is_pad"][-1] = True
    with pytest.raises(ValueError, match="must agree"):
        fire.FR3FIReRepack()(data)
    data = sample(15)
    del data["target.gripper_position_is_pad"]
    with pytest.raises(ValueError, match="provided together"):
        fire.FR3FIReRepack()(data)


@pytest.mark.parametrize("gripper", [-0.1, 1.1, float("nan")])
def test_recorded_gripper_targets_cannot_be_out_of_range(gripper):
    data = sample()
    data["target.gripper_position"][0, 0] = gripper
    with pytest.raises(ValueError, match="gripper"):
        fire.FR3FIReRepack()(data)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_position_scales_rejected(bad):
    with pytest.raises(ValueError, match="position_scale_m"):
        fire.si_to_native_actions(np.zeros(6), bad)


def test_invalid_quaternion_target_and_padding_are_rejected():
    with pytest.raises(ValueError, match="zero length"):
        fire.pose7_wxyz_to_matrix(np.zeros(7))
    data = sample()
    data["target.eef_pose_is_pad"] = np.zeros(14, bool)
    with pytest.raises(ValueError, match="padding mask"):
        fire.FR3FIReRepack()(data)
    data = sample()
    data["target.eef_pose"][0, 3:] = 0
    with pytest.raises(ValueError, match="zero length"):
        fire.FR3FIReRepack()(data)


def test_inputs_reject_batched_request_instead_of_silent_double_batching():
    data = fire.FR3FIReRepack()(sample())
    data["observation/state"] = data["observation/state"][None]
    with pytest.raises(ValueError, match="one observation"):
        fire.FR3FIReInputs(model.ModelType.PI05)(data)
