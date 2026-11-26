"""Reject incompatible Cartesian labels, quaternion/FK, masks and training scope."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
spec = importlib.util.spec_from_file_location("cartesian_droid_inputs", DEPLOY / "verify_cartesian_droid_training_inputs.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def labels():
    pose = np.array([[0.4, 0.1, 0.3, 0, 0, 0, 1, 0],
                     [0.41, 0.11, 0.31, 0, 0, 0, 1, 0.9375],
                     [0.42, 0.12, 0.32, 0, 0, 0, 1, 0.9375]], dtype=np.float32)
    joints = np.array([[0.1, -0.2, 0.3, -2.0, 0.2, 2.1, 1.2, 0],
                       [0.2, -0.1, 0.4, -2.1, 0.1, 2.2, 1.3, 0.9375],
                       [0.3, 0, 0.5, -2.2, 0, 2.3, 1.4, 0.9375]], np.float32)
    return pose, joints, np.concatenate([pose[1:], pose[-1:]])


def test_next_absolute_pose_targets_and_terminal_hold():
    pose, joints, action = labels()
    verifier.validate_cartesian_labels(pose, joints, action, len(pose))


@pytest.mark.parametrize("mutation", ["current", "velocity", "joint_labels", "last_motion", "nan", "width", "quaternion_norm", "quaternion_sign", "gripper_source"])
def test_incompatible_cartesian_label_semantics_rejected(mutation):
    pose, joints, action = labels()
    if mutation == "current":
        action = pose.copy()
    elif mutation == "velocity":
        action[:-1] = (pose[1:] - pose[:-1]) * 15
    elif mutation == "joint_labels":
        action = np.concatenate([joints[1:], joints[-1:]])
    elif mutation == "last_motion":
        action[-1, 0] += 0.1
    elif mutation == "nan":
        pose[0, 0] = np.nan
    elif mutation == "width":
        pose[:, 7] = 80
        joints[:, 7] = 80
        action = np.concatenate([pose[1:], pose[-1:]])
    elif mutation == "quaternion_norm":
        pose[:, 3:7] *= 0.5
        action = np.concatenate([pose[1:], pose[-1:]])
    elif mutation == "quaternion_sign":
        pose[1, 3:7] *= -1
        action = np.concatenate([pose[1:], pose[-1:]])
    else:
        joints[0, 7] = 0.9
    with pytest.raises(ValueError):
        verifier.validate_cartesian_labels(pose, joints, action, len(pose))


def test_cartesian_pose_matches_known_identity_rotation_fk():
    pose, _, _ = labels()
    transforms = np.tile(np.eye(4), (len(pose), 1, 1))
    transforms[:, :3, 3] = pose[:, :3]
    assert verifier.validate_pose_fk(pose, transforms) == (0.0, 0.0)
    pose[:, 3:7] *= -1
    assert verifier.validate_pose_fk(pose, transforms) == (0.0, 0.0)


@pytest.mark.parametrize("mutation", ["wrong_tool_translation", "wrong_quaternion_order", "bad_shape", "nan"])
def test_fk_rejects_wrong_target_frame_or_orientation(mutation):
    pose, _, _ = labels()
    transforms = np.tile(np.eye(4), (len(pose), 1, 1))
    transforms[:, :3, 3] = pose[:, :3]
    if mutation == "wrong_tool_translation":
        transforms[:, 2, 3] += 0.1
    elif mutation == "wrong_quaternion_order":
        pose[:, 3:7] = pose[:, [6, 3, 4, 5]]
    elif mutation == "bad_shape":
        transforms = transforms[:, :3, :3]
    else:
        transforms[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        verifier.validate_pose_fk(pose, transforms)


def mask():
    result = np.zeros((15, 32), dtype=bool)
    result[:, :8] = True
    return result


def test_xyz_quaternion_and_gripper_all_count_toward_loss():
    verifier.validate_loss_mask(mask())


@pytest.mark.parametrize("dimension", range(8))
def test_no_physical_action_dimension_may_be_masked(dimension):
    result = mask()
    result[6, dimension] = False
    with pytest.raises(ValueError, match="physical"):
        verifier.validate_loss_mask(result)


@pytest.mark.parametrize("mutation", ["h50", "wire8", "float", "padding_loss"])
def test_wrong_horizon_or_padding_mask_rejected(mutation):
    result = mask()
    if mutation == "h50":
        result = np.tile(result[:1], (50, 1))
    elif mutation == "wire8":
        result = result[:, :8]
    elif mutation == "float":
        result = result.astype(np.float32)
    else:
        result[0, 8] = True
    with pytest.raises(ValueError):
        verifier.validate_loss_mask(result)


def test_terminal_repeated_future_targets_are_excluded():
    result = mask()
    result[1:] = False
    verifier.validate_loss_mask(result, terminal=True)
    result[14, 0] = True
    with pytest.raises(ValueError, match="Terminal"):
        verifier.validate_loss_mask(result, terminal=True)


def parameters():
    paths = ["PaliGemma/img/Transformer/encoderblock/Dense_0/kernel",
             "PaliGemma/llm/layers/attn/q_einsum/w",
             "PaliGemma/llm/layers/attn/q_einsum/lora_a",
             "PaliGemma/llm/layers/attn/q_einsum_1/w", "action_out_proj/kernel"]
    return {path: SimpleNamespace(shape=(2, 3)) for path in paths}


def test_full_vision_full_action_language_lora_scope():
    tree = parameters()
    frozen = "PaliGemma/llm/layers/attn/q_einsum/w"
    trainable = {path: value for path, value in tree.items() if path != frozen}
    report = verifier.audit_trainable_scope(tree, trainable)
    assert report["trainable_parameters"] == 24
    assert report["components"]["vision_backbone"]["trainable_parameters"] == 6
    trainable[frozen] = tree[frozen]
    with pytest.raises(ValueError, match="Unexpected trainability"):
        verifier.audit_trainable_scope(tree, trainable)


def test_freezing_siglip_is_rejected():
    tree = parameters()
    trainable = {path: value for path, value in tree.items() if "lora" in path or "_1/" in path or path.startswith("action_")}
    with pytest.raises(ValueError, match="Unexpected trainability"):
        verifier.audit_trainable_scope(tree, trainable)


def test_image_adapters_are_rejected_in_full_vision_experiment():
    tree = parameters()
    tree["PaliGemma/img/Dense_0/lora/lora_b"] = SimpleNamespace(shape=(2, 3))
    trainable = {path: value for path, value in tree.items() if path != "PaliGemma/llm/layers/attn/q_einsum/w"}
    with pytest.raises(ValueError, match="SigLIP must be full"):
        verifier.audit_trainable_scope(tree, trainable)
