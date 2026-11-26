"""Reject joint semantics, gripper masking, and incorrect full-vision scope."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
spec = importlib.util.spec_from_file_location("joint_droid_inputs", DEPLOY / "verify_joint_droid_training_inputs.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def labels():
    state = np.array([[0.1, -0.2, 0.3, -2.0, 0.2, 2.1, 1.2, 0.0],
                      [0.2, -0.1, 0.4, -2.1, 0.1, 2.2, 1.3, 0.9375],
                      [0.3, 0.0, 0.5, -2.2, 0.0, 2.3, 1.4, 0.9375]], np.float32)
    return state, np.concatenate([state[1:], state[-1:]])


def test_next_raw_joint_targets_and_terminal_hold():
    state, action = labels()
    verifier.validate_joint_labels(state, action, len(state))


@pytest.mark.parametrize("mutation", ["current", "velocity", "j7_offset", "last_motion", "nan", "width"])
def test_wrong_joint_label_semantics_rejected(mutation):
    state, action = labels()
    if mutation == "current":
        action = state.copy()
    elif mutation == "velocity":
        action[:-1] = (state[1:] - state[:-1]) * 15
    elif mutation == "j7_offset":
        action[:, 6] -= np.float32(np.pi / 4)
    elif mutation == "last_motion":
        action[-1, 0] += 0.1
    elif mutation == "nan":
        state[0, 0] = np.nan
    else:
        state[:, 7] = 80
        action = np.concatenate([state[1:], state[-1:]])
    with pytest.raises(ValueError):
        verifier.validate_joint_labels(state, action, len(state))


def mask():
    result = np.zeros((15, 32), dtype=bool)
    result[:, :8] = True
    return result


def test_all_seven_joints_and_gripper_count_toward_loss():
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
