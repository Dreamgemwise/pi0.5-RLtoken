"""Reject wrong joint labels and a different trainable parameter scope."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
spec = importlib.util.spec_from_file_location("position_lora40k_verifier", DEPLOY / "verify_position_lora40k_inputs.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def labels():
    state = np.array([[0.1, -0.2, 0.3, -2.0, 0.2, 2.1, 1.2, 0.0],
                      [0.2, -0.1, 0.4, -2.1, 0.1, 2.2, 1.3, 0.9375],
                      [0.3, 0.0, 0.5, -2.2, 0.0, 2.3, 1.4, 0.9375]], np.float32)
    return state, np.concatenate([state[1:], state[-1:]])


def test_next_absolute_joint_labels_and_final_hold_pass():
    state, action = labels()
    verifier.validate_joint_labels(state, action, 3)


@pytest.mark.parametrize("mutation", ["current_state", "velocity", "joint7_offset", "final_motion", "nonfinite", "gripper_width"])
def test_wrong_action_semantics_fail(mutation):
    state, action = labels()
    if mutation == "current_state":
        action = state.copy()
    elif mutation == "velocity":
        action[:-1] = (state[1:] - state[:-1]) * 15
    elif mutation == "joint7_offset":
        action[:, 6] -= np.float32(np.pi / 4)
    elif mutation == "final_motion":
        action[-1, 0] += 0.1
    elif mutation == "nonfinite":
        state[0, 0] = np.nan
    else:
        state[:, 7] = 80
        action = np.concatenate([state[1:], state[-1:]])
    with pytest.raises(ValueError):
        verifier.validate_joint_labels(state, action, 3)


def parameter_tree():
    return {key: SimpleNamespace(shape=(2, 3)) for key in [
        "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel",
        "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/lora/lora_b",
        "PaliGemma/llm/layers/attn/q_einsum/w",
        "PaliGemma/llm/layers/attn/q_einsum/lora_a",
        "PaliGemma/llm/layers/attn/q_einsum_1/w",
        "action_out_proj/kernel",
    ]}


def test_joint_verifier_uses_strict_language_vision_lora_and_full_action_scope():
    tree = parameter_tree()
    trainable = {key: value for key, value in tree.items() if "lora" in key or "_1/" in key or key.startswith("action_")}
    report = verifier.audit_trainable_scope(tree, trainable)
    assert report["trainable_parameters"] == 24
    assert report["components"]["vision_backbone"]["trainable_parameters"] == 0
    assert report["components"]["language_backbone"]["trainable_parameters"] == 0
    trainable["PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel"] = next(iter(tree.values()))
    with pytest.raises(ValueError, match="Unexpected trainability"):
        verifier.audit_trainable_scope(tree, trainable)
