"""Protect the full-vision/full-action/language-LoRA training scope."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
spec = importlib.util.spec_from_file_location("cartesian_vision_full40k_verifier", DEPLOY / "verify_cartesian_vision_full40k_inputs.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def tree():
    return {key: SimpleNamespace(shape=(2, 3)) for key in [
        "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel",
        "PaliGemma/img/Transformer/encoder_norm/scale",
        "PaliGemma/llm/layers/attn/q_einsum/w",
        "PaliGemma/llm/layers/attn/q_einsum/lora_b",
        "PaliGemma/llm/layers/attn/q_einsum_1/w",
        "action_out_proj/kernel",
    ]}


def trainable(values):
    return {k: v for k, v in values.items() if k != "PaliGemma/llm/layers/attn/q_einsum/w"}


def test_all_vision_and_action_parameters_and_language_adapters_train():
    values = tree()
    report = verifier.audit_trainable_scope(values, trainable(values))
    assert report["trainable_parameters"] == 30 and report["total_parameters"] == 36
    assert report["components"]["vision_backbone"]["trainable_parameters"] == 12
    assert report["components"]["language_backbone"]["trainable_parameters"] == 0
    assert report["image_lora_leaves"] == 0


@pytest.mark.parametrize("key", [
    "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel",
    "PaliGemma/img/Transformer/encoder_norm/scale",
    "PaliGemma/llm/layers/attn/q_einsum/lora_b",
    "PaliGemma/llm/layers/attn/q_einsum_1/w",
    "action_out_proj/kernel",
])
def test_freezing_any_required_trainable_leaf_fails(key):
    values = tree()
    selected = trainable(values)
    selected.pop(key)
    with pytest.raises(ValueError, match="Unexpected trainability"):
        verifier.audit_trainable_scope(values, selected)


def test_full_language_backbone_training_fails():
    values = tree()
    with pytest.raises(ValueError, match="Unexpected trainability"):
        verifier.audit_trainable_scope(values, values)


def test_image_lora_is_rejected_even_when_trainable():
    values = tree()
    values["PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/lora/lora_a"] = SimpleNamespace(shape=(2, 3))
    with pytest.raises(ValueError, match="without image LoRA"):
        verifier.audit_trainable_scope(values, trainable(values))


def test_action_lora_is_rejected():
    values = tree()
    values["PaliGemma/llm/layers/attn/q_einsum_1/lora_a"] = SimpleNamespace(shape=(2, 3))
    with pytest.raises(ValueError, match="without adapters"):
        verifier.audit_trainable_scope(values, trainable(values))


def test_missing_complete_vision_group_fails():
    values = {k: v for k, v in tree().items() if not k.startswith("PaliGemma/img/")}
    with pytest.raises(ValueError, match="Missing parameter groups"):
        verifier.audit_trainable_scope(values, trainable(values))
