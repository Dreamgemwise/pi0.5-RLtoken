"""Catch silently trainable backbones and incompatible base-weight paths."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = spec_from_file_location("cartesian_lora40k_verifier", ROOT / "local_deploy/verify_cartesian_lora40k_inputs.py")
verifier = module_from_spec(spec)
spec.loader.exec_module(verifier)


def fixture_tree():
    return {key: SimpleNamespace(shape=(2, 3)) for key in [
        "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel",
        "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/lora_a",
        "PaliGemma/llm/layers/attn/q_einsum/w",
        "PaliGemma/llm/layers/attn/q_einsum/lora_b",
        "PaliGemma/llm/layers/attn/q_einsum_1/w",
        "action_out_proj/kernel",
    ]}


def correct_trainable(tree):
    return {key: value for key, value in tree.items() if "lora" in key or "_1/" in key or key.startswith("action_")}


def test_exact_scope_counts_all_four_trainable_components():
    tree = fixture_tree()
    report = verifier.audit_trainable_scope(tree, correct_trainable(tree))
    assert report["trainable_parameters"] == 24 and report["total_parameters"] == 36
    assert report["components"]["vision_backbone"]["trainable_parameters"] == 0
    assert report["components"]["language_backbone"]["trainable_parameters"] == 0


@pytest.mark.parametrize("key", [
    "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel",
    "PaliGemma/llm/layers/attn/q_einsum/w",
])
def test_accidental_full_backbone_training_fails(key):
    tree = fixture_tree(); trainable = correct_trainable(tree)
    trainable[key] = tree[key]
    with pytest.raises(ValueError, match="Unexpected trainability"):
        verifier.audit_trainable_scope(tree, trainable)


def test_accidental_action_freeze_fails():
    tree = fixture_tree(); trainable = correct_trainable(tree)
    trainable.pop("PaliGemma/llm/layers/attn/q_einsum_1/w")
    with pytest.raises(ValueError, match="Unexpected trainability"):
        verifier.audit_trainable_scope(tree, trainable)


def test_missing_vision_adapter_is_not_misreported_as_lora():
    tree = fixture_tree()
    tree.pop("PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/lora_a")
    with pytest.raises(ValueError, match="Missing parameter groups"):
        verifier.audit_trainable_scope(tree, correct_trainable(tree))


def metadata_for(tree):
    return {"tree_metadata": {key: dict(
        key_metadata=[dict(key=x) for x in ["params", *key.split("/")]],
        value_metadata=dict(write_shape=list(value.shape), skip_deserialize=False),
    ) for key, value in tree.items() if "lora" not in key}}


def test_base_shape_audit_allows_only_new_lora_leaves():
    tree = fixture_tree()
    report = verifier.audit_base_shapes(tree, metadata_for(tree))
    assert report["base_parameter_leaves"] == 4
    assert report["newly_initialized_lora_leaves"] == 2


def test_base_shape_change_fails_before_loading_weights():
    tree = fixture_tree(); metadata = metadata_for(tree)
    metadata["tree_metadata"]["action_out_proj/kernel"]["value_metadata"]["write_shape"] = [4, 3]
    with pytest.raises(ValueError, match="Base shape mismatch"):
        verifier.audit_base_shapes(tree, metadata)


def test_new_non_lora_module_name_fails_checkpoint_compatibility():
    tree = fixture_tree(); metadata = metadata_for(tree)
    tree["PaliGemma/img/renamed_dense/kernel"] = SimpleNamespace(shape=(2, 3))
    with pytest.raises(ValueError, match="Base parameter keys differ"):
        verifier.audit_base_shapes(tree, metadata)
