#!/usr/bin/env python3
"""Export the selected Cartesian base40k model through N1100's FP8-only PTQ.

This is an offline artifact builder. It never imports robot/camera clients. The
original Orbax checkpoint and converted dense checkpoint are read-only inputs.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import types

import numpy as np

ASSET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
HORIZON = 50
ACTION_DIM = 32
PHYSICAL_DIM = 8
TOKEN_LENGTH = 200
NUM_STEPS = 10
INPUT_SHAPES = {
    "images": (1, 9, 224, 224), "img_masks": (1, 3),
    "lang_tokens": (1, TOKEN_LENGTH), "lang_masks": (1, TOKEN_LENGTH),
    "state": (1, ACTION_DIM), "noise": (1, HORIZON, ACTION_DIM),
}
INPUT_NAMES = tuple(INPUT_SHAPES)
FP8_TYPE_IDS = {17, 18, 19, 20}
QUANT_SCOPES = ("all", "vision_action", "vision", "action")
QUANTIZER_FIELDS = ("input_quantizer", "weight_quantizer", "output_quantizer",
                    "input1_quantizer", "input2_quantizer")


def quantization_group(name: str) -> str:
    """Classify actual PI0Pytorch module names, including HF model aliases."""
    parts = name.split(".")
    if any(x in {"embed_tokens", "position_embedding", "word_embeddings", "lm_head"} for x in parts):
        return "embedding_or_lm_head"
    paligemma = "paligemma_with_expert.paligemma."
    if name.startswith(paligemma):
        relative = name[len(paligemma):].removeprefix("model.")
        if relative.startswith(("vision_tower.", "multi_modal_projector.")):
            return "vision"
        if relative.startswith("language_model."):
            return "language"
    if name.startswith("paligemma_with_expert.gemma_expert."):
        return "action"
    if parts[0] in {"action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out",
                    "action_time_mlp_in", "action_time_mlp_out"}:
        return "action"
    return "other"


def scope_allows_quantization(name: str, scope: str) -> bool:
    require(scope in QUANT_SCOPES, f"Unknown quantization scope: {scope}")
    if scope == "all":
        return True  # The original ModelOpt exclusions still apply.
    groups = {"vision", "action"} if scope == "vision_action" else {scope}
    return quantization_group(name) in groups


def disable_quantizers_outside_scope(model, scope: str) -> int:
    """Hard-bypass excluded quantizers before calibration and after ModelOpt."""
    require(scope in QUANT_SCOPES, f"Unknown quantization scope: {scope}")
    disabled = 0
    if scope == "all" or not hasattr(model, "named_modules"):
        return disabled
    for name, module in model.named_modules():
        for field in QUANTIZER_FIELDS:
            quantizer = getattr(module, field, None)
            if quantizer is not None and not scope_allows_quantization(name + "." + field, scope):
                require(callable(getattr(quantizer, "disable", None)), f"Cannot bypass excluded quantizer: {name}.{field}")
                quantizer.disable()
                disabled += 1
    return disabled


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_checkpoint(checkpoint: Path) -> dict:
    require((checkpoint / "model.safetensors").is_file(), "Dense model.safetensors is required")
    metadata = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    expected = {
        "action_space": "absolute_cartesian_pose", "initialization_model": "pi05_base",
        "action_horizon": HORIZON, "action_dim": PHYSICAL_DIM, "orientation": "quaternion_xyzw",
        "base_frame": "fr3_link0", "target_frame": "fr3_link8", "position_units": "m",
        "gripper_convention": "closed_fraction", "rtc_enabled": False,
        "training_recipe": "cartesian_flange_vision_full_action_full_language_lora_40k",
        "training_image_encoder_full": True, "training_action_expert_full": True,
        "training_language_backbone_frozen": True, "image_lora_rank": 0,
        "language_lora_rank": 16, "optimizer_updates": 40000,
    }
    for key, expected_value in expected.items():
        require(type(metadata.get(key)) is type(expected_value) and metadata[key] == expected_value,
                f"Wrong base40k checkpoint contract: {key}")
    for key in ("policy_dt", "action_dt"):
        require(type(metadata.get(key)) in (int, float)
                and math.isclose(metadata[key], 1 / 15, rel_tol=0, abs_tol=1e-8), f"Wrong clock: {key}")
    stats_path = checkpoint / "assets" / ASSET_ID / "norm_stats.json"
    stats = json.loads(stats_path.read_text())["norm_stats"]
    require(set(stats) == {"state", "actions"}, "Expected state/actions normalization")
    for feature in stats.values():
        for key in ("mean", "std", "q01", "q99"):
            value = np.asarray(feature[key])
            require(value.shape == (PHYSICAL_DIM,) and np.isfinite(value).all(), "Wrong physical normalization")
    return dict(policy_metadata=metadata, norm_stats_sha256=sha256(stats_path))


def activate_vendor(vendor_root: Path, overlay: Path) -> dict:
    vendor_root = vendor_root.resolve(strict=True)
    require((vendor_root / "deployment_scripts/pytorch_to_onnx.py").is_file(), "Missing N1100 exporter")
    require((vendor_root / "src/openpi/models_pytorch/pi0_pytorch.py").is_file(), "Missing vendored PyTorch model")
    loaded = sys.modules.get("openpi")
    if loaded is not None and getattr(loaded, "__file__", None):
        require(Path(loaded.__file__).resolve().is_relative_to(vendor_root), "Another openpi package is already loaded")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.dont_write_bytecode = True  # Overlay symlinks must not write into installed package caches.
    # The converter builds a local symlink overlay; never replace files in the
    # installed Transformers package. Activate before ModelOpt imports it too.
    converter_path = Path(__file__).with_name("convert.py")
    require(converter_path.is_file(), "Missing sibling converter runtime activation")
    spec = importlib.util.spec_from_file_location("base40k_quant_convert_runtime", converter_path)
    converter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = converter
    spec.loader.exec_module(converter)
    converter.prepare_runtime(vendor_root, overlay)
    return json.loads((overlay / "overlay_manifest.json").read_text())


@lru_cache(maxsize=1)
def fixture_helpers():
    path = Path(__file__).with_name("fixtures.py")
    require(path.is_file(), "Missing sibling fixtures.py")
    spec = importlib.util.spec_from_file_location("base40k_quant_fixtures_runtime", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_sample(sample: dict) -> None:
    for key in ("front_rgb", "wrist_rgb"):
        image = np.asarray(sample[key])
        require(image.dtype == np.uint8 and image.shape == (224, 224, 3), f"Invalid recorded image: {key}")
    raw = np.asarray(sample["raw_joint_state"])
    state = np.asarray(sample["model_joint_state"])
    require(raw.dtype == state.dtype == np.float32 and raw.shape == state.shape == (8,), "Invalid joint observations")
    require(np.isfinite(raw).all() and np.isfinite(state).all(), "Nonfinite joint observations")
    expected = raw.copy(); expected[6] -= np.float32(np.pi / 4)
    require(np.array_equal(state, expected), "J7 must be shifted exactly once in fixture model_joint_state")
    noise = np.asarray(sample["noise"])
    require(noise.dtype == np.float32 and noise.shape == (HORIZON, ACTION_DIM)
            and np.isfinite(noise).all(), "Expected fixed finite float32 noise[50,32]")
    require(np.array_equal(noise, noise.astype(np.float16).astype(np.float32)),
            "Golden noise must be FP16-roundtrip exact for an unbiased backend comparison")
    require(str(np.asarray(sample["prompt"]).item()).strip(), "Missing real task prompt")


def load_records(fixtures: Path) -> list[dict]:
    helpers = fixture_helpers()
    records = []
    for split in ("calibration", "evaluation"):
        for index, (entry, sample) in enumerate(helpers.iter_fixtures(fixtures, split=split, verify_checksums=True)):
            validate_sample(sample)
            records.append(dict(entry=entry, sample=sample, split=split,
                                id=str(entry.get("id", entry.get("sample_id", entry.get("file", f"{split}_{index}"))))))
    require(any(x["split"] == "calibration" for x in records), "Real calibration samples are mandatory; no dummy fallback")
    require(any(x["split"] == "evaluation" for x in records), "Disjoint evaluation samples are mandatory")
    require(len({r["id"] for r in records}) == len(records), "Duplicate fixture identifiers")
    return records


def dense_config(checkpoint: Path, metadata: dict):
    from openpi.models.pi0_config import Pi0Config
    from openpi.models.model import ModelType
    from openpi.policies.droid_policy import DroidInputs, DroidOutputs
    from openpi.training.config import AssetsConfig, SimpleDataConfig, TrainConfig
    from openpi import transforms
    model = Pi0Config(pi05=True, action_dim=ACTION_DIM, action_horizon=HORIZON, max_token_len=TOKEN_LENGTH,
                      paligemma_variant="gemma_2b", action_expert_variant="gemma_300m", pytorch_compile_mode=None)
    data = SimpleDataConfig(
        assets=AssetsConfig(assets_dir=str(checkpoint / "assets"), asset_id=ASSET_ID),
        data_transforms=lambda _: transforms.Group(inputs=[DroidInputs(model_type=ModelType.PI05)],
                                                   outputs=[DroidOutputs()]),
    )
    return TrainConfig(name="pi05_fr3_cartesian_base40k_dense_quantization", model=model,
                       data=data, policy_metadata=metadata)


def prepare_pair(record: dict, input_transform, *, device, dtype):
    import torch
    from openpi.models.model import Observation
    data = fixture_helpers().observation_from_fixture(record["sample"])
    processed = input_transform(data)
    def convert(x):
        if isinstance(x, dict):
            return {k: convert(v) for k, v in x.items()}
        return torch.from_numpy(np.array(x, copy=True)).to(device)[None]
    observation = Observation.from_dict(convert(processed))
    # from_dict converts uint8 HWC to float32 CHW; cast only after that conversion.
    observation = observation.replace(images={k: v.to(dtype) for k, v in observation.images.items()},
                                      state=observation.state.to(dtype))
    noise = torch.from_numpy(record["sample"]["noise"].copy()).to(device=device, dtype=dtype)[None]
    return observation, noise


def flatten_pair(observation, noise):
    import torch
    from openpi.models.model import IMAGE_KEYS
    result = (
        torch.cat([observation.images[k] for k in IMAGE_KEYS], dim=1).to(torch.float16),
        torch.stack([observation.image_masks[k] for k in IMAGE_KEYS], dim=1).to(torch.bool),
        observation.tokenized_prompt.to(torch.int64), observation.tokenized_prompt_mask.to(torch.bool),
        observation.state.to(torch.float16), noise.to(torch.float16),
    )
    for name, tensor in zip(INPUT_NAMES, result, strict=True):
        require(tuple(tensor.shape) == INPUT_SHAPES[name], f"Wrong export shape {name}: {tuple(tensor.shape)}")
    return result


def physical_actions(policy, observation, normalized: np.ndarray) -> np.ndarray:
    data = dict(state=observation.state[0].detach().float().cpu().numpy(),
                actions=np.asarray(normalized[0], dtype=np.float32))
    actual = np.asarray(policy._output_transform(data)["actions"], dtype=np.float32)
    require(actual.shape == (HORIZON, PHYSICAL_DIM) and np.isfinite(actual).all(), "Invalid physical Cartesian output")
    return actual


def run_predictions(model, policy, records, transform, *, dtype, num_steps, stage):
    import torch
    actions, normalized, timings = [], [], []
    with torch.no_grad():
        for record in records:
            observation, noise = prepare_pair(record, transform, device=next(model.parameters()).device, dtype=dtype)
            torch.cuda.synchronize()
            started = time.perf_counter()
            value = model.sample_actions(noise.device, observation, noise=noise, num_steps=num_steps)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - started) * 1000)
            value = value.detach().float().cpu().numpy()
            require(value.shape == (1, HORIZON, ACTION_DIM) and np.isfinite(value).all(),
                    f"{stage}: nonfinite or incompatible normalized actions for {record['id']}")
            normalized.append(value[0]); actions.append(physical_actions(policy, observation, value))
    return np.stack(actions), np.stack(normalized), timings


def rescale_language_ffn(model, factor: int = 4) -> dict:
    """Balance an internal GLU product without scaling physical action outputs.

    down(gate(x) * up(x)) == (factor * down.weight) @
    (gate(x) * (up(x) / factor)) + down.bias. A power-of-two
    factor is exact in binary arithmetic except at floating-point boundaries.
    """
    import torch
    require(type(factor) is int and factor in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256),
            "Language FFN scale must be disabled (0/1) or a supported power of two")
    report = dict(enabled=factor > 1, factor=factor, action_scaling=False,
                  equation="up.weight,bias /= factor; down.weight *= factor; gate and down.bias unchanged",
                  reason="Avoid FP16 intermediate GLU overflow before FP8 calibration", layers=[])
    if factor <= 1:
        return report
    require(not hasattr(model, "_base40k_language_ffn_rescale"), "Language FFN rescale was already applied")
    layers = model.paligemma_with_expert.paligemma.language_model.layers
    require(len(layers) == 18, "Expected 18 language layers; action expert must remain unchanged")
    with torch.no_grad():
        for index, layer in enumerate(layers):
            mlp = layer.mlp
            require(not hasattr(mlp, "gateup_proj"), "Fused language gateup needs a separate scaling implementation")
            up, down = mlp.up_proj, mlp.down_proj
            require(up.weight.is_floating_point() and down.weight.dtype == up.weight.dtype,
                    "Expected floating-point language FFN weights with matching precision")
            require(torch.isfinite(up.weight).all().item() and torch.isfinite(down.weight).all().item(),
                    f"Nonfinite source FFN weights at layer {index}")
            down_max = float(down.weight.abs().max().float().item())
            require(down_max * factor <= torch.finfo(down.weight.dtype).max,
                    f"Rescaling would overflow language down projection at layer {index}")
            nonzero = up.weight != 0
            up_max = float(up.weight.abs().max().float().item())
            up.weight.div_(factor)
            new_zeros = int((nonzero & (up.weight == 0)).sum().item())
            del nonzero
            bias_new_zeros = 0
            if up.bias is not None:
                require(torch.isfinite(up.bias).all().item(), f"Nonfinite up bias at layer {index}")
                bias_nonzero = up.bias != 0
                up.bias.div_(factor)
                bias_new_zeros = int((bias_nonzero & (up.bias == 0)).sum().item())
            down.weight.mul_(factor)
            require(torch.isfinite(up.weight).all().item() and torch.isfinite(down.weight).all().item(),
                    f"Rescaled FFN weights became nonfinite at layer {index}")
            report["layers"].append(dict(layer=index, dtype=str(up.weight.dtype),
                up_weight_max_abs_before=up_max, up_weight_max_abs_after=float(up.weight.abs().max().float().item()),
                down_weight_max_abs_before=down_max,
                down_weight_max_abs_after=float(down.weight.abs().max().float().item()),
                up_weight_nonzero_to_zero=new_zeros, up_bias_nonzero_to_zero=bias_new_zeros,
                gate_unchanged=True, down_bias_unchanged=True))
    report["layer_count"] = len(report["layers"])
    report["up_weight_nonzero_to_zero_total"] = sum(x["up_weight_nonzero_to_zero"] for x in report["layers"])
    model._base40k_language_ffn_rescale = report
    return report


def atomic_npz(path: Path, **arrays) -> None:
    """Publish a complete archive before starting another expensive stage."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def atomic_report(path: Path, report: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_prediction_stage(output: Path, label: str, records: list[dict],
                          actions: np.ndarray, normalized: np.ndarray, timings) -> None:
    """Keep physical predictions even if a later calibration/export fails."""
    count = len(records)
    require(actions.shape == (count, HORIZON, PHYSICAL_DIM)
            and normalized.shape == (count, HORIZON, ACTION_DIM), "Invalid completed-stage predictions")
    require(np.isfinite(actions).all() and np.isfinite(normalized).all(), "Nonfinite completed-stage predictions")
    milliseconds = np.asarray(timings, np.float64)
    require(milliseconds.shape == (count,) and np.isfinite(milliseconds).all(), "Invalid completed-stage timings")
    ids = np.asarray([r["id"] for r in records])
    hashes = np.asarray([r["entry"]["noise_sha256"] for r in records])
    splits = np.asarray([r["split"] for r in records])
    evaluation = splits == "evaluation"
    for suffix, selection in (("", np.ones(count, dtype=bool)), ("_evaluation", evaluation)):
        atomic_npz(output / f"{label}{suffix}_predictions.npz", actions=actions[selection],
                   normalized_actions=normalized[selection], timings_ms=milliseconds[selection],
                   fixture_ids=ids[selection], noise_sha256=hashes[selection], splits=splits[selection])


def difference_metrics(reference: np.ndarray, actual: np.ndarray, *, gripper_threshold: float = 0.5) -> dict:
    reference, actual = np.asarray(reference, np.float64), np.asarray(actual, np.float64)
    require(reference.shape == actual.shape and reference.shape[-2:] == (HORIZON, PHYSICAL_DIM), "Incompatible metric tensors")
    require(np.isfinite(reference).all() and np.isfinite(actual).all(), "Nonfinite metric values")
    distance = np.linalg.norm(actual[..., :3] - reference[..., :3], axis=-1) * 1000
    r, a = reference[..., 3:7], actual[..., 3:7]
    rn, an = np.linalg.norm(r, axis=-1), np.linalg.norm(a, axis=-1)
    valid = (rn > 1e-6) & (an > 1e-6)
    dots = np.sum(r[valid] * a[valid], axis=-1) / (rn[valid] * an[valid])
    angles = np.degrees(2 * np.arccos(np.clip(np.abs(dots), 0, 1)))
    delta = actual - reference
    cosine = np.sum(actual * reference) / max(float(np.linalg.norm(actual) * np.linalg.norm(reference)), 1e-15)
    return dict(xyz_mean_mm=float(distance.mean()), xyz_p95_mm=float(np.quantile(distance, .95)),
                xyz_max_mm=float(distance.max()), rotation_mean_deg=float(angles.mean()) if len(angles) else None,
                rotation_p95_deg=float(np.quantile(angles, .95)) if len(angles) else None,
                rotation_max_deg=float(angles.max()) if len(angles) else None,
                near_zero_quaternion_pairs=int(np.count_nonzero(~valid)),
                gripper_max_abs=float(np.max(np.abs(delta[..., 7]))), gripper_threshold=gripper_threshold,
                gripper_threshold_flips=int(np.count_nonzero((actual[..., 7] >= gripper_threshold)
                                                            != (reference[..., 7] >= gripper_threshold))),
                raw_component_rmse=float(np.sqrt(np.mean(delta * delta))), diagnostic_overall_cosine=float(cosine))


def quantizer_coverage(model) -> dict:
    records = []
    groups = {name: dict(modules_with_quantizers=0, enabled_modules=0, enabled_quantizers=0, disabled_quantizers=0)
              for name in ("vision", "action", "language", "embedding_or_lm_head", "other")}
    for name, module in model.named_modules():
        quantizers = {}
        for field in QUANTIZER_FIELDS:
            q = getattr(module, field, None)
            if q is None:
                continue
            enabled = getattr(q, "is_enabled", None)
            if callable(enabled): enabled = enabled()
            if enabled is None and hasattr(q, "_disabled"): enabled = not bool(q._disabled)
            bits = getattr(q, "num_bits", getattr(q, "_num_bits", None))
            entry = dict(enabled=None if enabled is None else bool(enabled), num_bits=repr(bits))
            amax = getattr(q, "_amax", None)
            if amax is not None and hasattr(amax, "detach"):
                values = amax.detach().float().cpu().numpy()
                entry["amax_elements"] = int(values.size)
                entry["amax_all_finite"] = bool(np.isfinite(values).all())
                if values.size and np.isfinite(values).all():
                    entry["amax_min"] = float(values.min()); entry["amax_max"] = float(values.max())
            quantizers[field] = entry
        if quantizers:
            group = quantization_group(name)
            enabled_count = sum(q["enabled"] is True for q in quantizers.values())
            groups[group]["modules_with_quantizers"] += 1
            groups[group]["enabled_modules"] += int(enabled_count > 0)
            groups[group]["enabled_quantizers"] += enabled_count
            groups[group]["disabled_quantizers"] += sum(q["enabled"] is False for q in quantizers.values())
            records.append(dict(module=name, type=type(module).__name__, group=group,
                                enabled=bool(enabled_count), quantizers=quantizers))
    return dict(quantized_module_count=sum(x["enabled"] for x in records), modules_with_quantizers=len(records),
                enabled_quantizer_count=sum(g["enabled_quantizers"] for g in groups.values()),
                group_counts=groups, modules=records)


def verify_scope_coverage(coverage: dict, scope: str) -> None:
    """An excluded language/outlier quantizer must never survive silently."""
    require(coverage["quantized_module_count"] > 0, "No enabled quantized modules were found")
    if scope == "all":
        return
    expected = {"vision", "action"} if scope == "vision_action" else {scope}
    enabled = {group for group, counts in coverage["group_counts"].items() if counts["enabled_quantizers"] > 0}
    require(enabled == expected, f"Quantizer scope leak or missing group: expected {sorted(expected)}, enabled {sorted(enabled)}")
    unknown = [f"{item['module']}.{field}" for item in coverage["modules"]
               for field, q in item["quantizers"].items() if q["enabled"] is None]
    require(not unknown, f"Cannot prove quantizer enabled state: {unknown[:10]}")


@contextmanager
def calibration_input_trace(model):
    """Record references only; synchronize tensors only after an actual failure."""
    state = {}
    handles = []
    if hasattr(model, "named_modules"):
        modules = dict(model.named_modules())
        def remember(name):
            def hook(module, args):
                if args:
                    state.update(quantizer=name, tensor=args[0])
            return hook
        def remember_projection(name):
            layer, field = name.rsplit(".", 1)
            def hook(module, args, output):
                # Keep only the current layer's two outputs, not all 18 layers.
                if state.get("projection_layer") != layer:
                    state["projection_layer"] = layer
                    state["projections"] = {}
                    state["projection_activation"] = getattr(modules.get(layer), "act_fn", None)
                state["projections"][field] = output
            return hook
        for name, module in modules.items():
            if any(base.__name__ == "TensorQuantizer" for base in type(module).__mro__):
                handles.append(module.register_forward_pre_hook(remember(name)))
            if ".language_model.layers." in name and name.endswith((".mlp.gate_proj", ".mlp.up_proj")):
                handles.append(module.register_forward_hook(remember_projection(name)))
    original_prefix = getattr(model, "embed_prefix", None)
    if original_prefix is not None:
        def capture_prefix(self, *args, **kwargs):
            result = original_prefix(*args, **kwargs)
            state["prefix_pad_mask"] = result[1]
            return result
        model.embed_prefix = types.MethodType(capture_prefix, model)
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()
        if original_prefix is not None:
            model.embed_prefix = original_prefix


def calibration_failure_details(trace: dict, *, sample_id: str, error: Exception) -> dict:
    import torch
    result = dict(status="calibration_failed", sample_id=sample_id, error_type=type(error).__name__,
                  error=str(error), last_quantizer=trace.get("quantizer"), robot_connections=0,
                  note="Last observed quantizer input; dynamically created quantizers may not have a pre-hook.")
    tensor = trace.get("tensor")
    if not isinstance(tensor, torch.Tensor):
        result["input_tensor_observed"] = False
        return result
    value = tensor.detach()
    finite = torch.isfinite(value)
    result.update(input_tensor_observed=True, input_shape=list(value.shape), input_dtype=str(value.dtype),
                  input_device=str(value.device), nonfinite_elements=int((~finite).sum().item()),
                  nan_elements=int(torch.isnan(value).sum().item()), inf_elements=int(torch.isinf(value).sum().item()))
    if finite.any().item():
        result["max_finite_abs"] = float(value[finite].abs().max().float().item())
    if value.ndim >= 2:
        bad_rows = ~finite.all(dim=-1)
        indices = torch.nonzero(bad_rows, as_tuple=False)
        result["nonfinite_rows"] = int(indices.shape[0])
        result["first_nonfinite_row_indices"] = indices[:64].cpu().tolist()
        prefix_mask = trace.get("prefix_pad_mask")
        if isinstance(prefix_mask, torch.Tensor):
            result["prefix_pad_mask_shape"] = list(prefix_mask.shape)
            comparable = tuple(prefix_mask.shape) == tuple(bad_rows.shape)
            result["prefix_row_mask_comparable"] = comparable
            if comparable:
                valid = prefix_mask.to(device=value.device, dtype=torch.bool)
                result["nonfinite_valid_prefix_rows"] = int((bad_rows & valid).sum().item())
                result["nonfinite_masked_prefix_rows"] = int((bad_rows & ~valid).sum().item())
                result["first_nonfinite_valid_prefix_indices"] = torch.nonzero(bad_rows & valid)[:64].cpu().tolist()
    projection_layer = trace.get("projection_layer")
    if projection_layer is not None:
        quantizer_layer = str(trace.get("quantizer", "")).split(".down_proj.")[0]
        result["projection_layer"] = projection_layer
        result["projection_layer_matches_failure"] = quantizer_layer == projection_layer
        projections = trace.get("projections", {})
        summaries = {}
        for name, projection in projections.items():
            if not isinstance(projection, torch.Tensor):
                continue
            projection = projection.detach()
            good = torch.isfinite(projection)
            summary = dict(shape=list(projection.shape), dtype=str(projection.dtype),
                           inf_elements=int(torch.isinf(projection).sum().item()),
                           nan_elements=int(torch.isnan(projection).sum().item()))
            if good.any().item():
                summary["max_finite_abs"] = float(projection[good].abs().max().float().item())
            summaries[name] = summary
        result["preceding_projections"] = summaries
        gate, up = projections.get("gate_proj"), projections.get("up_proj")
        if (quantizer_layer == projection_layer and isinstance(gate, torch.Tensor)
                and isinstance(up, torch.Tensor) and tuple(gate.shape) == tuple(up.shape) == tuple(value.shape)):
            positions = torch.nonzero(~finite, as_tuple=False)[:32]
            coordinates = tuple(positions[:, axis] for axis in range(value.ndim))
            gate_values = gate.detach()[coordinates].float()
            up_values = up.detach()[coordinates].float()
            def json_values(x):
                return [float(v) if math.isfinite(float(v)) else str(float(v)) for v in x.cpu().tolist()]
            samples = dict(indices=positions.cpu().tolist(), raw_gate_values=json_values(gate_values),
                           up_values=json_values(up_values))
            activation = trace.get("projection_activation")
            if callable(activation):
                activated = activation(gate_values)
                samples["gate_activation_fp32_values"] = json_values(activated)
                samples["product_fp32_values"] = json_values(activated * up_values)
                samples["activation"] = type(activation).__name__
            result["nonfinite_glu_factor_samples"] = samples
    return result


def build_quantization_config(exporter, options, quant_scope: str) -> dict:
    require(quant_scope in QUANT_SCOPES, f"Unknown quantization scope: {quant_scope}")
    cfg = copy.deepcopy(exporter.mtq.FP8_DEFAULT_CFG)
    cfg["algorithm"] = "max"  # N1100 profile: deterministic amax PTQ, no weight/activation search.
    cfg["quant_cfg"]["nn.Conv2d"] = {"*": {"enable": False}}
    if options.fold_time_constants:
        cfg["quant_cfg"]["*time_mlp*"] = {"enable": False}
        cfg["quant_cfg"]["*norm.dense*"] = {"enable": False}
    if quant_scope != "all":
        # ModelOpt 0.33 accepts callable keys and applies rules in order. This
        # final disable-only rule preserves all original Conv/time/norm/lm-head
        # exclusions while preventing quantizers on unknown/new module names.
        cfg["quant_cfg"][lambda name: not scope_allows_quantization(name, quant_scope)] = {"enable": False}
    return cfg


def strict_quantize(model, exporter, options, records, transform, *, diagnostic_path: Path | None = None,
                    quant_scope: str = "vision_action"):
    import torch
    require(not options.enable_llm_nvfp4, "This profile is FP8-only, NVFP4 is forbidden")
    require(quant_scope in QUANT_SCOPES, f"Unknown quantization scope: {quant_scope}")
    require(quant_scope == "all" or not options.quantize_attention_matmul,
            "Selective FP8 must disable attention-matmul quantization before preparing the model")
    calibration = [x for x in records if x["split"] == "calibration"]
    require(calibration, "No real calibration samples")
    if options.quantize_attention_matmul:
        exporter.replace_attention_with_quantized_version()
    if options.chunked_ae_attention:
        exporter._CHUNKED_STATE["use_quantized_matmul"] = bool(options.quantize_attention_matmul)
    cfg = build_quantization_config(exporter, options, quant_scope)
    seen = []
    def forward_loop(mdl):
        mdl.eval()
        disable_quantizers_outside_scope(mdl, quant_scope)
        with torch.no_grad(), calibration_input_trace(mdl) as trace:
            for record in calibration:
                observation, noise = prepare_pair(record, transform, device=next(mdl.parameters()).device, dtype=torch.float16)
                # Exceptions and invalid outputs abort immediately. No 80% tolerance.
                try:
                    value = mdl.sample_actions(noise.device, observation, noise=noise, num_steps=NUM_STEPS)
                except Exception as error:
                    if diagnostic_path is not None:
                        try:
                            atomic_report(diagnostic_path, calibration_failure_details(trace, sample_id=record["id"], error=error))
                        except Exception as diagnostic_error:
                            print(f"Calibration diagnostic could not be saved: {diagnostic_error}", file=sys.stderr, flush=True)
                    raise
                require(tuple(value.shape) == (1, HORIZON, ACTION_DIM) and torch.isfinite(value).all().item(),
                        f"Calibration failed for {record['id']}")
                seen.append(record["id"])
    model = exporter.mtq.quantize(model, cfg, forward_loop=forward_loop)
    require(set(seen) == {r["id"] for r in calibration}, "Not every real calibration sample was executed")
    disabled_after = disable_quantizers_outside_scope(model, quant_scope)
    scope_coverage = quantizer_coverage(model) if hasattr(model, "named_modules") else None
    if scope_coverage is not None:
        verify_scope_coverage(scope_coverage, quant_scope)
    return model, dict(algorithm="max", required_samples=len(calibration), successful_forwards=len(seen),
                       unique_successful_samples=len(set(seen)), all_forwards_succeeded=True, sample_ids=seen,
                       quant_scope=quant_scope, attention_matmul_fp8=bool(options.quantize_attention_matmul),
                       excluded_quantizers_bypassed_after_calibration=disabled_after,
                       scope_group_counts=scope_coverage["group_counts"] if scope_coverage is not None else None)


def audit_onnx_model(model, *, require_fp8: bool) -> dict:
    from collections import Counter
    counts = Counter(n.op_type for n in model.graph.node)
    tensor_types = {v.name: v.data_type for v in model.graph.initializer}
    fp8_initializers = [v.name for v in model.graph.initializer if v.data_type in FP8_TYPE_IDS]
    for v in (*getattr(model.graph, "value_info", ()), *getattr(model.graph, "input", ()),
              *getattr(model.graph, "output", ())):
        if hasattr(v, "type") and hasattr(v.type, "tensor_type"):
            tensor_types[v.name] = v.type.tensor_type.elem_type
    for n in model.graph.node:
        for a in n.attribute:
            if n.op_type == "Constant" and a.name == "value" and hasattr(a, "t"):
                for output in n.output:
                    tensor_types[output] = a.t.data_type
            if n.op_type == "Cast" and a.name == "to":
                for output in n.output:
                    tensor_types[output] = a.i
    fp8_nodes, fp8_quantize, fp8_dequantize = [], [], []
    for n in model.graph.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        zero_point_type = tensor_types.get(n.input[2]) if len(n.input) > 2 else None
        attrs = {a.name: getattr(a, "i", None) for a in n.attribute}
        if n.op_type == "QuantizeLinear":
            dtype = zero_point_type or attrs.get("output_dtype") or tensor_types.get(n.output[0])
            if dtype is not None:
                tensor_types[n.output[0]] = dtype
        else:
            dtype = zero_point_type or tensor_types.get(n.input[0])
        if dtype in FP8_TYPE_IDS:
            fp8_nodes.append(n.name)
            (fp8_quantize if n.op_type == "QuantizeLinear" else fp8_dequantize).append(n.name)
    fp4 = [n.name for n in model.graph.node if "FP4" in n.op_type.upper() or "NVFP4" in n.name.upper()]
    require(not fp4 and 23 not in tensor_types.values(), "Unexpected FP4 operators/types in FP8-only graph")
    if require_fp8:
        require(counts["QuantizeLinear"] > 0 and counts["DequantizeLinear"] > 0,
                "No actual Q/DQ nodes; a renamed FP16 graph is not an FP8 artifact")
        require(fp8_quantize and fp8_dequantize, "Q/DQ graph has no connected explicit FP8 quantize/dequantize type evidence")
    return dict(nodes=len(model.graph.node), quantize_linear_nodes=counts["QuantizeLinear"],
                dequantize_linear_nodes=counts["DequantizeLinear"], fp8_initializer_count=len(fp8_initializers),
                fp8_typed_qdq_nodes=len(fp8_nodes), fp8_quantize_nodes=len(fp8_quantize),
                fp8_dequantize_nodes=len(fp8_dequantize), fp8_type_evidence=bool(fp8_quantize and fp8_dequantize),
                fp4_operator_count=len(fp4), operator_counts=dict(sorted(counts.items())))


def audit_onnx(path: Path, *, require_fp8: bool = True) -> dict:
    import onnx
    model = onnx.load(str(path), load_external_data=False)
    result = audit_onnx_model(model, require_fp8=require_fp8)
    result["onnx_sha256"] = sha256(path)
    return result


def normalize_exported_fp8(path: Path) -> dict:
    """Normalize ModelOpt's custom FP8 Q/DQ without loading external weights."""
    helper = Path(__file__).with_name("normalize_fp8_onnx.py")
    require(helper.is_file(), "Missing sibling FP8 ONNX normalizer")
    spec = importlib.util.spec_from_file_location("base40k_export_fp8_normalizer", helper)
    normalizer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = normalizer
    spec.loader.exec_module(normalizer)
    return normalizer.run(path, path, inplace=True)


def export_graph(model, exporter, options, trace_inputs, output: Path, *, precision: str,
                 aggregate_external_weights: bool = False) -> Path:
    import torch
    class StaticONNXWrapper(exporter.ONNXWrapper):
        def forward(self, images, img_masks, lang_tokens, lang_masks, state, noise):
            value = super().forward(images, img_masks, lang_tokens, lang_masks, state, noise)
            # Pi05 conditions on tokenized state. The continuous state is used
            # only for its batch shape inside the model, which static tracing
            # can otherwise eliminate from the declared six-input interface.
            # Finite state * 0 is exact and leaves all predictions unchanged.
            return value + state[:, None, :] * 0.0
    folder = output / precision; folder.mkdir(parents=True, exist_ok=False)
    path = folder / f"model_{precision}.onnx"
    with torch.no_grad():
        torch.onnx.export(StaticONNXWrapper(model, NUM_STEPS), trace_inputs, str(path),
                          opset_version=20, do_constant_folding=False,
                          input_names=list(INPUT_NAMES), output_names=["actions"], dynamo=False)
    # The N1100 postprocessor materializes all external weights and rewrites
    # them into a single .data file. TensorRT's file parser accepts the original
    # external layout, so preserve it by default to avoid a second multi-GB
    # weight write and the associated host-memory peak. Its optional AdaRMS
    # constant folding is also skipped in this path; this changes graph layout
    # only, not predictions. Normalization below reads graph metadata only.
    if aggregate_external_weights:
        exporter.postprocess_onnx_model(path, options)
    if precision == "fp8":
        normalize_exported_fp8(path)
    return path


def run(args) -> dict:
    checkpoint = args.checkpoint.resolve(strict=True)
    identity = verify_checkpoint(checkpoint)
    records = load_records(args.fixtures.resolve(strict=True))
    calibrate_only = bool(getattr(args, "calibrate_only", False))
    require(not calibrate_only or args.precision == "fp8", "--calibrate-only requires --precision fp8")
    require(not args.output.exists() or not any(args.output.iterdir()), "Output must be a new or empty artifact directory")
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = getattr(args, "transformers_overlay", None) or checkpoint.parent / "transformers_overlay"
    runtime_overlay = activate_vendor(args.vendor_root, overlay)
    import torch
    import safetensors.torch
    from openpi.policies import policy_config
    from deployment_scripts import pytorch_to_onnx as exporter
    from deployment_scripts.calibration_data import _build_input_transform
    require(torch.cuda.is_available(), "FP8 export requires a CUDA device")
    torch.cuda.set_device(args.device)
    cfg = dense_config(checkpoint, identity["policy_metadata"])
    policy = policy_config.create_trained_policy(cfg, checkpoint, pytorch_device="cpu")
    safetensors.torch.load_model(policy._model, str(checkpoint / "model.safetensors"), strict=True)
    policy._model.to(args.device); policy._model.eval(); policy._pytorch_device = args.device
    model = policy._model
    transform, _ = _build_input_transform(cfg, str(checkpoint))
    quant_scope = getattr(args, "quant_scope", "vision_action")
    require(quant_scope in QUANT_SCOPES, f"Unknown quantization scope: {quant_scope}")
    attention_requested = not args.no_attention_quantization
    options = exporter.ExportOptions(perf_opts=not args.no_perf_opts,
                                     quantize_attention_matmul=bool(attention_requested and quant_scope == "all"),
                                     enable_llm_nvfp4=False)
    # FP32 finite mask follows the N1100 FP16 export fix for fully masked queries.
    def finite_mask(self, mask):
        return torch.where(mask[:, None, :, :], 0.0, -2.3819763e38)
    model._prepare_attention_masks_4d = types.MethodType(finite_mask, model)
    bf16_actions, bf16_norm, bf16_ms = run_predictions(model, policy, records, transform,
                                                     dtype=torch.float32, num_steps=NUM_STEPS, stage="pytorch_dense_bf16")
    save_prediction_stage(args.output, "pytorch_bf16", records, bf16_actions, bf16_norm, bf16_ms)
    progress = dict(status="not_exported", completed_stage="pytorch_bf16", precision=args.precision,
                    quant_scope=quant_scope, attention_matmul_fp8=options.quantize_attention_matmul,
                    checkpoint=str(checkpoint), deployment_accepted=False, robot_connections=0, camera_connections=0)
    atomic_report(args.output / "report.json", progress)
    model = exporter._prepare_model_for_export(model, "fp16", options, num_steps=NUM_STEPS)
    ffn_rescale = rescale_language_ffn(model, getattr(args, "language_ffn_rescale", 4))
    policy._model = model
    trace_obs, trace_noise = prepare_pair(records[0], transform, device=args.device, dtype=torch.float16)
    trace_inputs = flatten_pair(trace_obs, trace_noise)
    fp16_actions, fp16_norm, fp16_ms = run_predictions(model, policy, records, transform,
                                                     dtype=torch.float16, num_steps=NUM_STEPS, stage="pytorch_export_fp16")
    save_prediction_stage(args.output, "pytorch_fp16", records, fp16_actions, fp16_norm, fp16_ms)
    progress["completed_stage"] = "pytorch_fp16"
    progress["language_ffn_rescale"] = ffn_rescale
    atomic_report(args.output / "report.json", progress)
    paths = {}
    if args.export_fp16 and not calibrate_only:
        paths["fp16"] = str(export_graph(model, exporter, options, trace_inputs, args.output, precision="fp16",
                                         aggregate_external_weights=bool(getattr(args, "aggregate_external_weights", False))))
    calibration = None
    if args.precision == "fp8":
        model, calibration = strict_quantize(model, exporter, options, records, transform,
                                            diagnostic_path=args.output / "calibration_failure.json", quant_scope=quant_scope)
        policy._model = model
        fp8_actions, fp8_norm, fp8_ms = run_predictions(model, policy, records, transform,
                                                     dtype=torch.float16, num_steps=NUM_STEPS, stage="fp8_qdq")
        save_prediction_stage(args.output, "fp8_qdq", records, fp8_actions, fp8_norm, fp8_ms)
        coverage = quantizer_coverage(model)
        require(coverage["quantized_module_count"] > 0, "No quantized modules were found")
    else:
        fp8_actions, fp8_norm, fp8_ms = fp16_actions, fp16_norm, fp16_ms
        coverage = dict(quantized_module_count=0, modules=[])
    arrays = dict(sample_ids=np.asarray([r["id"] for r in records]), splits=np.asarray([r["split"] for r in records]),
                  noise_sha256=np.asarray([r["entry"]["noise_sha256"] for r in records]),
                  noise=np.stack([r["sample"]["noise"] for r in records]),
                  pytorch_bf16_actions=bf16_actions, pytorch_fp16_actions=fp16_actions,
                  fp8_qdq_actions=fp8_actions, pytorch_bf16_normalized=bf16_norm,
                  pytorch_fp16_normalized=fp16_norm, fp8_qdq_normalized=fp8_norm)
    atomic_npz(args.output / "predictions.npz", **arrays)
    # Independent archives were saved immediately after each completed stage;
    # cache and metrics must likewise survive a later large ONNX export failure.
    evaluation = np.asarray([r["split"] == "evaluation" for r in records])
    cache = {name: [] for name in INPUT_NAMES}
    for record in records:
        observation, noise = prepare_pair(record, transform, device=args.device, dtype=torch.float16)
        for name, tensor in zip(INPUT_NAMES, flatten_pair(observation, noise), strict=True):
            cache[name].append(tensor[0].detach().cpu().numpy())
    cache = {name: np.stack(value) for name, value in cache.items()}
    zero = physical_actions(policy, trace_obs, np.zeros((1, HORIZON, ACTION_DIM), np.float32))
    one = physical_actions(policy, trace_obs, np.ones((1, HORIZON, ACTION_DIM), np.float32))
    atomic_npz(args.output / "engine_validation_inputs.npz", **cache,
                        sample_ids=arrays["sample_ids"], splits=arrays["splits"], noise_sha256=arrays["noise_sha256"],
                        expected_fp8_normalized=fp8_norm, expected_fp16_normalized=fp16_norm,
                        expected_fp8_actions=fp8_actions, expected_fp16_actions=fp16_actions,
                        action_unnormalize_scale=(one - zero)[0], action_unnormalize_bias=zero[0])
    report = dict(status="not_exported", created_at_utc=datetime.now(timezone.utc).isoformat(),
                  completed_stage="fp8_qdq" if args.precision == "fp8" else "pytorch_fp16",
                  export_pending=[args.precision],
                  initializer="pi05_base", checkpoint=str(checkpoint), model_sha256=sha256(checkpoint / "model.safetensors"),
                  **identity, fixture_manifest_sha256=sha256(args.fixtures / "manifest.json"),
                  transformers_overlay=str(overlay), transformers_overlay_manifest=runtime_overlay,
                  precision=args.precision, action_horizon=HORIZON, internal_action_dim=ACTION_DIM,
                  physical_action_dim=PHYSICAL_DIM, max_token_len=TOKEN_LENGTH, num_denoise_steps=NUM_STEPS,
                  fixed_input_shapes={k: list(v) for k,v in INPUT_SHAPES.items()},
                  calibration=calibration, no_dummy_calibration=True, nvfp4_enabled=False,
                  onnx_export_requested=not calibrate_only,
                  quant_scope=quant_scope,
                  options=dict(perf_opts=options.perf_opts, attention_matmul_fp8=options.quantize_attention_matmul,
                               attention_matmul_quantization_requested=attention_requested,
                               selective_scope_forced_attention_fp16=quant_scope != "all",
                               suffix_attention_fp16=options.suffix_attn_fp16, conv2d_quantized=False,
                               onnx_do_constant_folding=False,
                               onnx_preserve_external_layout=not bool(getattr(args, "aggregate_external_weights", False)),
                               onnx_aggregate_external_weights=bool(getattr(args, "aggregate_external_weights", False)),
                               onnx_adarms_constant_folding_applied=bool(getattr(args, "aggregate_external_weights", False)
                                                                        and options.fold_adaln_dense)),
                  language_ffn_rescale=ffn_rescale,
                  onnx_paths=paths, onnx_audit=None, quantization_coverage=coverage,
                  metrics_evaluation=dict(
                      bf16_to_export_fp16=difference_metrics(bf16_actions[evaluation], fp16_actions[evaluation], gripper_threshold=args.gripper_threshold),
                      fp16_to_fp8_qdq=difference_metrics(fp16_actions[evaluation], fp8_actions[evaluation], gripper_threshold=args.gripper_threshold),
                      bf16_to_fp8_qdq=difference_metrics(bf16_actions[evaluation], fp8_actions[evaluation], gripper_threshold=args.gripper_threshold)),
                  timings_ms=dict(bf16=bf16_ms, fp16=fp16_ms, fp8_qdq=fp8_ms),
                  deployment_accepted=False, deployment_acceptance_note="Candidate only; no millimeter/angle acceptance threshold or task-success claim is inferred from cosine.",
                  robot_connections=0, camera_connections=0)
    atomic_report(args.output / "report.json", report)
    if calibrate_only:
        report.update(status="calibrated_not_exported", export_pending=[])
        atomic_report(args.output / "report.json", report)
        return report
    # Quantization and numerical comparison do not imply a successfully exported
    # graph. Update the status only after the final graph and audit both exist.
    if args.precision not in paths:
        paths[args.precision] = str(export_graph(model, exporter, options, trace_inputs,
                                               args.output, precision=args.precision,
                                               aggregate_external_weights=bool(getattr(args, "aggregate_external_weights", False))))
    audit = audit_onnx(Path(paths[args.precision]), require_fp8=args.precision == "fp8")
    report.update(status="exported", completed_stage="onnx_audited", export_pending=[],
                  onnx_paths=paths, onnx_audit=audit,
                  onnx_normalization_report=(str(Path(paths[args.precision]).with_suffix(".onnx.normalization.json"))
                                             if args.precision == "fp8" else None),
                  exported_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_report(args.output / "report.json", report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vendor-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--transformers-overlay", type=Path,
                   help="Independent Transformers 4.53.2 overlay; defaults to checkpoint.parent/transformers_overlay")
    p.add_argument("--precision", choices=("fp8", "fp16"), default="fp8")
    p.add_argument("--quant-scope", choices=QUANT_SCOPES, default="vision_action",
                   help="Selective FP8 linear groups; selective profiles keep language/embeddings/lm_head and attention matmuls FP16")
    p.add_argument("--calibration-algorithm", choices=("max",), default="max",
                   help="N1100 FP8 amax PTQ; NVFP4/INT8 algorithms are outside this profile")
    p.add_argument("--export-fp16", action="store_true")
    external_layout = p.add_mutually_exclusive_group()
    external_layout.add_argument("--preserve-external-layout", dest="aggregate_external_weights", action="store_false",
                                 help="Keep Torch's external weight files without materializing/repacking them (default)")
    external_layout.add_argument("--aggregate-external-weights", dest="aggregate_external_weights", action="store_true",
                                 help="Use N1100's RAM-heavy postprocessor to fold AdaRMS constants and repack one .data file")
    p.set_defaults(aggregate_external_weights=False)
    p.add_argument("--calibrate-only", action="store_true",
                   help="Screen scope accuracy with full real PTQ/predictions/cache/report, without writing any ONNX")
    p.add_argument("--no-perf-opts", action="store_true")
    p.add_argument("--no-attention-quantization", action="store_true")
    p.add_argument("--language-ffn-rescale", type=int, choices=(0, 1, 2, 4, 8, 16, 32, 64, 128, 256), default=4,
                   help="Internal GLU power-of-two balancing to avoid FP16 overflow; 0/1 disables, never scales actions")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gripper-threshold", type=float, default=0.5)
    args = p.parse_args()
    try:
        report = run(args)
        print(json.dumps({k: report[k] for k in ("status", "precision", "onnx_paths", "onnx_audit", "metrics_evaluation")}, indent=2))
    except Exception as error:
        args.output.mkdir(parents=True, exist_ok=True)
        failure = dict(status="failed", error_type=type(error).__name__, error=str(error), robot_connections=0)
        (args.output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
