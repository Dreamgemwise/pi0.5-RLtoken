#!/usr/bin/env python3
"""Build a static base40k FP8 TensorRT engine and optionally check golden inputs.

No robot/camera imports. Strong typing preserves explicit ONNX Q/DQ precision;
no FP16 flag is used to relabel an unquantized model as FP8.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

_spec = importlib.util.spec_from_file_location("base40k_quant_export_runtime", Path(__file__).with_name("export_fp8.py"))
_export = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _export
_spec.loader.exec_module(_export)
INPUT_SHAPES, INPUT_NAMES = _export.INPUT_SHAPES, _export.INPUT_NAMES
require, sha256 = _export.require, _export.sha256
INPUT_DTYPES = {"images": np.dtype("float16"), "img_masks": np.dtype("bool"),
                "lang_tokens": np.dtype("int64"), "lang_masks": np.dtype("bool"),
                "state": np.dtype("float16"), "noise": np.dtype("float16")}
OUTPUT_SHAPE = (1, 50, 32)


def expected_trt_input_types(trt) -> dict:
    return {"images": trt.float16, "img_masks": trt.bool, "lang_tokens": trt.int64,
            "lang_masks": trt.bool, "state": trt.float16, "noise": trt.float16}


def validate_static_shapes(shapes: dict[str, tuple[int, ...]], output_shape: tuple[int, ...]) -> None:
    require(set(shapes) == set(INPUT_NAMES), f"Unexpected engine inputs: {sorted(shapes)}")
    for name, wanted in INPUT_SHAPES.items():
        require(tuple(shapes[name]) == wanted, f"Expected static {name}{wanted}, found {tuple(shapes[name])}")
    require(tuple(output_shape) == OUTPUT_SHAPE, f"Expected static actions{OUTPUT_SHAPE}")


def load_validation_cache(path: Path, *, precision: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    required = {*INPUT_NAMES, "sample_ids", "splits", "noise_sha256", f"expected_{precision}_normalized",
                f"expected_{precision}_actions", "action_unnormalize_scale", "action_unnormalize_bias"}
    require(required.issubset(arrays), f"Incomplete validation cache: {sorted(required - arrays.keys())}")
    ids = arrays["sample_ids"]
    require(ids.ndim == 1 and len(ids) > 0 and len(set(ids.tolist())) == len(ids), "Invalid validation sample IDs")
    n = len(ids)
    require(arrays["splits"].shape == (n,) and np.isin(arrays["splits"], ["calibration", "evaluation"]).all(),
            "Invalid validation split labels")
    require(np.any(arrays["splits"] == "evaluation"), "No evaluation samples in validation cache")
    require(arrays["noise_sha256"].shape == (n,) and all(len(str(x)) == 64 for x in arrays["noise_sha256"]),
            "Incomplete fixed-noise hashes")
    for name, shape in INPUT_SHAPES.items():
        array = arrays[name]
        require(array.shape == (n, *shape[1:]) and array.dtype == INPUT_DTYPES[name], f"Invalid {name} validation data")
        require(np.isfinite(array).all(), f"Nonfinite {name} validation data")
    for index, digest in enumerate(arrays["noise_sha256"]):
        noise = np.ascontiguousarray(arrays["noise"][index].astype(np.float32))
        require(hashlib.sha256(noise.view(np.uint8)).hexdigest() == str(digest),
                f"Cached noise differs from its real fixture hash: {ids[index]}")
    for suffix, shape in (("normalized", (n, 50, 32)), ("actions", (n, 50, 8))):
        array = arrays[f"expected_{precision}_{suffix}"]
        require(array.shape == shape and np.isfinite(array).all(), f"Invalid expected {suffix}")
    for key in ("action_unnormalize_scale", "action_unnormalize_bias"):
        require(arrays[key].shape == (8,) and np.isfinite(arrays[key]).all(), f"Invalid {key}")
    return arrays


def validate_engine(engine, trt, torch, arrays: dict, *, precision: str, output: Path,
                    gripper_threshold: float) -> dict:
    """Execute the serialized engine against exact real-image/token/noise inputs."""
    inputs = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
              if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT]
    outputs = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
               if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]
    require(outputs == ["actions"], f"Unexpected engine outputs: {outputs}")
    validate_static_shapes({name: tuple(engine.get_tensor_shape(name)) for name in inputs},
                           tuple(engine.get_tensor_shape("actions")))
    for name, dtype in expected_trt_input_types(trt).items():
        require(engine.get_tensor_dtype(name) == dtype, f"Unexpected TensorRT dtype for {name}")
    context = engine.create_execution_context()
    require(context is not None, "Unable to create TensorRT execution context")
    output_type = engine.get_tensor_dtype("actions")
    if output_type == trt.float16:
        dtype = torch.float16
    elif output_type == trt.float32:
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported actions output dtype: {output_type}")
    predicted, milliseconds = [], []
    stream = torch.cuda.current_stream()
    for index in range(len(arrays["sample_ids"])):
        tensors = {name: torch.from_numpy(np.ascontiguousarray(arrays[name][index:index + 1])).cuda()
                   for name in INPUT_NAMES}
        result = torch.empty(OUTPUT_SHAPE, device="cuda", dtype=dtype)
        for name, tensor in {**tensors, "actions": result}.items():
            require(context.set_tensor_address(name, tensor.data_ptr()), f"Unable to bind {name}")
        stream.synchronize()
        started = time.perf_counter()
        require(context.execute_async_v3(stream.cuda_stream), f"TensorRT execution failed at sample {index}")
        stream.synchronize()
        milliseconds.append((time.perf_counter() - started) * 1000)
        predicted.append(result[0].float().cpu().numpy())
    predicted = np.stack(predicted)
    require(np.isfinite(predicted).all(), "Engine produced nonfinite actions")
    physical = predicted[..., :8] * arrays["action_unnormalize_scale"] + arrays["action_unnormalize_bias"]
    expected = arrays[f"expected_{precision}_normalized"]
    delta = predicted.astype(np.float64) - expected.astype(np.float64)
    evaluation = arrays["splits"] == "evaluation"
    evaluation_output = output.with_name(output.stem + "_evaluation" + output.suffix)
    require(not output.exists() and not evaluation_output.exists(), "Prediction archive already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, actions=physical.astype(np.float32), normalized_actions=predicted,
                        fixture_ids=arrays["sample_ids"], noise_sha256=arrays["noise_sha256"],
                        splits=arrays["splits"], timings_ms=np.asarray(milliseconds))
    np.savez_compressed(evaluation_output, actions=physical[evaluation].astype(np.float32),
                        fixture_ids=arrays["sample_ids"][evaluation], noise_sha256=arrays["noise_sha256"][evaluation],
                        splits=arrays["splits"][evaluation])
    return dict(status="executed", samples=len(predicted), evaluation_samples=int(evaluation.sum()),
                prediction_archive=str(output), evaluation_prediction_archive=str(evaluation_output),
                normalized_rmse=float(np.sqrt(np.mean(delta * delta))),
                normalized_max_abs=float(np.max(np.abs(delta))),
                evaluation_physical_error=_export.difference_metrics(
                    arrays[f"expected_{precision}_actions"][evaluation], physical[evaluation],
                    gripper_threshold=gripper_threshold), timings_ms=milliseconds,
                deployment_accepted=False)


def run(args) -> dict:
    require(args.onnx.is_file(), "Missing ONNX artifact")
    require(not args.output.exists(), "Engine output already exists; choose a new filename")
    require(args.workspace_mib > 0 and 0 <= args.optimization_level <= 5, "Invalid builder limits")
    audit = _export.audit_onnx(args.onnx, require_fp8=args.precision == "fp8")
    if args.precision == "fp16":
        require(audit["quantize_linear_nodes"] == audit["dequantize_linear_nodes"] == 0,
                "FP16 baseline must be an unquantized graph")
    arrays = load_validation_cache(args.validation_cache, precision=args.precision) if args.validation_cache else None
    import tensorrt as trt
    import torch
    require(torch.cuda.is_available(), "TensorRT build requires a CUDA device")
    torch.cuda.set_device(args.device)
    device = torch.cuda.current_device()
    cc = torch.cuda.get_device_capability(device)
    actual_sm = int(f"{cc[0]}{cc[1]}")
    if args.expected_sm is not None:
        require(actual_sm == args.expected_sm, f"Requested SM{args.expected_sm}; current GPU is SM{actual_sm}")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    require(hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"), "TensorRT STRONGLY_TYPED is required")
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    require(hasattr(parser, "parse_from_file"), "TensorRT file parser with external ONNX data support is required")
    if not parser.parse_from_file(str(args.onnx.resolve())):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise ValueError("TensorRT ONNX parse failed:\n" + "\n".join(errors))
    require(network.num_outputs == 1 and network.get_output(0).name == "actions", "Expected only actions output")
    validate_static_shapes({network.get_input(i).name: tuple(network.get_input(i).shape)
                            for i in range(network.num_inputs)}, tuple(network.get_output(0).shape))
    input_types = expected_trt_input_types(trt)
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        require(tensor.dtype == input_types[tensor.name], f"Unexpected ONNX input dtype for {tensor.name}: {tensor.dtype}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mib * 1024 * 1024)
    config.builder_optimization_level = args.optimization_level
    if args.hardware_compatibility == "same_compute_capability":
        require(hasattr(trt.HardwareCompatibilityLevel, "SAME_COMPUTE_CAPABILITY"),
                "Installed TensorRT cannot target SAME_COMPUTE_CAPABILITY")
        config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.SAME_COMPUTE_CAPABILITY
    # Explicit Q/DQ plus STRONGLY_TYPED controls precision. FP16/FP8 BuilderFlags
    # are forbidden here: they neither prove FP8 quantization nor permit strong typing.
    started = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    require(serialized is not None, "TensorRT failed to build an engine")
    build_ms = (time.perf_counter() - started) * 1000
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    require(not temporary.exists(), "Temporary output exists; inspect the earlier failed build")
    temporary.write_bytes(bytes(serialized)); temporary.replace(args.output)
    validation = None
    if arrays is not None:
        validation_path = args.validation_output or args.output.with_suffix(".predictions.npz")
        require(not validation_path.exists(), "Validation output already exists")
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized)
        require(engine is not None, "Cannot deserialize the engine just built")
        validation = validate_engine(engine, trt, torch, arrays, precision=args.precision,
                                     output=validation_path, gripper_threshold=args.gripper_threshold)
    report = dict(status="built", created_at_utc=datetime.now(timezone.utc).isoformat(),
                  precision=args.precision, source_onnx=str(args.onnx), source_onnx_audit=audit,
                  engine=str(args.output), engine_sha256=sha256(args.output), engine_bytes=args.output.stat().st_size,
                  tensorrt_version=trt.__version__, gpu_name=torch.cuda.get_device_name(device),
                  sm=actual_sm, torch_cuda_version=torch.version.cuda, strong_typing=True,
                  hardware_compatibility=args.hardware_compatibility, batch_size=1,
                  fixed_input_shapes={k: list(v) for k, v in INPUT_SHAPES.items()}, output_shape=list(OUTPUT_SHAPE),
                  workspace_mib=args.workspace_mib, optimization_level=args.optimization_level,
                  build_ms=build_ms, validation=validation, deployment_accepted=False,
                  robot_connections=0, camera_connections=0)
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--precision", choices=("fp8", "fp16"), default="fp8")
    p.add_argument("--workspace-mib", type=int, default=8192)
    p.add_argument("--optimization-level", type=int, default=3)
    p.add_argument("--hardware-compatibility", choices=("none", "same_compute_capability"), default="none")
    p.add_argument("--expected-sm", type=int, default=120,
                   help="Fail on a different GPU architecture; the local RTX 5090 is SM120")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--validation-cache", type=Path)
    p.add_argument("--validation-output", type=Path)
    p.add_argument("--gripper-threshold", type=float, default=.5)
    args = p.parse_args()
    report = run(args)
    print(json.dumps({k: report[k] for k in ("status", "engine", "sm", "validation")}, indent=2))


if __name__ == "__main__":
    main()
