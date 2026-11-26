#!/usr/bin/env python3
"""CPU-only, bounded-memory LoRA folding and strict base40k Torch conversion.

This tool preserves the source checkpoint.  Dense folding uses the BF16 source
weights AND BF16 adapters used by policy_config.create_trained_policy.  Its
algebraic layer checks do not claim complete policy parity across runtimes.
"""
from __future__ import annotations

import argparse
import ast
import base64
from dataclasses import dataclass, fields
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import tensorstore as ts


CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"
ASSET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
PREFIX = "params.PaliGemma.llm.layers."
ATTENTION_OUTPUT_WEIGHT = PREFIX + "attn.attn_vec_einsum.w.value"
PAIRS = {
    ATTENTION_OUTPUT_WEIGHT:
        (PREFIX + "attn.attn_vec_einsum.lora_a.value", PREFIX + "attn.attn_vec_einsum.lora_b.value"),
    PREFIX + "attn.kv_einsum.w.value":
        (PREFIX + "attn.kv_einsum.lora_a.value", PREFIX + "attn.kv_einsum.lora_b.value"),
    PREFIX + "attn.q_einsum.w.value":
        (PREFIX + "attn.q_einsum.lora_a.value", PREFIX + "attn.q_einsum.lora_b.value"),
    PREFIX + "mlp.gating_einsum.value":
        (PREFIX + "mlp.gating_einsum_lora_a.value", PREFIX + "mlp.gating_einsum_lora_b.value"),
    PREFIX + "mlp.linear.value":
        (PREFIX + "mlp.linear_lora_a.value", PREFIX + "mlp.linear_lora_b.value"),
}
EXPECTED = {
    "action_space": "absolute_cartesian_pose", "initialization_model": "pi05_base",
    "action_horizon": 50, "action_dim": 8, "rtc_enabled": False,
    "base_frame": "fr3_link0", "target_frame": "fr3_link8", "position_units": "m",
    "orientation": "quaternion_xyzw", "gripper_convention": "closed_fraction",
    "training_recipe": "cartesian_flange_vision_full_action_full_language_lora_40k",
    "training_image_encoder_full": True, "training_action_expert_full": True,
    "training_language_backbone_frozen": True, "image_lora_rank": 0,
    "language_lora_rank": 16, "optimizer_updates": 40000,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cpu_only():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def emit(event, **values):
    print(json.dumps(dict(event=event, **values)), flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def json_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def update_array_hash(digest, value):
    digest.update(np.ascontiguousarray(value).view(np.uint8).tobytes())


def kv_spec(params):
    return {"driver": "ocdbt", "base": {"driver": "file", "path": str(params) + "/"}}


def array_handle(checkpoint, name, context):
    return ts.open(dict(driver="zarr", kvstore=kv_spec(checkpoint / "params"), path=name + "/"),
                   open=True, context=context).result()


def array_metadata(checkpoint):
    metadata = json.loads((checkpoint / "params/_METADATA").read_text())
    return metadata, {".".join(ast.literal_eval(key)): key for key in metadata["tree_metadata"]}


def source_contract(source):
    require(source.is_dir() and source.name == "39999", "Expected the original final checkpoint 39999")
    metadata = json.loads((source / "assets/conversion_policy_metadata.json").read_text())
    for key, value in EXPECTED.items():
        require(type(metadata.get(key)) is type(value) and metadata[key] == value,
                f"Wrong source model contract: {key}")
    for key, value in {"policy_dt": 1 / 15, "action_dt": 1 / 15,
                       "joint7_input_offset_rad": float(np.float32(np.pi / 4)),
                       "joint7_output_offset_rad": 0.0}.items():
        actual = metadata.get(key)
        require(type(actual) in (float, int) and math.isclose(actual, value, rel_tol=0, abs_tol=1e-8),
                f"Wrong source coordinate/clock: {key}")
    commit = json.loads((source / "_CHECKPOINT_METADATA").read_text())
    require(bool(commit.get("commit_timestamp_nsecs")), "Source checkpoint is not committed")
    tree, names = array_metadata(source)
    lora = {name for name in names if "lora" in name}
    expected_lora = {name for pair in PAIRS.values() for name in pair}
    require(len(names) == 61 and lora == expected_lora and set(PAIRS).issubset(names),
            "Expected 61 arrays and exactly five rank16 language LoRA pairs")
    require((source / "assets" / ASSET_ID / "norm_stats.json").is_file(), "Missing source H50 normalization")
    return tree, names


def iter_c_slices(shape, max_bytes=32 << 20, itemsize=4):
    """Yield bounded slices in C order, including tensors with huge first rows."""
    shape = tuple(shape)
    require(max_bytes >= itemsize and all(d > 0 for d in shape), "Invalid chunk bound or tensor shape")
    if not shape:
        yield ()
        return
    def recurse(prefix, dims):
        row_bytes = math.prod(dims[1:]) * itemsize
        if row_bytes <= max_bytes:
            rows = max(1, max_bytes // row_bytes)
            for start in range(0, dims[0], rows):
                yield prefix + (slice(start, min(start + rows, dims[0])),) + (slice(None),) * (len(dims) - 1)
        else:
            for index in range(dims[0]):
                yield from recurse(prefix + (index,), dims[1:])
    yield from recurse((), shape)


def error_metrics(reference, actual):
    reference, actual = reference.astype(np.float64), actual.astype(np.float64)
    delta = actual - reference
    return dict(relative_l2=float(np.linalg.norm(delta.ravel()) / max(np.linalg.norm(reference.ravel()), 1e-12)),
                max_abs=float(np.max(np.abs(delta))), rmse=float(np.sqrt(np.mean(delta * delta))))


def _merge_canonical_block(weight, a, b, *, seed=7):
    """Fold canonical FP32 factors, retaining reductions before BF16 storage."""
    require(weight.ndim == a.ndim == b.ndim == 2, "Merge expects matrix blocks")
    require(weight.shape[0] == a.shape[0] and weight.shape[1] == b.shape[1]
            and a.shape[1] == b.shape[0] == 16, "LoRA rank16/shape mismatch")
    require(all(x.dtype == np.float32 for x in [weight, a, b]), "Expected canonical FP32 factors")
    require(all(np.isfinite(x).all() for x in [weight, a, b]), "Nonfinite source matrix")
    x = np.random.default_rng(seed).standard_normal((2, weight.shape[0])).astype(np.float32)
    reference = x @ weight + (x @ a) @ b
    update = a @ b
    nonzero = bool(np.any(update))
    weight += update
    del update
    algebra = error_metrics(reference, x @ weight)
    require(algebra["relative_l2"] <= 1e-5, f"FP32 folding algebra check failed: {algebra}")
    stored = weight.astype(ml_dtypes.bfloat16)
    rounding = error_metrics(reference, x @ stored.astype(np.float32))
    require(rounding["relative_l2"] <= 0.01, f"BF16 folding block error exceeds 1%: {rounding}")
    return stored, dict(fp32_algebra=algebra, bf16_rounding=rounding, nonzero_update=nonzero,
                        effective_scale=1.0, rank=16,
                        note="Matrix-block algebra test; not BF16 branch execution or complete policy parity")


def merge_block(weight, a, b, *, seed=7):
    """Fold ordinary canonical BF16 factors without changing branch axes."""
    canonical = [x.astype(ml_dtypes.bfloat16).astype(np.float32) for x in (weight, a, b)]
    return _merge_canonical_block(*canonical, seed=seed)


def merge_attention_output_block(weight, a, b_all_heads, *, seed=7):
    """Match native output-LoRA's reduction of N in BOTH einsums.

    Native `_make_lora_eqns('BTNH,NHD->BTD')` produces
    `BTNH,NHL->BTL` followed by `BTL,NLD->BTD`.  The intermediate
    has no head axis; the equivalent update for input head n is therefore
    A[n] @ sum_m(B[m]), not A[n] @ B[n].  Sum canonical BF16 factors in
    FP32 without an extra BF16 cast before forming the dense update.
    """
    require(b_all_heads.ndim == 3 and b_all_heads.shape[0] > 0,
            "Output LoRA requires all source B heads")
    canonical_weight = weight.astype(ml_dtypes.bfloat16).astype(np.float32)
    canonical_a = a.astype(ml_dtypes.bfloat16).astype(np.float32)
    canonical_b = b_all_heads.astype(ml_dtypes.bfloat16).astype(np.float32)
    require(np.isfinite(canonical_b).all(), "Nonfinite output LoRA factor")
    effective_b = canonical_b.sum(axis=0, dtype=np.float32)
    stored, report = _merge_canonical_block(canonical_weight, canonical_a, effective_b, seed=seed)
    report.update(native_lora_equations=["BTNH,NHL->BTL", "BTL,NLD->BTD"],
                  factor_b_reduction="sum_all_heads_after_canonical_bf16_cast_in_fp32",
                  factor_b_heads=int(b_all_heads.shape[0]))
    return stored, report


def hash_array(handle, max_bytes):
    raw, canonical = hashlib.sha256(), hashlib.sha256()
    for selection in iter_c_slices(handle.shape, max_bytes, handle.dtype.numpy_dtype.itemsize):
        value = handle[selection].read().result()
        require(np.isfinite(value).all(), "Nonfinite source parameter")
        update_array_hash(raw, value)
        update_array_hash(canonical, value.astype(ml_dtypes.bfloat16))
    return raw.hexdigest(), canonical.hexdigest()


def bounded_output_chunks(shape, *, output_chunk_bytes, max_chunk_bytes, source_itemsize, matrix=False):
    """Choose C-contiguous output slabs so every chunk is written only once.

    Matrix folding keeps all leading layer/head axes at one, so one block is a
    two-dimensional A@B.  When even a full row exceeds the budget, row size is
    one and the last axis is split; the resulting traversal is still C order.
    """
    shape = tuple(int(d) for d in shape)
    require(all(d > 0 for d in shape), "Invalid output shape")
    require(isinstance(output_chunk_bytes, int) and output_chunk_bytes > 0
            and isinstance(max_chunk_bytes, int) and max_chunk_bytes > 0
            and isinstance(source_itemsize, int) and source_itemsize > 0, "Invalid output chunk bounds")
    require(not matrix or len(shape) >= 2, "Matrix folding requires at least two axes")
    # Targets are BF16; a folding update is FP32, while unchanged arrays need
    # only their source representation in the bounded read buffer.
    elements = min(output_chunk_bytes // 2, max_chunk_bytes // (4 if matrix else source_itemsize))
    require(elements >= 1, "Chunk bound cannot fit one element")
    chunks = [1] * len(shape)
    first_axis = max(0, len(shape) - 2) if matrix else 0
    for axis in range(len(shape) - 1, first_axis - 1, -1):
        chunks[axis] = min(shape[axis], elements)
        elements //= chunks[axis]
        if chunks[axis] < shape[axis]:
            break
    return tuple(chunks)


def output_chunk_slices(shape, chunks, *, matrix=False):
    """Visit each output chunk exactly once, in canonical C byte order."""
    shape, chunks = tuple(shape), tuple(chunks)
    require(len(shape) == len(chunks) and all(0 < c <= s for s, c in zip(shape, chunks, strict=True)),
            "Invalid output chunk shape")
    grid = tuple((s + c - 1) // c for s, c in zip(shape, chunks, strict=True))
    for coordinate in np.ndindex(grid):
        selection = tuple(slice(i * c, min((i + 1) * c, s))
                          for i, s, c in zip(coordinate, shape, chunks, strict=True))
        if matrix:
            require(len(shape) >= 2 and all(c == 1 for c in chunks[:-2]), "Matrix leading chunks must be one")
            selection = tuple(x.start for x in selection[:-2]) + selection[-2:]
        yield selection


def fold_checkpoint(source, output, *, max_chunk_bytes=32 << 20, cache_bytes=32 << 20,
                    output_chunk_bytes=32 << 20):
    cpu_only()
    require(isinstance(cache_bytes, int) and cache_bytes >= 1 << 20, "Cache bound must be at least 1 MiB")
    require(isinstance(max_chunk_bytes, int) and max_chunk_bytes > 0, "Chunk bound must be positive")
    require(isinstance(output_chunk_bytes, int) and output_chunk_bytes >= 0, "Output chunk bound must be nonnegative")
    source, output = source.resolve(strict=True), output.resolve()
    require(output != source and not output.is_relative_to(source), "Output must be separate from source")
    tree, names = source_contract(source)
    require(not output.exists(), f"Refusing existing dense checkpoint: {output}")
    output.mkdir(parents=True)
    params = output / "params"; params.mkdir()
    source_files = {}
    for p in sorted(source.rglob("*")):
        if p.is_file():
            require(not p.is_symlink(), "Source checkpoint symlinks are unsupported")
            source_files[p.relative_to(source).as_posix()] = dict(size=p.stat().st_size, sha256=sha256_file(p))
    context = ts.Context({"cache_pool": {"total_bytes_limit": cache_bytes}})
    source_kv = ts.KvStore.open(kv_spec(source / "params"), context=context).result()
    report = dict(source=str(source), output=str(output), source_arrays=61, output_arrays=51,
                  source_files=source_files, arrays=[], adapters=[], merged=[], complete=False,
                  canonical_source_precision="bfloat16", factor_precision="bfloat16_before_FP32_fold",
                  full_policy_parity_tested=False, max_chunk_bytes=max_chunk_bytes, cache_bytes=cache_bytes,
                  output_chunk_bytes=output_chunk_bytes, array_hash_order="C",
                  output_chunk_policy="bounded_contiguous_slabs" if output_chunk_bytes else "inherit_source",
                  lora_math_version=2,
                  attention_output_equivalent_update="A[layer,head] @ sum_other_and_same_head(B[layer,:])",
                  attention_output_native_equations=["BTNH,NHL->BTL", "BTL,NLD->BTD"])
    target_chunks = {}
    for name in sorted({name for pair in PAIRS.values() for name in pair}):
        handle = array_handle(source, name, context)
        raw, canonical = hash_array(handle, max_chunk_bytes)
        report["adapters"].append(dict(name=name, shape=list(handle.shape), dtype=str(handle.dtype),
                                       source_sha256=raw, canonical_bf16_sha256=canonical))
    for name in sorted(set(names) - {name for pair in PAIRS.values() for name in pair}):
        started = time.monotonic(); handle = array_handle(source, name, context)
        array_meta = json.loads(source_kv.read(name + "/.zarray").result().value)
        array_meta["dtype"] = "bfloat16"
        if output_chunk_bytes:
            array_meta["chunks"] = list(bounded_output_chunks(
                handle.shape, output_chunk_bytes=output_chunk_bytes, max_chunk_bytes=max_chunk_bytes,
                source_itemsize=handle.dtype.numpy_dtype.itemsize, matrix=name in PAIRS))
        target_chunks[name] = list(array_meta["chunks"])
        target = ts.open(dict(driver="zarr", kvstore=kv_spec(params), path=name + "/", metadata=array_meta),
                         create=True, open=False, context=context).result()
        raw_hash, canonical_hash, output_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        blocks = []
        if name in PAIRS:
            aa, bb = [array_handle(source, n, context) for n in PAIRS[name]]
            require(tuple(aa.shape[:-2]) == tuple(bb.shape[:-2]) == tuple(handle.shape[:-2]), "LoRA leading axes mismatch")
            require(aa.shape[-2] == handle.shape[-2] and bb.shape[-1] == handle.shape[-1]
                    and aa.shape[-1] == bb.shape[-2] == 16, "LoRA dimensions mismatch")
            if output_chunk_bytes:
                selections = output_chunk_slices(handle.shape, array_meta["chunks"], matrix=True)
            else:
                rows_per = max(1, max_chunk_bytes // (4 * int(handle.shape[-1])))
                selections = []
                for leading in np.ndindex(tuple(handle.shape[:-2])):
                    for start in range(0, int(handle.shape[-2]), rows_per):
                        selections.append(leading + (slice(start, min(start + rows_per, int(handle.shape[-2]))), slice(None)))
        else:
            selections = (output_chunk_slices(handle.shape, array_meta["chunks"]) if output_chunk_bytes
                          else iter_c_slices(handle.shape, max_chunk_bytes, handle.dtype.numpy_dtype.itemsize))
        for selection in selections:
            raw = handle[selection].read().result()
            require(np.isfinite(raw).all(), f"Nonfinite parameter: {name}")
            canonical = raw.astype(ml_dtypes.bfloat16)
            update_array_hash(raw_hash, raw); update_array_hash(canonical_hash, canonical)
            if name in PAIRS:
                leading, rows, columns = selection[:-2], selection[-2], selection[-1]
                a = aa[leading + (rows, slice(None))].read().result()
                if name == ATTENTION_OUTPUT_WEIGHT:
                    require(len(leading) == 2, "Expected output-LoRA [layer,head,H,D] layout")
                    b = bb[(leading[0], slice(None), slice(None), columns)].read().result()
                    value, result = merge_attention_output_block(canonical, a, b)
                else:
                    b = bb[leading + (slice(None), columns)].read().result()
                    value, result = merge_block(canonical, a, b)
                result["selection"] = [x if isinstance(x, int) else [x.start, x.stop] for x in selection]
                blocks.append(result)
            else:
                value = canonical
            target[selection].write(value).result()
            reread = target[selection].read().result()
            require(np.array_equal(value.view(np.uint16), reread.view(np.uint16)), f"Dense write mismatch: {name}")
            update_array_hash(output_hash, value)
            del raw, canonical, value, reread
        item = dict(name=name, shape=list(handle.shape), source_dtype=str(handle.dtype), output_dtype="bfloat16",
                    source_sha256=raw_hash.hexdigest(), canonical_source_sha256=canonical_hash.hexdigest(),
                    output_sha256=output_hash.hexdigest(), output_chunk_shape=target_chunks[name])
        item["canonical_unchanged"] = item["canonical_source_sha256"] == item["output_sha256"]
        if name not in PAIRS:
            require(item["canonical_unchanged"], f"Unmerged canonical parameter changed: {name}")
        else:
            report["merged"].append(dict(name=name, rank=16, effective_scale=1.0, blocks=blocks,
                                          maximum_fp32_algebra_relative_l2=max(x["fp32_algebra"]["relative_l2"] for x in blocks),
                                          maximum_bf16_rounding_relative_l2=max(x["bf16_rounding"]["relative_l2"] for x in blocks)))
            del aa, bb
        report["arrays"].append(item)
        json_write(output / "lora_merge_report.json", report)
        emit("dense_array_written", name=name, folded=name in PAIRS, elapsed_s=round(time.monotonic()-started, 2))
        del handle, target
        gc.collect()
    tree["tree_metadata"] = {k: v for k, v in tree["tree_metadata"].items() if "lora" not in k}
    json_write(params / "_METADATA", tree)
    sharding = json.loads((source / "params/_sharding").read_text())
    json_write(params / "_sharding", {k:v for k,v in sharding.items() if "lora" not in base64.b64decode(k).decode()})
    arraymeta = json.loads((source / "params/array_metadatas/process_0").read_text())
    arraymeta["array_metadatas"] = [a for a in arraymeta["array_metadatas"] if "lora" not in a["array_metadata"]["param_name"]]
    for item in arraymeta["array_metadatas"]:
        metadata = item["array_metadata"]
        metadata["chunk_shape"] = target_chunks[metadata["param_name"]]
    (params / "array_metadatas").mkdir()
    json_write(params / "array_metadatas/process_0", arraymeta)
    shutil.copytree(source / "assets", output / "assets")
    commit = json.loads((source / "_CHECKPOINT_METADATA").read_text())
    commit.get("item_handlers", {}).pop("train_state", None)
    commit["custom_metadata"] = dict(derived_artifact="Canonical BF16 language LoRA folded, H50", source=str(source))
    json_write(output / "_CHECKPOINT_METADATA", commit)
    report.update(complete=True, unchanged_canonical_dense_arrays=sum(a["canonical_unchanged"] for a in report["arrays"]),
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    report["dense_files"] = {p.relative_to(output).as_posix(): dict(size=p.stat().st_size, sha256=sha256_file(p))
                             for p in sorted(output.rglob("*"))
                             if p.is_file() and p.name != "lora_merge_report.json"}
    json_write(output / "lora_merge_report.json", report)
    emit("dense_complete", output=str(output), merged=len(report["merged"]))
    return report


def prepare_runtime(vendor_root, overlay):
    require(not any(k == "transformers" or k.startswith("transformers.") for k in sys.modules),
            "Run Torch conversion in a fresh process before importing Transformers")
    require(not any(k == "openpi" or k.startswith("openpi.") for k in sys.modules),
            "Run Torch conversion in a fresh process before importing OpenPI")
    for location in [vendor_root, vendor_root / "packages/openpi-client/src", vendor_root / "src"]:
        sys.path.insert(0, str(location))
    installed_spec = importlib.util.find_spec("transformers")
    require(installed_spec and installed_spec.submodule_search_locations, "Transformers is not installed")
    installed = Path(next(iter(installed_spec.submodule_search_locations)))
    replacements_root = vendor_root / "src/openpi/models_pytorch/transformers_replace"
    replacements = {p.relative_to(replacements_root):p for p in replacements_root.rglob("*.py")}
    require(replacements, "Vendor Transformers replacements missing")
    marker = dict(installed=str(installed), version=importlib.metadata.version("transformers"),
                  replacements={str(k):sha256_file(p) for k,p in replacements.items()})
    require(marker["version"] == "4.53.2", "N1100 runtime requires Transformers 4.53.2")
    if overlay.exists():
        require((overlay / "overlay_manifest.json").is_file()
                and json.loads((overlay / "overlay_manifest.json").read_text()) == marker,
                "Existing overlay does not match this runtime")
    else:
        def clone(relative):
            original, target = installed / relative, overlay / "transformers" / relative
            target.mkdir(parents=True)
            entries = {p.name for p in original.iterdir()}
            entries |= {p.parts[len(relative.parts)] for p in replacements
                        if p.parts[:len(relative.parts)] == relative.parts and len(p.parts) > len(relative.parts)}
            for name in entries:
                child = relative / name
                if child in replacements:
                    (target / name).symlink_to(replacements[child])
                elif any(child in p.parents for p in replacements):
                    clone(child)
                else:
                    (target / name).symlink_to(installed / child, target_is_directory=(installed / child).is_dir())
        clone(Path())
        json_write(overlay / "overlay_manifest.json", marker)
    sys.path.insert(0, str(overlay))


def numpy_to_torch(value):
    import torch
    if value.dtype == np.dtype(ml_dtypes.bfloat16):
        return torch.from_numpy(value.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(value)


@dataclass
class ZeroTensor:
    shape: tuple


def write_bf16_safetensors(path, state, *, aliases=None):
    """Write one tensor at a time, avoiding a second complete contiguous model."""
    import torch
    aliases = aliases or {}
    require(all(alias in state and original in state and alias != original
                and tuple(state[alias].shape) == tuple(state[original].shape)
                for alias, original in aliases.items()), "Invalid tied parameter alias")
    keys = sorted(set(state) - set(aliases))
    header, offset = {"__metadata__": {**aliases, "format": "pt"}}, 0
    for key in keys:
        shape = tuple(state[key].shape); size = math.prod(shape) * 2
        header[key] = dict(dtype="BF16", shape=list(shape), data_offsets=[offset, offset + size]); offset += size
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * ((-len(data)) % 8)
    hashes = {}
    with path.open("xb") as stream:
        stream.write(struct.pack("<Q", len(data))); stream.write(data)
        for key in keys:
            tensor = state.pop(key); digest = hashlib.sha256()
            if isinstance(tensor, ZeroTensor):
                remaining = math.prod(tensor.shape) * 2; zero = bytes(8 << 20)
                while remaining:
                    part = zero[:min(remaining, len(zero))]; stream.write(part); digest.update(part); remaining -= len(part)
            else:
                require(tensor.device.type == "cpu" and torch.isfinite(tensor).all().item(), f"Invalid converted tensor: {key}")
                raw = tensor.to(torch.bfloat16).contiguous().view(torch.uint8).numpy()
                view = memoryview(raw).cast("B")
                for begin in range(0, len(view), 8 << 20):
                    part = view[begin:begin+(8 << 20)]; stream.write(part); digest.update(part)
                del raw, view, part
            hashes[key] = dict(sha256=digest.hexdigest(), shape=header[key]["shape"], dtype="BF16")
            del tensor
    for alias in aliases: state.pop(alias, None)
    return hashes


def convert_dense(source, output, vendor_root):
    cpu_only(); source = source.resolve(strict=True); output = output.resolve(); vendor_root = vendor_root.resolve(strict=True)
    require(not output.exists(), f"Refusing existing Torch output: {output}")
    merge_report = json.loads((source / "lora_merge_report.json").read_text())
    require(merge_report.get("complete") and merge_report["source_arrays"] == 61 and merge_report["output_arrays"] == 51,
            "A complete audited dense checkpoint is required")
    require(merge_report.get("lora_math_version") == 2
            and merge_report.get("attention_output_native_equations") == ["BTNH,NHL->BTL", "BTL,NLD->BTD"],
            "Dense checkpoint predates the native cross-head output-LoRA correction; merge again")
    _, names = array_metadata(source)
    require(len(names) == 51 and not any("lora" in n for n in names), "Expected 51 dense arrays")
    prepare_runtime(vendor_root, output.parent / "transformers_overlay")
    import torch
    import safetensors
    import safetensors.torch
    from openpi.models import gemma
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    spec = importlib.util.spec_from_file_location("vendor_jax_converter", vendor_root / "examples/convert_jax_model_to_pytorch.py")
    converter = importlib.util.module_from_spec(spec); spec.loader.exec_module(converter)
    # The transpose/slice helpers are unchanged; this adapter handles BF16 NumPy
    # without expanding the entire ~6.7 GB model to FP32.
    converter.torch = SimpleNamespace(from_numpy=numpy_to_torch, Tensor=torch.Tensor)
    context = ts.Context({"cache_pool": {"total_bytes_limit": 32 << 20}})
    paligemma, projection = {}, {}
    for name in sorted(names):
        value = array_handle(source, name, context).read().result()
        require(value.dtype == np.dtype(ml_dtypes.bfloat16), f"Noncanonical dense dtype: {name}")
        key = name.removeprefix("params.").removesuffix(".value").replace(".", "/")
        if key.startswith("PaliGemma/"):
            paligemma[key.removeprefix("PaliGemma/")] = value
        else:
            projection[key] = value
    config_values = dict(pi05=True, action_dim=32, action_horizon=50, max_token_len=200,
                         paligemma_variant="gemma_2b", action_expert_variant="gemma_300m", dtype="bfloat16")
    if "pytorch_compile_mode" in {f.name for f in fields(Pi0Config)}:config_values["pytorch_compile_mode"] = None
    config = Pi0Config(**config_values)
    shape_config = SimpleNamespace(vision_config=SimpleNamespace(hidden_size=1152, num_hidden_layers=27,
            num_attention_heads=16, intermediate_size=4304, patch_size=14, projection_dim=2048),
        text_config=SimpleNamespace(hidden_size=2048, num_hidden_layers=18, num_attention_heads=8,
                                     head_dim=256, intermediate_size=16384))
    state, expert_source = converter.slice_paligemma_state_dict(paligemma, shape_config)
    # slice_paligemma_state_dict leaves its populated mapping alive unless the
    # caller clears it; keeping it would retain all the large source arrays.
    paligemma.clear(); del paligemma
    state.update(converter.slice_gemma_state_dict(expert_source, gemma.get_config("gemma_300m"),
                                                 num_expert=1, checkpoint_dir="pi05", pi05=True))
    expert_source.clear(); del expert_source
    for key in ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]:
        state[key + ".weight"] = numpy_to_torch(projection.pop(key + "/kernel")).T
        state[key + ".bias"] = numpy_to_torch(projection.pop(key + "/bias"))
    require(not projection and not any("lora" in key for key in state), "Unconsumed or adapter conversion keys")
    del projection, value
    with torch.device("meta"):model = PI0Pytorch(config)
    expected = model.state_dict()
    embedding = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    tied = "paligemma_with_expert.paligemma.lm_head.weight"
    unused = "paligemma_with_expert.gemma_expert.lm_head.weight"
    aliases = {}
    if tied in expected and tied not in state:state[tied] = state[embedding]; aliases[tied] = embedding
    generated = []
    if unused in expected and unused not in state:state[unused] = ZeroTensor(tuple(expected[unused].shape)); generated.append(unused)
    missing, unexpected = sorted(set(expected)-set(state)), sorted(set(state)-set(expected))
    mismatched = {k:dict(expected=list(expected[k].shape), actual=list(v.shape)) for k,v in state.items()
                  if k in expected and tuple(expected[k].shape) != tuple(v.shape)}
    require(not missing and not unexpected and not mismatched,
            f"Strict conversion mismatch: missing={missing}, unexpected={unexpected}, shapes={mismatched}")
    require(len(expected) == 813, f"Unexpected Torch parameter schema: {len(expected)} keys")
    output.mkdir(parents=True)
    key_count = len(expected); del expected
    hashes = write_bf16_safetensors(output / "model.safetensors", state, aliases=aliases)
    require(not state, "Converted tensor mapping retained unexpected data")
    del state; gc.collect()
    # Actual strict loading occurs only after source dictionaries are released.
    loaded = safetensors.torch.load_file(str(output / "model.safetensors"), device="cpu")
    for alias, original in aliases.items():loaded[alias] = loaded[original]
    result = model.load_state_dict(loaded, strict=True, assign=True)
    require(not result.missing_keys and not result.unexpected_keys, "Strict Torch load failed")
    with safetensors.safe_open(str(output / "model.safetensors"), framework="pt", device="cpu") as saved:
        for key, expected_hash in hashes.items():
            tensor = saved.get_tensor(key)
            actual = hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            require(actual == expected_hash["sha256"], f"Saved Torch tensor hash mismatch: {key}")
    shutil.copytree(source / "assets", output / "assets")
    report = dict(source=str(source), output=str(output), strict_load_pass=True, torch_state_keys=key_count,
                  stored_safetensors_keys=len(hashes), tensor_hashes=hashes, aliases=aliases,
                  generated_unused_zero_parameters=generated, precision="bfloat16", pi05=True,
                  action_horizon=50, action_dim=32, physical_action_dim=8, max_token_len=200,
                  paligemma_variant="gemma_2b", action_expert_variant="gemma_300m",
                  canonical_source_precision="bfloat16", full_policy_parity_tested=False,
                  lora_math_version=merge_report["lora_math_version"],
                  attention_output_native_equations=merge_report["attention_output_native_equations"],
                  source_merge_report=str(source / "lora_merge_report.json"),
                  source_merge_report_sha256=sha256_file(source / "lora_merge_report.json"),
                  model_safetensors_sha256=sha256_file(output / "model.safetensors"),
                  source_converter_sha256=sha256_file(vendor_root / "examples/convert_jax_model_to_pytorch.py"))
    json_write(output / "conversion_report.json", report)
    json_write(output / "config.json", {k:report[k] for k in ["precision","pi05","action_horizon","action_dim",
                "physical_action_dim","max_token_len","paligemma_variant","action_expert_variant"]})
    emit("torch_conversion_complete", output=str(output), strict_load_pass=True, torch_state_keys=key_count)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Separate work root containing dense_orbax and pytorch")
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--stage", choices=["all", "merge", "torch"], default="all")
    parser.add_argument("--max-chunk-mib", type=int, default=32)
    parser.add_argument("--cache-mib", type=int, default=32,
                        help="Shared TensorStore source/output decompression cache, MiB; use 8192 on a roomy server")
    parser.add_argument("--output-chunk-mib", type=int, default=32,
                        help="Maximum BF16 output Zarr chunk size, MiB; 0 inherits the original layout")
    args = parser.parse_args(); cpu_only()
    require(args.max_chunk_mib >= 1, "Chunk bound must be positive")
    require(args.cache_mib >= 1, "Cache bound must be positive")
    require(args.output_chunk_mib >= 0, "Output chunk bound must be nonnegative")
    source, work = args.source.resolve(strict=True), args.output.resolve()
    require(work != source and not work.is_relative_to(source), "Work directory must not contain or replace source")
    work.mkdir(parents=True, exist_ok=True)
    dense, torch_output = work / "dense_orbax", work / "pytorch"
    if args.stage in ("all", "merge"):
        fold_checkpoint(source, dense, max_chunk_bytes=args.max_chunk_mib << 20, cache_bytes=args.cache_mib << 20,
                        output_chunk_bytes=args.output_chunk_mib << 20)
    if args.stage in ("all", "torch"):convert_dense(dense, torch_output, args.vendor_root)


if __name__ == "__main__":main()
