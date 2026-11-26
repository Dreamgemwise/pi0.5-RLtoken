#!/usr/bin/env python3
"""Normalize ModelOpt 0.33 TRT FP8 Q/DQ into portable ONNX opset-20 Q/DQ.

Only graph metadata and tiny constants are read/written. External model weights
remain external and are never materialized. ModelOpt passes amax/448 as the
second input of BOTH custom nodes: this is already the standard Q/DQ scale.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def external_metadata(model):
    """Capture external references without reading any referenced bytes."""
    import onnx
    records = []
    def visit_tensor(tensor, location):
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            require(not tensor.raw_data, "External weights were already materialized; reload with load_external_data=False")
            records.append(dict(tensor=location, dtype=tensor.data_type, dims=list(tensor.dims),
                                external_data=[(x.key, x.value) for x in tensor.external_data]))
    def visit_graph(graph, prefix):
        for tensor in graph.initializer:
            visit_tensor(tensor, prefix + "/" + tensor.name)
        for index, node in enumerate(graph.node):
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR:
                    visit_tensor(attr.t, f"{prefix}/node{index}/{attr.name}")
                elif attr.type == onnx.AttributeProto.GRAPH:
                    visit_graph(attr.g, f"{prefix}/node{index}/{attr.name}")
    visit_graph(model.graph, "graph")
    # Node positions can change when a tiny scale cast is inserted. Initializer
    # names and external references are the actual preservation invariant.
    return sorted(records, key=lambda x: x["tensor"])


def normalize_model(model):
    import onnx
    from onnx import helper
    before_external = external_metadata(model)
    standard_opset = next((x for x in model.opset_import if x.domain in ("", "ai.onnx")), None)
    require(standard_opset is not None and standard_opset.version == 20, "Expected the base40k static opset-20 graph")
    graph = model.graph
    require(not any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                    for n in graph.node for a in n.attribute), "Nested control-flow graphs need a separate audited conversion")
    all_names = {x.name for x in (*graph.input, *graph.output, *graph.value_info, *graph.initializer)}
    all_names |= {v for n in graph.node for v in (*n.input, *n.output)}
    def unique(stem):
        name, index = stem, 0
        while name in all_names:
            index += 1; name = f"{stem}_{index}"
        all_names.add(name)
        return name
    types = {v.name: v.type.tensor_type.elem_type for v in (*graph.input, *graph.output, *graph.value_info)
             if v.type.HasField("tensor_type")}
    types.update({t.name: t.data_type for t in graph.initializer})
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    for output in node.output: types[output] = attr.t.data_type
        elif node.op_type == "Cast":
            target = next(a.i for a in node.attribute if a.name == "to")
            for output in node.output: types[output] = target
    q_names = {n.output[0] for n in graph.node if n.op_type == "TRT_FP8QuantizeLinear" and n.domain == "trt"}
    zero_name = unique("base40k_fp8_e4m3fn_positive_zero")
    zero = onnx.TensorProto(name=zero_name, data_type=onnx.TensorProto.FLOAT8E4M3FN, raw_data=b"\x00")
    nodes, changes = [], []
    cast_count = 0
    for node in graph.node:
        if node.domain != "trt" or node.op_type not in ("TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear"):
            nodes.append(node)
            continue
        require(len(node.input) == 2 and len(node.output) == 1 and not node.attribute,
                f"Unexpected custom FP8 node contract: {node.name}")
        x, scale = node.input
        scale_type = types.get(scale)
        require(scale_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16),
                f"Unknown/nonfloating FP8 scale dtype at {node.name}")
        if node.op_type == "TRT_FP8QuantizeLinear":
            input_type = types.get(x)
            require(input_type in (None, scale_type), f"Q input/scale type mismatch at {node.name}")
            replacement = helper.make_node("QuantizeLinear", [x, scale, zero_name], list(node.output),
                                           name=node.name, saturate=1)
            types[node.output[0]] = onnx.TensorProto.FLOAT8E4M3FN
            kind = "quantize"
        else:
            require(x in q_names or types.get(x) == onnx.TensorProto.FLOAT8E4M3FN,
                    f"DQ is not connected to an explicit FP8 Q node: {node.name}")
            output_type = types.get(node.output[0], scale_type)
            require(output_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16),
                    f"Unknown/nonfloating DQ output type at {node.name}")
            # ModelOpt defaults Q/DQ high precision to Float, but constructs the
            # DQ scale using the original input dtype. Cast only that tiny
            # constant to the declared output precision, preserving its value.
            if output_type != scale_type:
                converted_scale = unique(scale + "_dq_precision")
                nodes.append(helper.make_node("Cast", [scale], [converted_scale], to=output_type,
                                              name=unique("base40k_fp8_dq_scale_cast")))
                scale = converted_scale
                types[scale] = output_type
                cast_count += 1
            replacement = helper.make_node("DequantizeLinear", [x, scale, zero_name], list(node.output), name=node.name)
            types[node.output[0]] = output_type
            kind = "dequantize"
        nodes.append(replacement)
        changes.append(dict(node=node.name, kind=kind, original_scale=node.input[1], scale_inverted=False))
    del graph.node[:]
    graph.node.extend(nodes)
    if changes:
        graph.initializer.append(zero)
    for value in (*graph.input, *graph.output, *graph.value_info):
        if value.name in q_names:
            value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT8E4M3FN
    if not any(n.domain == "trt" for n in graph.node):
        kept = [x for x in model.opset_import if x.domain != "trt"]
        del model.opset_import[:]; model.opset_import.extend(kept)
    require(external_metadata(model) == before_external, "External weight metadata changed")
    return dict(converted_quantize_nodes=sum(x["kind"] == "quantize" for x in changes),
                converted_dequantize_nodes=sum(x["kind"] == "dequantize" for x in changes),
                dq_scale_dtype_casts=cast_count, scale_semantics="amax/448, preserved directly; no inversion",
                fp8_dtype="FLOAT8E4M3FN", zero_point_bits="0x00", saturate=1,
                external_weight_bytes_loaded=0, external_metadata_unchanged=True,
                external_tensor_count=len(before_external), changes=changes)


def run(source: Path, output: Path, *, inplace=False):
    import onnx
    source, output = source.resolve(strict=True), output.resolve()
    require(source.parent == output.parent, "Keep output beside source so external weight references stay unchanged")
    require((source == output) == inplace, "Use --in-place explicitly to replace graph metadata")
    require(inplace or not output.exists(), "Output graph already exists")
    source_sha = digest(source)
    model = onnx.load(str(source), load_external_data=False)
    report = normalize_model(model)
    spec = importlib.util.spec_from_file_location("base40k_normalizer_export_audit", Path(__file__).with_name("export_fp8.py"))
    audit_module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = audit_module; spec.loader.exec_module(audit_module)
    report["fp8_audit"] = audit_module.audit_onnx_model(model, require_fp8=True)
    temporary = output.with_name(output.name + ".tmp")
    require(not temporary.exists(), "Temporary graph already exists; inspect previous conversion")
    onnx.save_model(model, str(temporary), format="protobuf")
    onnx.checker.check_model(str(temporary))
    temporary.replace(output)
    report.update(status="normalized", source=str(source), output=str(output), source_onnx_sha256=source_sha,
                  output_onnx_sha256=digest(output), created_at_utc=datetime.now(timezone.utc).isoformat(),
                  robot_connections=0, camera_connections=0)
    output.with_suffix(output.suffix + ".normalization.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path)
    mode.add_argument("--in-place", action="store_true")
    args = p.parse_args()
    output = args.input if args.in_place else (args.output or args.input.with_name(args.input.stem + ".standard.onnx"))
    report = run(args.input, output, inplace=args.in_place)
    print(json.dumps({k:report[k] for k in ("status", "output", "converted_quantize_nodes", "converted_dequantize_nodes", "external_weight_bytes_loaded")}))


if __name__ == "__main__":
    main()
