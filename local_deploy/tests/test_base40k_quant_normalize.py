"""CPU-only proofs for ModelOpt's legacy TRT FP8 -> standard ONNX Q/DQ."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import ml_dtypes
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
from onnx.reference import ReferenceEvaluator
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fp8_normalize_test", ROOT / "local_deploy/base40k_quant/normalize_fp8_onnx.py")
normalizer = importlib.util.module_from_spec(spec); sys.modules[spec.name] = normalizer; spec.loader.exec_module(normalizer)


def custom_graph(*, scale=2., input_type=T.FLOAT, dq_scale_type=None, dq_output_type=None):
    scale_type = input_type
    dq_scale_type = dq_scale_type or scale_type
    dq_output_type = dq_output_type or dq_scale_type
    dtype = {T.FLOAT: np.float32, T.FLOAT16: np.float16}
    nodes = [
        helper.make_node("Constant", [], ["qscale"], value=numpy_helper.from_array(np.asarray(scale, dtype[scale_type]))),
        helper.make_node("Constant", [], ["dqscale"], value=numpy_helper.from_array(np.asarray(scale, dtype[dq_scale_type]))),
        helper.make_node("TRT_FP8QuantizeLinear", ["x", "qscale"], ["q"], domain="trt", name="custom_q"),
        helper.make_node("TRT_FP8DequantizeLinear", ["q", "dqscale"], ["y"], domain="trt", name="custom_dq"),
    ]
    graph = helper.make_graph(nodes, "qdq", [helper.make_tensor_value_info("x", input_type, [None])],
                              [helper.make_tensor_value_info("y", dq_output_type, [None])],
                              value_info=[helper.make_tensor_value_info("q", T.UINT8, [None])])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("trt", 1)])


@pytest.mark.parametrize("scale", [2., .125, 4.])
def test_standard_qdq_matches_exporter_scale_direction_and_finite_saturation(scale):
    model = custom_graph(scale=scale)
    report = normalizer.normalize_model(model)
    onnx.checker.check_model(model)
    x = np.asarray([-1e6, -896., -7.25, -1., 0., .001, .5, 1.25, 7.5, 896., 1e6], np.float32)
    actual = ReferenceEvaluator(model).run(None, {"x": x})[0]
    # ModelOpt export_fp8 passes 1/(448/amax), i.e. amax/448 directly.
    # NVIDIA E4M3 conversion saturates finite out-of-range values to +/-448.
    expected = np.clip(x / np.float32(scale), -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float32) * np.float32(scale)
    np.testing.assert_array_equal(actual, expected)
    assert report["saturate"] == 1 and "no inversion" in report["scale_semantics"]
    assert report["converted_quantize_nodes"] == report["converted_dequantize_nodes"] == 1
    q = next(n for n in model.graph.node if n.op_type == "QuantizeLinear")
    zero = next(t for t in model.graph.initializer if t.name == q.input[2])
    assert zero.data_type == T.FLOAT8E4M3FN and zero.raw_data == b"\x00"
    assert next(v for v in model.graph.value_info if v.name == "q").type.tensor_type.elem_type == T.FLOAT8E4M3FN
    assert not any(n.domain == "trt" for n in model.graph.node)


def test_fp16_inputs_and_scales_keep_fp16_output():
    model = custom_graph(scale=.125, input_type=T.FLOAT16)
    normalizer.normalize_model(model)
    x = np.asarray([-64., -.375, 0., .125, 63.], np.float16)
    actual = ReferenceEvaluator(model).run(None, {"x": x})[0]
    expected = np.clip(x / np.float16(.125), -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float32) * np.float16(.125)
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, expected.astype(np.float16))


def test_dq_cast_preserves_half_rounded_scale_when_declared_output_is_float():
    model = custom_graph(scale=.3, input_type=T.FLOAT, dq_scale_type=T.FLOAT16, dq_output_type=T.FLOAT)
    report = normalizer.normalize_model(model)
    x = np.asarray([-6., -.11, 0., .75, 3.], np.float32)
    actual = ReferenceEvaluator(model).run(None, {"x": x})[0]
    expected = (np.clip(x / np.float32(.3), -448, 448).astype(ml_dtypes.float8_e4m3fn)
                .astype(np.float32) * np.float32(np.float16(.3)))
    np.testing.assert_array_equal(actual, expected)
    assert report["dq_scale_dtype_casts"] == 1
    assert actual.dtype == np.float32


def test_external_weight_file_and_metadata_are_preserved_without_loading(tmp_path, monkeypatch):
    source, output = tmp_path / "custom.onnx", tmp_path / "standard.onnx"
    model = custom_graph()
    model.graph.initializer.append(numpy_helper.from_array(np.arange(32768, dtype=np.float16), "external_weight"))
    onnx.save_model(model, source, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="weights.bin", size_threshold=0)
    weight = tmp_path / "weights.bin"
    before_hash = hashlib.sha256(weight.read_bytes()).hexdigest()
    before_metadata = normalizer.external_metadata(onnx.load(source, load_external_data=False))
    def forbidden_load(*_a, **_k):
        raise AssertionError("Full external weights must never be loaded")
    monkeypatch.setattr(onnx.external_data_helper, "load_external_data_for_model", forbidden_load)
    report = normalizer.run(source, output)
    assert report["external_weight_bytes_loaded"] == 0
    assert report["external_metadata_unchanged"]
    assert normalizer.external_metadata(onnx.load(output, load_external_data=False)) == before_metadata
    assert hashlib.sha256(weight.read_bytes()).hexdigest() == before_hash
    assert report["fp8_audit"]["fp8_type_evidence"]
    assert json.loads(output.with_suffix(".onnx.normalization.json").read_text())["status"] == "normalized"
    with pytest.raises(ValueError, match="already exists"):
        normalizer.run(source, output)


def test_rejects_wrong_opset_and_unconnected_custom_dq():
    model = custom_graph(); model.opset_import[0].version = 18
    with pytest.raises(ValueError, match="opset-20"):
        normalizer.normalize_model(model)
    model = custom_graph()
    model.graph.node[-1].input[0] = "unrelated_uint8"
    with pytest.raises(ValueError, match="not connected"):
        normalizer.normalize_model(model)
