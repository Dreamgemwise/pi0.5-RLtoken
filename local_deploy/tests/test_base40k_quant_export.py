"""CPU-only contract tests; importing these tools must not import CUDA runtimes."""
from __future__ import annotations

import importlib.util
import hashlib
import copy
import fnmatch
import json
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_DIR = ROOT / "local_deploy/base40k_quant"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(f"base40k_quant_test_{name}", TOOL_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


export = load_tool("export_fp8")
builder = load_tool("build_engine")


@pytest.mark.parametrize("name,group", [
    ("paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj", "vision"),
    ("paligemma_with_expert.paligemma.model.multi_modal_projector.linear", "vision"),
    ("paligemma_with_expert.paligemma.vision_tower.vision_model.encoder.layers.0.mlp.fc1", "vision"),
    ("paligemma_with_expert.gemma_expert.model.layers.0.self_attn.qkv_proj", "action"),
    ("action_in_proj", "action"), ("action_out_proj.input_quantizer", "action"),
    ("time_mlp_out.weight_quantizer", "action"),
    ("paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.down_proj", "language"),
    ("paligemma_with_expert.paligemma.model.language_model.embed_tokens.input_quantizer", "embedding_or_lm_head"),
    ("paligemma_with_expert.paligemma.lm_head.weight_quantizer", "embedding_or_lm_head"),
    ("paligemma_with_expert.gemma_expert.lm_head", "embedding_or_lm_head"),
    ("new_unreviewed_head.input_quantizer", "other"),
])
def test_scope_classifies_actual_canonical_hf_and_projection_names(name, group):
    assert export.quantization_group(name) == group
    for scope in ("vision_action", "vision", "action"):
        assert export.scope_allows_quantization(name, scope) == (group in ({"vision","action"} if scope == "vision_action" else {scope}))


def scoped_model(torch):
    class TensorQuantizer(torch.nn.Module):
        def __init__(self):super().__init__();self._disabled=False
        @property
        def is_enabled(self):return not self._disabled
        def disable(self):self._disabled=True
    class QuantLinear(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.ones(1))
            self.input_quantizer=TensorQuantizer();self.weight_quantizer=TensorQuantizer()
    class Model(torch.nn.Module):
        def sample_actions(self,*args,**kwargs):return torch.zeros((1,50,32))
    model=Model()
    names=["paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.mlp.fc1",
           "paligemma_with_expert.paligemma.model.multi_modal_projector.linear",
           "paligemma_with_expert.gemma_expert.model.layers.0.self_attn.qkv_proj",
           "paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense",
           "action_in_proj", "time_mlp_out",
           "paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.down_proj",
           "paligemma_with_expert.paligemma.model.language_model.embed_tokens",
           "paligemma_with_expert.paligemma.lm_head", "new_unreviewed_head"]
    for name in names:
        parent=model
        for part in name.split('.')[:-1]:
            if not hasattr(parent,part):parent.add_module(part,torch.nn.Module())
            parent=getattr(parent,part)
        parent.add_module(name.split('.')[-1],QuantLinear())
    return model


@pytest.mark.parametrize("scope,expected", [("vision_action",{"vision","action"}), ("vision",{"vision"}), ("action",{"action"})])
def test_selective_modelopt_rules_and_hard_bypass_prove_no_language_or_unknown_quantizers(monkeypatch,scope,expected):
    torch=pytest.importorskip('torch')
    model=scoped_model(torch)
    def quantize(mdl,cfg,forward_loop):
        for name,module in mdl.named_modules():
            if type(module).__name__ != 'TensorQuantizer':continue
            for pattern,attributes in cfg['quant_cfg'].items():
                if pattern == 'nn.Conv2d':continue
                matches=fnmatch.fnmatch(name,pattern) if isinstance(pattern,str) else pattern(name)
                if matches and attributes.get('enable') is False:module.disable()
        forward_loop(mdl)
        return mdl
    fake=NS(mtq=NS(FP8_DEFAULT_CFG={'quant_cfg':{}},quantize=quantize),_CHUNKED_STATE={})
    options=NS(enable_llm_nvfp4=False,quantize_attention_matmul=False,chunked_ae_attention=True,fold_time_constants=True)
    monkeypatch.setattr(export,'prepare_pair',lambda *a,**k:(None,torch.zeros((1,50,32))))
    records=[dict(split='calibration',id=f'real_{i}') for i in range(3)]
    model,report=export.strict_quantize(model,fake,options,records,None,quant_scope=scope)
    coverage=export.quantizer_coverage(model)
    enabled={group for group,counts in coverage['group_counts'].items() if counts['enabled_quantizers']}
    assert enabled == expected
    assert coverage['group_counts']['language']['enabled_quantizers']==0
    assert coverage['group_counts']['embedding_or_lm_head']['enabled_quantizers']==0
    assert coverage['group_counts']['other']['enabled_quantizers']==0
    assert not fake._CHUNKED_STATE['use_quantized_matmul']
    assert report['required_samples']==report['unique_successful_samples']==3
    assert report['scope_group_counts']==coverage['group_counts']
    modules={item['module']:item for item in coverage['modules']}
    assert not modules['time_mlp_out']['enabled']
    assert not modules['paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense']['enabled']


def test_selective_rejects_attention_patch_and_coverage_leak():
    options=NS(enable_llm_nvfp4=False,quantize_attention_matmul=True)
    with pytest.raises(ValueError,match='disable attention'):
        export.strict_quantize(None,None,options,[dict(split='calibration')],None,quant_scope='vision')
    coverage=dict(quantized_module_count=2,group_counts={'vision':dict(enabled_quantizers=2), 'language':dict(enabled_quantizers=2)},modules=[])
    with pytest.raises(ValueError,match='scope leak'):
        export.verify_scope_coverage(coverage,'vision')


def test_real_modelopt_cpu_insertion_honors_callable_scope_and_rule_precedence(monkeypatch):
    """Optional dependency test: inserts/calibrates tiny weights, never GPU FP8."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    torch=pytest.importorskip('torch')
    if torch.cuda.is_initialized():pytest.skip('CPU-only ModelOpt probe requires a fresh process')
    mtq=pytest.importorskip('modelopt.torch.quantization')
    for scope in ('vision_action','vision','action'):
        model=scoped_model(torch)
        targets=[name for name,module in model.named_modules() if type(module).__name__=='QuantLinear']
        for name in targets:
            parent_name,_,field=name.rpartition('.')
            parent=model.get_submodule(parent_name) if parent_name else model
            setattr(parent,field,torch.nn.Linear(4,4))
        cfg=export.build_quantization_config(NS(mtq=mtq),NS(fold_time_constants=True),scope)
        # ModelOpt performs CPU weight statistics when no loop is supplied;
        # activation calibration is deliberately outside this insertion test.
        model=mtq.quantize(model,cfg,forward_loop=None)
        coverage=export.quantizer_coverage(model)
        export.verify_scope_coverage(coverage,scope)
        modules={item['module']:item for item in coverage['modules']}
        assert not modules['time_mlp_out']['enabled']
        assert not modules['paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense']['enabled']
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('precision',['fp16','fp8'])
@pytest.mark.parametrize('aggregate',[False,True])
def test_export_preserves_external_layout_by_default_and_can_explicitly_aggregate(tmp_path,monkeypatch,precision,aggregate):
    torch=pytest.importorskip('torch')
    events=[]
    class Wrapper(torch.nn.Module):
        def __init__(self,*args):super().__init__()
        def forward(self,*args):return args[-1]
    def fake_export(model,inputs,path,**kwargs):
        assert kwargs['do_constant_folding'] is False
        assert kwargs['dynamo'] is False and kwargs['opset_version']==20
        Path(path).write_bytes(b'graph')
        Path(path).with_name('original_weight_tensor').write_bytes(b'original external weight bytes')
        events.append('export')
    monkeypatch.setattr(torch.onnx,'export',fake_export)
    fake=NS(ONNXWrapper=Wrapper,postprocess_onnx_model=lambda *a:events.append('postprocess'))
    monkeypatch.setattr(export,'normalize_exported_fp8',lambda path:events.append('normalize'))
    kwargs=dict(aggregate_external_weights=True) if aggregate else {}
    path=export.export_graph(None,fake,None,(),tmp_path,precision=precision,**kwargs)
    assert path.is_file()
    assert path.with_name('original_weight_tensor').read_bytes()==b'original external weight bytes'
    assert events == ['export']+(['postprocess'] if aggregate else [])+(['normalize'] if precision=='fp8' else [])


def sample():
    raw = np.array([.1, -.2, .3, -2., .2, 1.5, .8, .5], np.float32)
    model = raw.copy(); model[6] -= np.float32(np.pi / 4)
    noise = np.random.default_rng(1024).standard_normal((50, 32)).astype(np.float16).astype(np.float32)
    return dict(front_rgb=np.zeros((224, 224, 3), np.uint8), wrist_rgb=np.full((224, 224, 3), 128, np.uint8),
                raw_joint_state=raw, model_joint_state=model, noise=noise,
                prompt=np.asarray("Insert the red block into the green block"))


def checkpoint(tmp_path):
    path = tmp_path / "dense"
    statsdir = path / "assets" / export.ASSET_ID
    statsdir.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(b"unit-test-metadata-only")
    metadata = dict(action_space="absolute_cartesian_pose", initialization_model="pi05_base", action_horizon=50,
                    action_dim=8, orientation="quaternion_xyzw", base_frame="fr3_link0", target_frame="fr3_link8",
                    position_units="m", gripper_convention="closed_fraction", rtc_enabled=False,
                    training_recipe="cartesian_flange_vision_full_action_full_language_lora_40k",
                    training_image_encoder_full=True, training_action_expert_full=True,
                    training_language_backbone_frozen=True, image_lora_rank=0, language_lora_rank=16,
                    optimizer_updates=40000, policy_dt=1 / 15, action_dt=1 / 15)
    (path / "assets/conversion_policy_metadata.json").write_text(json.dumps(metadata))
    feature = dict(mean=[0.] * 8, std=[1.] * 8, q01=[-1.] * 8, q99=[1.] * 8)
    (statsdir / "norm_stats.json").write_text(json.dumps(dict(norm_stats=dict(state=feature, actions=feature))))
    return path


def test_selected_checkpoint_identity(tmp_path):
    path = checkpoint(tmp_path)
    result = export.verify_checkpoint(path)
    assert result["policy_metadata"]["action_horizon"] == 50
    assert len(result["norm_stats_sha256"]) == 64


@pytest.mark.parametrize(("key", "wrong"), [("initialization_model", "pi05_droid"), ("action_horizon", 15),
    ("action_dim", 32), ("training_image_encoder_full", False), ("language_lora_rank", 0),
    ("optimizer_updates", 20000), ("rtc_enabled", 0), ("action_dt", .1)])
def test_rejects_other_model_or_clock(tmp_path, key, wrong):
    path = checkpoint(tmp_path)
    metadata_path = path / "assets/conversion_policy_metadata.json"
    metadata = json.loads(metadata_path.read_text()); metadata[key] = wrong
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        export.verify_checkpoint(path)


def test_rejects_wrong_physical_normalization(tmp_path):
    path = checkpoint(tmp_path)
    stats_path = path / "assets" / export.ASSET_ID / "norm_stats.json"
    stats = json.loads(stats_path.read_text()); stats["norm_stats"]["actions"]["q99"] = [1.] * 32
    stats_path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="physical normalization"):
        export.verify_checkpoint(path)


def test_fixed_real_fixture_contract():
    value = sample()
    export.validate_sample(value)
    value["model_joint_state"][6] -= np.float32(np.pi / 4)
    with pytest.raises(ValueError, match="exactly once"):
        export.validate_sample(value)


def test_unshared_noise_is_rejected():
    value = sample(); value["noise"][0, 0] = np.float32(.1234567)
    with pytest.raises(ValueError, match="roundtrip"):
        export.validate_sample(value)


def poses():
    x = np.zeros((2, 50, 8), np.float32)
    x[..., :3] = [.5, .1, .2]; x[..., 6] = 1.; x[..., 7] = .2
    return x


def test_physical_metrics_handle_quaternion_sign_and_thresholds():
    reference = poses(); candidate = reference.copy()
    candidate[..., 0] += .001
    candidate[..., 3:7] *= -1  # Physically identical orientation.
    candidate[0, 0, 7] = .8
    result = export.difference_metrics(reference, candidate)
    assert result["xyz_mean_mm"] == pytest.approx(1., abs=.0001)
    assert result["rotation_max_deg"] == pytest.approx(0.)
    assert result["gripper_threshold_flips"] == 1


def test_physical_metrics_report_rotation_and_bad_quaternion():
    reference = poses(); candidate = reference.copy()
    candidate[..., 5] = np.sin(np.deg2rad(1.))
    candidate[..., 6] = np.cos(np.deg2rad(1.))
    candidate[0, 0, 3:7] = 0
    result = export.difference_metrics(reference, candidate)
    assert result["rotation_mean_deg"] == pytest.approx(2., abs=.0001)
    assert result["near_zero_quaternion_pairs"] == 1


def onnx_node(op, name, inputs=(), outputs=(), attrs=()):
    return NS(op_type=op, name=name, input=list(inputs), output=list(outputs), attribute=list(attrs))


def onnx_model(nodes, initializers=()):
    return NS(graph=NS(node=nodes, initializer=list(initializers)))


def quant_graph(dtype):
    q = onnx_node("QuantizeLinear", "q", ["x", "s", "zero"], ["qx"])
    dq = onnx_node("DequantizeLinear", "dq", ["qx", "s", "zero"], ["y"])
    return onnx_model([q, dq], [NS(name="zero", data_type=dtype)])


def test_real_fp8_onnx_requires_explicit_type_and_qdq():
    result = export.audit_onnx_model(quant_graph(17), require_fp8=True)
    assert result["fp8_type_evidence"]
    assert result["fp8_quantize_nodes"] == result["fp8_dequantize_nodes"] == 1


def test_onnx_audit_tracks_constant_zero_points():
    zero = onnx_node("Constant", "zero_value", outputs=["zero"], attrs=[NS(name="value", t=NS(data_type=17))])
    graph = quant_graph(17); graph.graph.initializer = []; graph.graph.node.insert(0, zero)
    assert export.audit_onnx_model(graph, require_fp8=True)["fp8_quantize_nodes"] == 1


def test_fp16_or_int8_cannot_be_renamed_fp8():
    with pytest.raises(ValueError, match="No actual Q/DQ"):
        export.audit_onnx_model(onnx_model([onnx_node("MatMul", "linear")]), require_fp8=True)
    graph = quant_graph(2)  # ONNX UINT8 Q/DQ does not prove FP8.
    graph.graph.initializer.append(NS(name="unrelated_fp8_tensor", data_type=17))
    with pytest.raises(ValueError, match="connected explicit FP8"):
        export.audit_onnx_model(graph, require_fp8=True)


def test_nvfp4_is_forbidden():
    graph = quant_graph(17)
    graph.graph.node.append(onnx_node("TRT_FP4DynamicQuantize", "nvfp4"))
    with pytest.raises(ValueError, match="FP4"):
        export.audit_onnx_model(graph, require_fp8=True)
    with pytest.raises(ValueError, match="FP4"):
        export.audit_onnx_model(quant_graph(23), require_fp8=True)


def test_builder_refuses_h15_and_dynamic_shapes():
    builder.validate_static_shapes(export.INPUT_SHAPES, (1, 50, 32))
    shapes = dict(export.INPUT_SHAPES); shapes["noise"] = (1, 15, 32)
    with pytest.raises(ValueError, match="static noise"):
        builder.validate_static_shapes(shapes, (1, 50, 32))
    shapes["noise"] = (-1, 50, 32)
    with pytest.raises(ValueError, match="static noise"):
        builder.validate_static_shapes(shapes, (1, 50, 32))


def validation_arrays():
    result = {name: np.zeros((2, *shape[1:]), builder.INPUT_DTYPES[name]) for name, shape in export.INPUT_SHAPES.items()}
    result.update(sample_ids=np.asarray(["episode_1", "episode_2"]),
                  splits=np.asarray(["calibration", "evaluation"]),
                  noise_sha256=np.asarray([hashlib.sha256(x.astype(np.float32).view(np.uint8)).hexdigest()
                                           for x in result["noise"]]),
                  expected_fp8_normalized=np.zeros((2, 50, 32), np.float32), expected_fp8_actions=poses(),
                  action_unnormalize_scale=np.ones(8, np.float32), action_unnormalize_bias=np.zeros(8, np.float32))
    return result


def test_builder_cache_preserves_actual_token_and_noise_types(tmp_path):
    path = tmp_path / "cache.npz"; arrays = validation_arrays()
    np.savez_compressed(path, **arrays)
    assert builder.load_validation_cache(path, precision="fp8")["lang_tokens"].dtype == np.int64
    arrays["noise"] = arrays["noise"].astype(np.float32)
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="noise validation"):
        builder.load_validation_cache(path, precision="fp8")


def test_builder_cache_rejects_noise_hash_mismatch(tmp_path):
    path = tmp_path / "cache.npz"; arrays = validation_arrays()
    arrays["noise"][0, 0, 0] = .5
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="real fixture hash"):
        builder.load_validation_cache(path, precision="fp8")


def test_calibration_executes_every_sample_and_propagates_errors(monkeypatch):
    # A real CPU Torch tensor verifies finite checks, without creating a CUDA context.
    torch = pytest.importorskip("torch")
    class Model:
        def __init__(self, failure=None): self.calls = 0; self.failure = failure
        def eval(self): return self
        def parameters(self): return iter([torch.empty(1)])
        def sample_actions(self, *args, **kwargs):
            self.calls += 1
            if self.calls == self.failure: raise RuntimeError("genuine calibration failure")
            return torch.zeros((1, 50, 32))
    def quantize(model, cfg, forward_loop):
        assert cfg["quant_cfg"]["nn.Conv2d"] == {"*": {"enable": False}}
        forward_loop(model)
        return model
    fake_exporter = NS(mtq=NS(FP8_DEFAULT_CFG={"quant_cfg": {}}, quantize=quantize), _CHUNKED_STATE={})
    options = NS(enable_llm_nvfp4=False, quantize_attention_matmul=False, chunked_ae_attention=True,
                 fold_time_constants=True)
    records = [dict(split="calibration", id=f"real_{i}") for i in range(5)]
    monkeypatch.setattr(export, "prepare_pair", lambda *a, **k: (None, torch.zeros((1, 50, 32))))
    model, report = export.strict_quantize(Model(), fake_exporter, options, records, None)
    assert model.calls == 5 and report["all_forwards_succeeded"] and report["unique_successful_samples"] == 5
    with pytest.raises(RuntimeError, match="genuine calibration failure"):
        export.strict_quantize(Model(failure=5), fake_exporter, options, records, None)


def test_stage_archives_are_atomic_and_keep_exact_evaluation_ids(tmp_path):
    records = [dict(id="calib", split="calibration", entry=dict(noise_sha256="a" * 64)),
               dict(id="eval", split="evaluation", entry=dict(noise_sha256="b" * 64))]
    actions = poses()
    normalized = np.zeros((2, 50, 32), np.float32)
    export.save_prediction_stage(tmp_path, "pytorch_bf16", records, actions, normalized, [1., 2.])
    with np.load(tmp_path / "pytorch_bf16_evaluation_predictions.npz") as archive:
        assert archive["fixture_ids"].tolist() == ["eval"]
        assert archive["noise_sha256"].tolist() == ["b" * 64]
        np.testing.assert_array_equal(archive["actions"], actions[1:])
        np.testing.assert_array_equal(archive["normalized_actions"], normalized[1:])
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("calibrate_only", [False, True])
def test_failed_or_skipped_export_keeps_all_predictions_cache_and_honest_report(tmp_path, monkeypatch, calibrate_only):
    """The expensive export may fail after successful PTQ; preserve its evidence."""
    torch = pytest.importorskip("torch")
    import safetensors.torch
    cp = tmp_path / "checkpoint"; cp.mkdir()
    fixtures = tmp_path / "fixtures"; fixtures.mkdir()
    output = tmp_path / "export"
    noise = np.zeros((50, 32), np.float32)
    digest = hashlib.sha256(noise.view(np.uint8)).hexdigest()
    records = [dict(id=s, split=s, entry=dict(noise_sha256=digest), sample=dict(noise=noise))
               for s in ("calibration", "evaluation")]
    class Model:
        def to(self, *_args): return self
        def eval(self): return self
    policy = NS(_model=Model())
    def fake_module(name, **attributes):
        value = types.ModuleType(name)
        for key, item in attributes.items(): setattr(value, key, item)
        monkeypatch.setitem(sys.modules, name, value)
        return value
    fake_module("openpi", __path__=[])
    pc = fake_module("openpi.policies.policy_config", create_trained_policy=lambda *a, **k: policy)
    fake_module("openpi.policies", __path__=[], policy_config=pc)
    vendor = fake_module("deployment_scripts.pytorch_to_onnx",
                         ExportOptions=lambda **kwargs: NS(**kwargs, suffix_attn_fp16=True),
                         _prepare_model_for_export=lambda model, *a, **k: model)
    fake_module("deployment_scripts", __path__=[], pytorch_to_onnx=vendor)
    fake_module("deployment_scripts.calibration_data", _build_input_transform=lambda *a: (None, None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_a: None)
    monkeypatch.setattr(safetensors.torch, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(export, "verify_checkpoint", lambda _: dict(policy_metadata={}))
    monkeypatch.setattr(export, "load_records", lambda _: records)
    monkeypatch.setattr(export, "activate_vendor", lambda *a: {})
    monkeypatch.setattr(export, "dense_config", lambda *a: None)
    monkeypatch.setattr(export, "rescale_language_ffn", lambda *a: dict(enabled=False, action_scaling=False))
    monkeypatch.setattr(export, "sha256", lambda _: "0" * 64)
    monkeypatch.setattr(export, "run_predictions", lambda *a, **k: (poses(), np.zeros((2, 50, 32), np.float32), [1., 2.]))
    monkeypatch.setattr(export, "strict_quantize", lambda model, *a, **k: (model, dict(all_forwards_succeeded=True)))
    monkeypatch.setattr(export, "quantizer_coverage", lambda _: dict(quantized_module_count=1, modules=[]))
    monkeypatch.setattr(export, "prepare_pair", lambda *a, **k: (NS(state=torch.zeros((1, 32))), None))
    monkeypatch.setattr(export, "flatten_pair", lambda *a: tuple(
        torch.from_numpy(np.zeros(shape, builder.INPUT_DTYPES[name])) for name, shape in export.INPUT_SHAPES.items()))
    monkeypatch.setattr(export, "physical_actions", lambda policy, obs, x: x[0, :, :8])
    def fail_export(*args, **kwargs):
        for label in ("pytorch_bf16", "pytorch_fp16", "fp8_qdq"):
            assert (output / f"{label}_predictions.npz").is_file()
            assert (output / f"{label}_evaluation_predictions.npz").is_file()
        report = json.loads((output / "report.json").read_text())
        assert report["status"] == "not_exported"
        assert report["completed_stage"] == "fp8_qdq"
        assert report["export_pending"] == ["fp8"]
        assert report["onnx_audit"] is None and not report["deployment_accepted"]
        assert report["calibration"]["all_forwards_succeeded"]
        cache = builder.load_validation_cache(output / "engine_validation_inputs.npz", precision="fp8")
        assert cache["sample_ids"].tolist() == ["calibration", "evaluation"]
        raise RuntimeError("simulated large graph export failure")
    monkeypatch.setattr(export, "export_graph", fail_export)
    args = NS(checkpoint=cp, fixtures=fixtures, output=output, vendor_root=tmp_path,
              precision="fp8", no_perf_opts=False, no_attention_quantization=False,
              device="cuda:0", export_fp16=False, gripper_threshold=.5, calibrate_only=calibrate_only)
    if calibrate_only:
        report = export.run(args)
        assert report['status']=='calibrated_not_exported' and report['onnx_paths']=={} and report['onnx_audit'] is None
        assert not report['onnx_export_requested'] and report['export_pending']==[]
        assert (output/'engine_validation_inputs.npz').is_file()
    else:
        with pytest.raises(RuntimeError, match="simulated large graph"):
            export.run(args)
        assert json.loads((output / "report.json").read_text())["status"] == "not_exported"
    assert not list(output.glob("*.tmp"))


def test_calibration_trace_reports_whether_nonfinite_rows_are_masked_and_restores_hooks():
    torch = pytest.importorskip("torch")
    class TensorQuantizer(torch.nn.Module):
        def forward(self, x): return x
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.input_quantizer = TensorQuantizer()
        def embed_prefix(self):
            return None, torch.tensor([[True, False, True]]), None
    model = Model()
    original = model.embed_prefix
    values = torch.tensor([[[1., 2.], [float("inf"), 0.], [0., float("nan")]]])
    with export.calibration_input_trace(model) as trace:
        model.embed_prefix()
        model.input_quantizer(values)
        details = export.calibration_failure_details(trace, sample_id="real_insert", error=ValueError("inf amax"))
        assert details["last_quantizer"] == "input_quantizer"
        assert details["input_shape"] == [1, 3, 2]
        assert details["nonfinite_elements"] == 2
        assert details["inf_elements"] == details["nan_elements"] == 1
        assert details["nonfinite_valid_prefix_rows"] == details["nonfinite_masked_prefix_rows"] == 1
        assert details["first_nonfinite_valid_prefix_indices"] == [[0, 2]]
        assert details["max_finite_abs"] == 2.
    assert model.embed_prefix == original
    assert not model.input_quantizer._forward_pre_hooks


def test_calibration_failure_details_do_not_guess_mask_alignment():
    torch = pytest.importorskip("torch")
    trace = dict(quantizer="qk.input_quantizer", tensor=torch.tensor([[[[float("inf")]]]]),
                 prefix_pad_mask=torch.tensor([[True, False]]))
    details = export.calibration_failure_details(trace, sample_id="frame", error=RuntimeError("failure"))
    assert not details["prefix_row_mask_comparable"]
    assert "nonfinite_valid_prefix_rows" not in details


def tiny_language_model(*, gate=3., up=6., up_bias=2., down=.125, down_bias=2.):
    torch = pytest.importorskip("torch")
    layers = []
    for _ in range(18):
        mlp = NS(gate_proj=torch.nn.Linear(1, 1, bias=False, dtype=torch.float16),
                 up_proj=torch.nn.Linear(1, 1, bias=True, dtype=torch.float16),
                 down_proj=torch.nn.Linear(1, 1, bias=True, dtype=torch.float16))
        with torch.no_grad():
            mlp.gate_proj.weight.fill_(gate); mlp.up_proj.weight.fill_(up); mlp.up_proj.bias.fill_(up_bias)
            mlp.down_proj.weight.fill_(down); mlp.down_proj.bias.fill_(down_bias)
        layers.append(NS(mlp=mlp))
    return NS(paligemma_with_expert=NS(paligemma=NS(language_model=NS(layers=layers))),
              action_expert_unchanged=torch.tensor([17.], dtype=torch.float16))


def evaluate_tiny_ffn(mlp, x):
    torch = pytest.importorskip("torch")
    return mlp.down_proj(torch.nn.functional.gelu(mlp.gate_proj(x), approximate="tanh") * mlp.up_proj(x))


@pytest.mark.parametrize("factor", [4, 16, 64, 256])
def test_internal_ffn_rescale_prevents_fp16_glu_overflow_and_matches_float32_reference(factor):
    torch = pytest.importorskip("torch")
    model = tiny_language_model(gate=300., up=300., up_bias=60., down=.001, down_bias=5.)
    mlp = model.paligemma_with_expert.paligemma.language_model.layers[0].mlp
    x = torch.ones((1, 1), dtype=torch.float16)
    assert torch.isinf(evaluate_tiny_ffn(mlp, x)).all()  # 300 * 360 exceeds 65504.
    reference = copy.deepcopy(mlp)
    reference.gate_proj.float(); reference.up_proj.float(); reference.down_proj.float()
    expected = evaluate_tiny_ffn(reference, x.float())
    gate_before = mlp.gate_proj.weight.detach().clone()
    down_bias_before = mlp.down_proj.bias.detach().clone()
    report = export.rescale_language_ffn(model, factor)
    actual = evaluate_tiny_ffn(mlp, x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), expected, atol=.05, rtol=1e-3)
    torch.testing.assert_close(mlp.gate_proj.weight, gate_before, rtol=0, atol=0)
    torch.testing.assert_close(mlp.down_proj.bias, down_bias_before, rtol=0, atol=0)
    assert report["factor"] == factor and report["layer_count"] == 18
    assert not report["action_scaling"] and report["up_weight_nonzero_to_zero_total"] == 0
    assert model.action_expert_unchanged.item() == 17.
    with pytest.raises(ValueError, match="already applied"):
        export.rescale_language_ffn(model, factor)


def test_internal_ffn_rescale_preserves_finite_power_of_two_math_and_biases_exactly():
    torch = pytest.importorskip("torch")
    model = tiny_language_model()
    mlp = model.paligemma_with_expert.paligemma.language_model.layers[0].mlp
    x = torch.ones((1, 1), dtype=torch.float16)
    expected = evaluate_tiny_ffn(mlp, x)
    export.rescale_language_ffn(model, 4)
    torch.testing.assert_close(evaluate_tiny_ffn(mlp, x), expected, rtol=0, atol=0)


def test_internal_ffn_rescale_reports_fp16_underflow_and_rejects_weight_overflow():
    torch = pytest.importorskip("torch")
    model = tiny_language_model(up=2. ** -24)
    report = export.rescale_language_ffn(model, 16)
    assert report["up_weight_nonzero_to_zero_total"] == 18
    model = tiny_language_model(down=20000.)
    with pytest.raises(ValueError, match="overflow language down"):
        export.rescale_language_ffn(model, 4)
    for factor in (0, 1):
        assert not export.rescale_language_ffn(NS(), factor)["enabled"]
    with pytest.raises(ValueError, match="power of two"):
        export.rescale_language_ffn(NS(), 3)


@pytest.mark.parametrize("gate,up,gate_has_inf", [(300., 300., False), (float("inf"), 2., True)])
def test_calibration_diagnostics_distinguish_projection_inf_from_glu_overflow(gate, up, gate_has_inf):
    torch = pytest.importorskip("torch")
    class TensorQuantizer(torch.nn.Module):
        def forward(self, x): return x
    class Down(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.input_quantizer = TensorQuantizer()
        def forward(self, x): return self.input_quantizer(x)
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16)
            self.up_proj = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16)
            self.act_fn = torch.nn.Identity()
            self.down_proj = Down()
            with torch.no_grad():
                self.gate_proj.weight.fill_(gate); self.up_proj.weight.fill_(up)
        def forward(self, x): return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    model = torch.nn.Module()
    model.paligemma = torch.nn.Module()
    model.paligemma.language_model = torch.nn.Module()
    layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for layer in layers: layer.mlp = MLP()
    model.paligemma.language_model.layers = layers
    with export.calibration_input_trace(model) as trace:
        layers[0].mlp(torch.ones((1, 1, 1), dtype=torch.float16))
        layers[1].mlp(torch.ones((1, 1, 1), dtype=torch.float16))
        trace["prefix_pad_mask"] = torch.tensor([[True]])
        assert trace["projection_layer"] == "paligemma.language_model.layers.1.mlp"
        assert set(trace["projections"]) == {"gate_proj", "up_proj"}
        report = export.calibration_failure_details(trace, sample_id="valid_row", error=ValueError("inf"))
        assert report["projection_layer_matches_failure"]
        assert report["preceding_projections"]["gate_proj"]["inf_elements"] == int(gate_has_inf)
        assert report["preceding_projections"]["up_proj"]["inf_elements"] == 0
        factors = report["nonfinite_glu_factor_samples"]
        assert factors["up_values"] == [up]
        assert factors["raw_gate_values"] == (["inf"] if gate_has_inf else [gate])
        assert factors["product_fp32_values"] == (["inf"] if gate_has_inf else [90000.])
        assert report["nonfinite_valid_prefix_rows"] == 1
        json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("filename", ["export_fp8.py", "build_engine.py"])
def test_cli_help_needs_no_modelopt_tensorrt_or_gpu(filename):
    result = subprocess.run([sys.executable, str(TOOL_DIR / filename), "--help"], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
