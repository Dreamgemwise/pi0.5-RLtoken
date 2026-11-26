"""Conversion contracts and bounded-memory primitives; no GPU or full model."""
import base64
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import ml_dtypes
import numpy as np
import pytest
import tensorstore as ts


MODULE = Path(__file__).resolve().parents[1] / "local_deploy/base40k_quant/convert.py"
spec = importlib.util.spec_from_file_location("base40k_quant_convert_tested", MODULE)
convert = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = convert
spec.loader.exec_module(convert)


def source_fixture(tmp_path, *, create_arrays=False):
    source = tmp_path / "original" / "39999"
    (source / "params/array_metadatas").mkdir(parents=True)
    (source / "assets" / convert.ASSET_ID).mkdir(parents=True)
    metadata = dict(convert.EXPECTED, policy_dt=1 / 15, action_dt=1 / 15,
                    joint7_input_offset_rad=float(np.float32(np.pi / 4)), joint7_output_offset_rad=0.0)
    (source / "assets/conversion_policy_metadata.json").write_text(json.dumps(metadata))
    (source / "assets" / convert.ASSET_ID / "norm_stats.json").write_text('{"norm_stats":{}}')
    (source / "_CHECKPOINT_METADATA").write_text(json.dumps(dict(commit_timestamp_nsecs=123,
                                                                  item_handlers={"params": "tree", "train_state": "tree"})))
    names = set(convert.PAIRS) | {name for pair in convert.PAIRS.values() for name in pair}
    names |= {f"params.test_dense_{i}.value" for i in range(46)}
    shapes = {name:(3, 5) for name in names}
    for weight, (a, b) in convert.PAIRS.items():
        shapes[weight] = (2, 2, 8, 12)
        shapes[a] = (2, 2, 8, 16)
        shapes[b] = (2, 2, 16, 12)
    tree = {str(tuple(name.split("."))): {"value_metadata": {"write_shape":list(shapes[name])}}
            for name in sorted(names)}
    (source / "params/_METADATA").write_text(json.dumps({"tree_metadata":tree}))
    (source / "params/_sharding").write_text(json.dumps({base64.b64encode(n.encode()).decode():"sharding" for n in names}))
    (source / "params/array_metadatas/process_0").write_text(json.dumps({"array_metadatas":[
        {"array_metadata": {"param_name":n,"write_shape":list(shapes[n])}} for n in names]}))
    rng = np.random.default_rng(3)
    values = {}
    if create_arrays:
        for name in sorted(names):
            value = rng.normal(0, .1 if "lora" in name else 1.0, shapes[name]).astype(np.float32)
            if name in convert.PAIRS:value = value.astype(ml_dtypes.bfloat16)
            store = ts.open(dict(driver="zarr", kvstore=convert.kv_spec(source / "params"), path=name + "/",
                                 metadata=dict(shape=list(value.shape), chunks=list(value.shape),
                                               dtype="bfloat16" if value.dtype == ml_dtypes.bfloat16 else "<f4")),
                            create=True, open=False).result()
            store.write(value).result(); values[name] = value
    return source, values


def test_source_contract_selects_only_the_requested_base_h50_recipe(tmp_path):
    source, _ = source_fixture(tmp_path)
    _, names = convert.source_contract(source)
    assert len(names) == 61


@pytest.mark.parametrize("key,value", [
    ("initialization_model", "pi05_droid"), ("action_horizon", 15),
    ("action_space", "joint_position"), ("orientation", "quaternion_wxyz"),
    ("image_lora_rank", 16), ("training_image_encoder_full", False),
    ("training_action_expert_full", False), ("language_lora_rank", 32),
    ("optimizer_updates", 20000), ("rtc_enabled", True),
    ("action_dim", True), ("joint7_output_offset_rad", .785398),
])
def test_wrong_checkpoint_identity_or_scope_rejected(tmp_path, key, value):
    source, _ = source_fixture(tmp_path)
    marker = source / "assets/conversion_policy_metadata.json"
    data = json.loads(marker.read_text()); data[key] = value; marker.write_text(json.dumps(data))
    with pytest.raises(ValueError):convert.source_contract(source)


def test_uncommitted_or_wrong_lora_tree_rejected(tmp_path):
    source, _ = source_fixture(tmp_path)
    marker = source / "_CHECKPOINT_METADATA"; marker.write_text('{"commit_timestamp_nsecs":null}')
    with pytest.raises(ValueError):convert.source_contract(source)
    marker.write_text('{"commit_timestamp_nsecs":123}')
    metadata = source / "params/_METADATA"; data = json.loads(metadata.read_text()); data['tree_metadata'].pop(next(iter(data['tree_metadata'])))
    metadata.write_text(json.dumps(data))
    with pytest.raises(ValueError):convert.source_contract(source)


@pytest.mark.parametrize("shape", [(7,), (3, 5), (2, 3, 11), (2, 2, 8, 12), ()])
def test_stream_slices_cover_c_order_once_without_oversized_blocks(shape):
    array = np.arange(max(1,np.prod(shape)),dtype=np.float32).reshape(shape)
    pieces = [np.ascontiguousarray(array[s]).view(np.uint8).tobytes()
              for s in convert.iter_c_slices(shape, max_bytes=32, itemsize=4)]
    assert all(len(x)<=32 for x in pieces)
    assert b''.join(pieces)==array.tobytes()


def test_canonical_bf16_factors_are_folded_with_scale_one():
    rng = np.random.default_rng(5)
    weight = rng.normal(0, 1, (17, 23)).astype(np.float32)
    a = rng.normal(0, .1, (17, 16)).astype(np.float32)
    b = rng.normal(0, .1, (16, 23)).astype(np.float32)
    actual, report = convert.merge_block(weight,a,b)
    bf = lambda x:x.astype(ml_dtypes.bfloat16).astype(np.float32)
    expected = (bf(weight)+bf(a)@bf(b)).astype(ml_dtypes.bfloat16)
    assert np.array_equal(actual.view(np.uint16),expected.view(np.uint16))
    assert report['effective_scale']==1.0 and report['rank']==16
    assert report['fp32_algebra']['relative_l2']<1e-5
    assert 'not BF16 branch execution' in report['note']


@pytest.mark.parametrize("kind,equation,shape", [
    ("q", "BTD,NDH->BTNH", (3, 4, 5)),
    ("kv", "BSD,2KDH->2BSKH", (2, 2, 4, 5)),
    ("o", "BTNH,NHD->BTD", (3, 5, 4)),
])
def test_attention_folding_matches_actual_native_lora_equations_including_head_reduction(kind, equation, shape):
    # Execute the source equation generator, not a shape-only LoRA assumption.
    sys.path.insert(0, str(MODULE.parents[2] / 'src'))
    from openpi.models import lora
    config = lora.LoRAConfig(rank=16, alpha=16.0)
    native = lora.Einsum(shape=shape, lora_config=config)
    equation_a, equation_b = native._make_lora_eqns(equation)
    # NumPy only accepts alphabetic axis labels; native JAX also permits `2`.
    einsum = lambda eqn,*args:np.einsum(eqn.replace('2','Z'),*args)
    rng = np.random.default_rng(73)
    weight = rng.normal(size=shape)
    a = rng.normal(size=(*shape[:-1], 16))
    b = rng.normal(size=(*shape[:-2], 16, shape[-1]))
    x = rng.normal(size=(2, 7, *shape[:2])) if kind == 'o' else rng.normal(size=(2,7,shape[-2]))
    reference = einsum(equation,x,weight) + einsum(equation_b,einsum(equation_a,x,a),b)*config.scaling_value
    effective_b = b.sum(axis=0) if kind == 'o' else b
    actual = einsum(equation,x,weight+np.matmul(a,effective_b))
    np.testing.assert_allclose(actual,reference,rtol=1e-12,atol=1e-12)
    if kind == 'o':
        assert (equation_a,equation_b) == ('BTNH,NHL->BTL','BTL,NLD->BTD')
        naive = einsum(equation,x,weight+np.matmul(a,b))
        assert np.max(np.abs(naive-reference)) > 1


@pytest.mark.parametrize("kind", ['gating','linear'])
def test_ffn_folding_matches_actual_native_dot_for_each_independent_gating_branch(monkeypatch, kind):
    sys.path.insert(0, str(MODULE.parents[2] / 'src'))
    from openpi.models import lora
    # Run the real _dot source function with NumPy primitives to avoid JAX/GPU
    # initialization; its operation order, casts and absence of scale stay intact.
    monkeypatch.setattr(lora,'jnp',np)
    rng = np.random.default_rng(21)
    ff = lora.FeedForward(features=4,hidden_dim=5,lora_config=lora.LoRAConfig(rank=16,alpha=16))
    branches = 2 if kind == 'gating' else 1
    width,out = (4,5) if kind == 'gating' else (5,4)
    x = rng.normal(size=(2,7,width))
    for _branch in range(branches):
        weight = rng.normal(size=(width,out));a = rng.normal(size=(width,16));b = rng.normal(size=(16,out))
        reference = ff._dot(x,weight,(a,b))
        np.testing.assert_allclose(x@(weight+a@b),reference,rtol=1e-12,atol=1e-12)


def test_attention_output_reduces_canonical_b_heads_without_extra_bf16_rounding():
    weight = np.zeros((1,1),np.float32)
    a = np.zeros((1,16),np.float32);a[0,0] = 1.5
    b = np.zeros((2,16,1),np.float32);b[0,0,0] = 1;b[1,0,0] = 1/256
    actual,report = convert.merge_attention_output_block(weight,a,b)
    assert float(actual[0,0]) == 1.5078125
    assert float(actual[0,0]) != float((a@b.sum(axis=0).astype(ml_dtypes.bfloat16).astype(np.float32))[0,0])
    assert report['factor_b_heads'] == 2
    assert report['native_lora_equations'] == ['BTNH,NHL->BTL','BTL,NLD->BTD']


def test_bad_lora_rank_and_nonfinite_values_rejected():
    with pytest.raises(ValueError):convert.merge_block(np.ones((3,4)),np.ones((3,8)),np.ones((8,4)))
    with pytest.raises(ValueError):convert.merge_block(np.full((3,4),np.nan),np.ones((3,16)),np.ones((16,4)))


@pytest.mark.parametrize("cache_bytes", [32 << 20, 8 << 30])
def test_full_streamed_fold_preserves_source_and_prunes_only_lora(tmp_path, cache_bytes):
    source, values = source_fixture(tmp_path,create_arrays=True)
    before = {str(p.relative_to(source)):convert.sha256_file(p) for p in source.rglob('*') if p.is_file()}
    dense = tmp_path / 'dense'
    report = convert.fold_checkpoint(source,dense,max_chunk_bytes=128,cache_bytes=cache_bytes)
    assert report['complete'] and report['source_arrays']==61 and report['output_arrays']==51
    assert report['cache_bytes'] == cache_bytes
    assert report['lora_math_version'] == 2
    assert len(report['adapters'])==10 and len(report['merged'])==5
    _, names = convert.array_metadata(dense); assert len(names)==51 and not any('lora' in n for n in names)
    context = ts.Context()
    for name in names:
        array = convert.array_handle(dense,name,context).read().result()
        assert array.dtype==ml_dtypes.bfloat16
        if name not in convert.PAIRS:
            assert np.array_equal(array.view(np.uint16),values[name].astype(ml_dtypes.bfloat16).view(np.uint16))
    after = {str(p.relative_to(source)):convert.sha256_file(p) for p in source.rglob('*') if p.is_file()}
    assert before==after
    assert (dense/'assets/conversion_policy_metadata.json').read_bytes()==(source/'assets/conversion_policy_metadata.json').read_bytes()
    assert all(item['canonical_unchanged'] for item in report['arrays'] if item['name'] not in convert.PAIRS)
    assert all('sha256' in value for value in report['dense_files'].values())


def test_fold_refuses_source_mutation_or_existing_destination(tmp_path):
    source, _ = source_fixture(tmp_path)
    with pytest.raises(ValueError):convert.fold_checkpoint(source,source/'derived')
    existing = tmp_path/'existing';existing.mkdir()
    with pytest.raises(ValueError):convert.fold_checkpoint(source,existing)
    with pytest.raises(ValueError):convert.fold_checkpoint(source,tmp_path/'new',cache_bytes=0)
    with pytest.raises(ValueError):convert.fold_checkpoint(source,tmp_path/'new',output_chunk_bytes=-1)


@pytest.mark.parametrize("shape,matrix", [
    ((27, 1152, 4304), False), ((18, 2, 2048, 8192), True),
    ((257152, 2048), False), ((2, 3, 5, 19), True),
])
def test_output_chunks_bound_working_memory_and_keep_matrix_leading_axes_single(shape, matrix):
    bound = 32 << 20
    chunks = convert.bounded_output_chunks(shape, output_chunk_bytes=bound,
                                           max_chunk_bytes=128 << 20, source_itemsize=4, matrix=matrix)
    assert np.prod(chunks) * 2 <= bound
    assert np.prod(chunks) * 4 <= 128 << 20
    assert all(0 < c <= s for c, s in zip(chunks, shape, strict=True))
    if matrix:assert chunks[:-2] == (1,) * (len(shape) - 2)


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("bound", [10, 64, 128])
def test_output_chunk_traversal_covers_once_in_hash_c_order(matrix, bound):
    array = np.arange(2*3*8*12, dtype=np.float32).reshape(2,3,8,12)
    chunks = convert.bounded_output_chunks(array.shape, output_chunk_bytes=bound,
                                           max_chunk_bytes=128, source_itemsize=4, matrix=matrix)
    visited = np.zeros(array.shape, dtype=np.int32)
    parts = []
    for selection in convert.output_chunk_slices(array.shape, chunks, matrix=matrix):
        visited[selection] += 1
        parts.append(np.ascontiguousarray(array[selection]).tobytes())
    assert np.all(visited == 1)
    assert b''.join(parts) == array.tobytes()


@pytest.mark.parametrize("output_chunk_bytes", [0, 10, 64])
def test_real_tensorstore_rechunked_fold_restores_identical_values_and_consistent_metadata(tmp_path, output_chunk_bytes):
    source, values = source_fixture(tmp_path, create_arrays=True)
    dense = tmp_path / 'rechunked'
    report = convert.fold_checkpoint(source, dense, max_chunk_bytes=128, output_chunk_bytes=output_chunk_bytes)
    assert report['output_chunk_bytes'] == output_chunk_bytes and report['array_hash_order'] == 'C'
    metadata = json.loads((dense / 'params/array_metadatas/process_0').read_text())
    chunks_by_name = {a['array_metadata']['param_name']:a['array_metadata']['chunk_shape']
                      for a in metadata['array_metadatas']}
    context = ts.Context()
    kv = ts.KvStore.open(convert.kv_spec(dense / 'params'), context=context).result()
    for item in report['arrays']:
        name = item['name']
        actual = convert.array_handle(dense, name, context).read().result()
        bf = lambda value:value.astype(ml_dtypes.bfloat16).astype(np.float32)
        expected = bf(values[name])
        if name in convert.PAIRS:
            a, b = convert.PAIRS[name]
            effective_b = bf(values[b])
            if name == convert.ATTENTION_OUTPUT_WEIGHT:effective_b = effective_b.sum(axis=1,keepdims=True)
            expected = expected + bf(values[a]) @ effective_b
        expected = expected.astype(ml_dtypes.bfloat16)
        assert np.array_equal(actual.view(np.uint16), expected.view(np.uint16))
        assert item['output_sha256'] == hashlib.sha256(expected.tobytes()).hexdigest()
        stored_chunks = json.loads(kv.read(name + '/.zarray').result().value)['chunks']
        assert stored_chunks == chunks_by_name[name] == item['output_chunk_shape']
        if output_chunk_bytes:assert np.prod(stored_chunks) * 2 <= output_chunk_bytes


def test_numpy_bf16_to_torch_is_lossless_and_does_not_expand_storage():
    import torch
    value = np.arange(30,dtype=np.float32).reshape(5,6).astype(ml_dtypes.bfloat16).T
    actual = convert.numpy_to_torch(value)
    assert actual.dtype==torch.bfloat16 and tuple(actual.shape)==value.shape
    assert actual.untyped_storage().nbytes()==value.nbytes
    assert np.array_equal(actual.view(torch.uint16).numpy(),value.view(np.uint16))


def test_streamed_safetensors_is_loadable_with_tied_aliases_and_zero_head(tmp_path):
    import torch
    import safetensors.torch
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=torch.nn.Parameter(torch.zeros(4,3,dtype=torch.bfloat16))
            self.head=self.embedding
            self.other=torch.nn.Parameter(torch.zeros(3,2,dtype=torch.bfloat16))
            self.unused=torch.nn.Parameter(torch.ones(5,2,dtype=torch.bfloat16))
    embedding=torch.arange(12,dtype=torch.bfloat16).reshape(4,3)
    other=torch.arange(6,dtype=torch.bfloat16).reshape(2,3).T
    state={'embedding':embedding,'head':embedding,'other':other,'unused':convert.ZeroTensor((5,2))}
    path=tmp_path/'model.safetensors'
    hashes=convert.write_bf16_safetensors(path,state,aliases={'head':'embedding'})
    assert not state and len(hashes)==3
    model=Tiny(); missing,unexpected=safetensors.torch.load_model(model,str(path),strict=True)
    assert not missing and not unexpected
    assert torch.equal(model.embedding,embedding) and torch.equal(model.other,other)
    assert model.embedding.data_ptr()==model.head.data_ptr() and model.unused.count_nonzero()==0
    loaded=safetensors.torch.load_file(str(path))
    for key,value in loaded.items():
        digest=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
        assert digest==hashes[key]['sha256']


def test_safetensors_rejects_nonfinite_tensors(tmp_path):
    import torch
    with pytest.raises(ValueError):
        convert.write_bf16_safetensors(tmp_path/'bad.safetensors',{'bad':torch.tensor([float('nan')])})
