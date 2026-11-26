"""CPU fixture/config/archive checks; never load the full model or a GPU."""
import dataclasses
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_deploy.base40k_quant import convert, fixtures, metrics, reference


@dataclasses.dataclass(frozen=True)
class Model:
    pi05: bool = True
    action_horizon: int = 50
    action_dim: int = 32
    max_token_len: int = 200
    image_lora_rank: int = 0
    paligemma_variant: str = "gemma_2b_lora"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "bfloat16"


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    model: Model
    policy_metadata: dict
    name: str = fixtures.CONFIG_NAME


def train_config():
    return TrainConfig(Model(), {"action_space": "absolute_cartesian_pose", "action_dim": 8,
                                 "initialization_model": "pi05_base", "rtc_enabled": False})


def test_dense_config_changes_only_language_adapter_variant():
    source = train_config()
    assert reference.reference_config(source, "original") is source
    dense = reference.reference_config(source, "dense")
    expected = dataclasses.replace(source.model, paligemma_variant="gemma_2b")
    assert dense.model == expected and source.model.paligemma_variant == "gemma_2b_lora"
    assert dense.policy_metadata is source.policy_metadata


@pytest.mark.parametrize("change", [{"action_horizon": 15}, {"max_token_len": 48},
                                    {"action_dim": 8}, {"image_lora_rank": 16},
                                    {"paligemma_variant": "gemma_2b"}])
def test_other_models_cannot_be_used_as_original_reference(change):
    config = dataclasses.replace(train_config(), model=dataclasses.replace(Model(), **change))
    with pytest.raises(ValueError):
        reference.reference_config(config, "original")


def test_offline_download_guard_resolves_cache_without_calling_downloader(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    resource = cache / "big_vision/paligemma_tokenizer.model"
    resource.parent.mkdir(parents=True); resource.write_bytes(b"fixed tokenizer")
    monkeypatch.setenv("OPENPI_DATA_HOME", str(cache))
    def forbidden(*args, **kwargs):
        raise AssertionError("Real download function must never be called")
    module = SimpleNamespace(maybe_download=forbidden)
    with reference.offline_downloads(module) as receipts:
        assert module.maybe_download("gs://big_vision/paligemma_tokenizer.model") == resource
        assert module.maybe_download(str(resource)) == resource
        with pytest.raises(FileNotFoundError):
            module.maybe_download("gs://missing/not-cached")
        with pytest.raises(ValueError):
            module.maybe_download("gs://big_vision/paligemma_tokenizer.model", force_download=True)
    assert module.maybe_download is forbidden and len(receipts) == 2
    assert receipts[0]["sha256"] == convert.sha256_file(resource)


def checkpoint(tmp_path, *, dense=False):
    root = tmp_path / ("dense" if dense else "39999")
    (root / "params").mkdir(parents=True)
    (root / "assets" / fixtures.DATASET_ID).mkdir(parents=True)
    metadata = dict(convert.EXPECTED, policy_dt=1 / 15, action_dt=1 / 15,
                    joint7_input_offset_rad=float(fixtures.JOINT7_INPUT_OFFSET_RAD), joint7_output_offset_rad=0.0)
    (root / "assets/conversion_policy_metadata.json").write_text(json.dumps(metadata))
    (root / "assets" / fixtures.DATASET_ID / "norm_stats.json").write_text('{"norm_stats":{}}')
    (root / "_CHECKPOINT_METADATA").write_text('{"commit_timestamp_nsecs":1}')
    names = set(convert.PAIRS) | {f"params.fake_{index}.value" for index in range(46)}
    if not dense:
        names |= {name for pair in convert.PAIRS.values() for name in pair}
    (root / "params/_METADATA").write_text(json.dumps({"tree_metadata":{str(tuple(name.split('.'))):{} for name in names}}))
    if dense:
        (root / "lora_merge_report.json").write_text(json.dumps({"complete":True, "source_arrays":61,
            "output_arrays":51, "merged":[{}] * 5, "canonical_source_precision":"bfloat16",
            "factor_precision":"bfloat16_before_FP32_fold"}))
    return root


def test_original_and_dense_checkpoint_contracts_are_distinct(tmp_path):
    original = checkpoint(tmp_path)
    dense = checkpoint(tmp_path, dense=True)
    assert reference.checkpoint_contract(original, "original")["variant"] == "original"
    assert "merge_report_sha256" in reference.checkpoint_contract(dense, "dense")
    with pytest.raises((ValueError, FileNotFoundError)):
        reference.checkpoint_contract(original, "dense")
    with pytest.raises(ValueError):
        reference.checkpoint_contract(dense, "original")
    (dense / "model.safetensors").write_bytes(b"not JAX")
    with pytest.raises(ValueError):
        reference.checkpoint_contract(dense, "dense")


def make_fixtures(tmp_path, count=16):
    root = tmp_path / "fixtures"; root.mkdir()
    entries = []
    for index in range(count):
        state = np.asarray([.1, .2, -.1, -2.3, .2, 2.1, 1.3, .4], np.float32)
        pose = np.asarray([.5, .1, .2, 0, 0, 0, 1, .4], np.float32)
        sample = {"front_rgb":np.full((224,224,3),index,np.uint8),
                  "wrist_rgb":np.full((224,224,3),index+1,np.uint8),
                  "raw_joint_state":state, "model_joint_state":fixtures.model_joint_state(state),
                  "prompt":np.asarray("Insert the red block into the green block"),
                  "noise":fixtures.fixed_noise(17,20,index),
                  "recorded_cartesian_state":pose, "recorded_action":pose.copy()}
        path = root / f"fixture_{index}.npz"; np.savez_compressed(path, **sample)
        entries.append({"id":f"sample_{index}", "split":"evaluation", "episode":20, "frame":index,
                        "file":path.name, "file_sha256":fixtures.sha256(path),
                        **{key+"_sha256":fixtures.array_sha256(sample[key])
                           for key in ("noise","front_rgb","wrist_rgb")}})
    manifest = {"format":"base40k_quant_fixtures_v1", "config_name":fixtures.CONFIG_NAME,
                "action_horizon":50, "model_action_dim":32, "physical_action_dim":8, "samples":entries}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


class FakePolicy:
    def __init__(self, *, nonfinite=False, mutate=False):
        self.inputs=[]; self.nonfinite=nonfinite; self.mutate=mutate
    def infer(self, observation, *, noise):
        assert observation["action_space"] == "absolute_cartesian_pose"
        self.inputs.append((observation, noise.copy()))
        actions = noise[:, :8].copy()
        actions[:,3:7] = [0,0,0,1]; actions[:,7]=.4
        if self.nonfinite:actions[0,0]=np.nan
        if self.mutate:noise[0,0]+=1
        return {"actions":actions}


def test_two_variants_share_fixture_order_noise_and_physical_archive_contract(tmp_path, monkeypatch):
    original = checkpoint(tmp_path); dense = checkpoint(tmp_path, dense=True)
    inputs = make_fixtures(tmp_path)
    policies=[]
    def factory(path, variant, steps):
        assert steps == 10
        policies.append(FakePolicy())
        return policies[-1], {"max_token_len":200,"action_horizon":50}, {"backend":"cpu_test_double"}
    monkeypatch.setattr(reference, "load_policy", factory)
    output1, output2 = tmp_path/"results/original.npz", tmp_path/"results/dense.npz"
    first=reference.run_reference(original,inputs,output1,variant="original")
    second=reference.run_reference(dense,inputs,output2,variant="dense")
    comparison=metrics.compare_archives(output1,output2,comparison_label="original_to_dense_test_double")
    assert first["complete"] and second["all_finite"] and first["actions_shape"] == [16,50,8]
    assert first["runtime"]["backend"] == "cpu_test_double"
    assert comparison["same_noise_hashes_verified"] and comparison["translation_l2_mm"]["maximum"] == 0
    for left,right in zip(policies[0].inputs,policies[1].inputs,strict=True):
        assert np.array_equal(left[1],right[1])
        assert left[0]["observation/joint_position"][6] == np.float32(1.3)-fixtures.JOINT7_INPUT_OFFSET_RAD
    with pytest.raises(ValueError):
        reference.run_reference(original,inputs,output1,variant="original")


def test_missing_evaluation_samples_rejected_before_model_load(tmp_path, monkeypatch):
    source=checkpoint(tmp_path); inputs=make_fixtures(tmp_path,count=1)
    monkeypatch.setattr(reference,"load_policy",lambda *args:pytest.fail("Must not load a model"))
    with pytest.raises(ValueError, match="Expected 16"):
        reference.run_reference(source,inputs,tmp_path/"output.npz",variant="original")


@pytest.mark.parametrize("kind", ["nonfinite", "mutate"])
def test_bad_predictions_or_mutated_noise_retains_diagnostic_report(tmp_path, monkeypatch, kind):
    source=checkpoint(tmp_path); inputs=make_fixtures(tmp_path,count=1)
    policy=FakePolicy(nonfinite=kind=="nonfinite",mutate=kind=="mutate")
    monkeypatch.setattr(reference,"load_policy",lambda *args:(policy,{}, {"backend":"cpu_test_double"}))
    output=tmp_path/"bad.npz"
    with pytest.raises(ValueError):
        reference.run_reference(source,inputs,output,variant="original",expected_samples=1)
    report=json.loads(output.with_suffix('.report.json').read_text())
    assert "error" in report
    if kind=="nonfinite":
        assert output.exists() and not report["all_finite"] and report["nonfinite_elements"] == 1
    else:
        assert not output.exists() and not report["complete"]


@pytest.mark.parametrize("platform", ["cpu", "cuda", "gpu"])
def test_cli_platform_preserves_explicit_nvidia_backend_without_initializing_jax(monkeypatch, platform):
    monkeypatch.setenv("JAX_PLATFORMS", "prior_value")
    monkeypatch.setattr(sys, "argv", ["reference.py", "--checkpoint", "checkpoint", "--fixtures", "fixtures",
                                      "--output", "output.npz", "--variant", "original", "--platform", platform])
    monkeypatch.setattr(reference, "run_reference", lambda *args, **kwargs:{"all_finite":True})
    reference.main()
    assert os.environ["JAX_PLATFORMS"] == platform
