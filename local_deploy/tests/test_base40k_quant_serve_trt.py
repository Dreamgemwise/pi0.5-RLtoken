"""Offline serving contract and CPU-only input/output parity checks."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "local_deploy/base40k_quant/serve_trt.py"
spec = importlib.util.spec_from_file_location("base40k_quant_serve_test", TOOL)
serve = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = serve
spec.loader.exec_module(serve)


def observation():
    return {
        "observation/joint_position": np.asarray([.1, -.2, .3, -2., .2, 1.5, .8], np.float32),
        "observation/gripper_position": np.asarray([.3], np.float32),
        "observation/exterior_image_1_left": np.arange(224 * 224 * 3, dtype=np.uint8).reshape(224, 224, 3),
        "observation/wrist_image_left": np.full((224, 224, 3), 128, np.uint8),
        "prompt": "Insert the red block into the green block",
        "action_space": "absolute_cartesian_pose",
    }


def transformed():
    return dict(image=dict(zip(serve.IMAGE_KEYS, [observation()["observation/exterior_image_1_left"],
        observation()["observation/wrist_image_left"], np.zeros((224, 224, 3), np.uint8)], strict=True)),
        image_mask=dict(zip(serve.IMAGE_KEYS, [True, True, False], strict=True)),
        state=np.zeros(32, np.float32), tokenized_prompt=np.arange(200, dtype=np.int64),
        tokenized_prompt_mask=np.arange(200) < 40)


def noise():
    return np.random.default_rng(42).standard_normal((50, 32)).astype(np.float16).astype(np.float32)


def test_wire_observation_does_not_apply_second_joint7_offset():
    original = observation()
    valid = serve.validate_observation(original)
    np.testing.assert_array_equal(valid["observation/joint_position"], original["observation/joint_position"])
    valid["observation/joint_position"][6] = 999
    assert original["observation/joint_position"][6] == np.float32(.8)


@pytest.mark.parametrize("field", sorted(serve.RTC_FIELDS))
def test_rejects_rtc_for_ordinary_graph(field):
    value = observation(); value[field] = False
    with pytest.raises(ValueError, match="does not implement RTC"):
        serve.validate_observation(value)


@pytest.mark.parametrize("key,value", [
    ("observation/joint_position", np.zeros(8)),
    ("observation/gripper_position", np.asarray([1.1])),
    ("observation/exterior_image_1_left", np.zeros((3, 224, 224), np.uint8)),
    ("prompt", ""), ("action_space", "joint_position"),
])
def test_rejects_incompatible_wire_observation(key, value):
    obs = observation(); obs[key] = value
    with pytest.raises(ValueError):serve.validate_observation(obs)


def test_input_preparation_matches_export_torch_from_dict_exactly():
    """Exercise the exporter's actual Observation path with CPU Torch only."""
    import torch
    from openpi.models.model import Observation
    processed = transformed()
    converted = {"image": {k: torch.from_numpy(v.copy())[None] for k,v in processed["image"].items()},
        "image_mask": {k: torch.as_tensor([v]) for k,v in processed["image_mask"].items()},
        "state": torch.from_numpy(processed["state"])[None],
        "tokenized_prompt": torch.from_numpy(processed["tokenized_prompt"])[None],
        "tokenized_prompt_mask": torch.from_numpy(processed["tokenized_prompt_mask"])[None]}
    obs = Observation.from_dict(converted)
    expected = dict(images=torch.cat([obs.images[k] for k in serve.IMAGE_KEYS], dim=1).half().numpy(),
        img_masks=torch.stack([obs.image_masks[k] for k in serve.IMAGE_KEYS], dim=1).numpy(),
        lang_tokens=obs.tokenized_prompt.numpy(), lang_masks=obs.tokenized_prompt_mask.numpy(),
        state=obs.state.half().numpy(), noise=noise()[None].astype(np.float16))
    actual = serve.prepare_inputs(processed, noise())
    for key in serve.INPUT_SHAPES:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
        assert actual[key].dtype == expected[key].dtype


def test_nonrepresentable_noise_rounds_once_and_overflow_rejected():
    x = np.full((50, 32), .1234567, np.float32)
    actual = serve.validated_noise(x[None])
    np.testing.assert_array_equal(actual, x.astype(np.float16).astype(np.float32))
    with pytest.raises(ValueError, match="overflows"):
        serve.validated_noise(np.full((50, 32), 1e6))


def test_mock_runner_produces_physical_output_without_post_filtering():
    internal = np.zeros((1, 50, 32), np.float32)
    internal[..., 7] = 1.25
    seen = []
    def runner(inputs):
        seen.append(inputs)
        return internal
    def output_fn(data):return {"actions": data["actions"][:, :8] + np.arange(8, dtype=np.float32)}
    policy = serve.TensorRTPolicy(runner, lambda _: transformed(), output_fn, {}, fixed_noise=noise())
    actual, normalized, used = policy.predict(observation())
    np.testing.assert_array_equal(actual["actions"], internal[0, :, :8] + np.arange(8))
    np.testing.assert_array_equal(used, noise())
    np.testing.assert_array_equal(normalized, internal[0])
    assert actual["actions"].shape == (50, 8)
    assert actual["actions"][0, 7] == 8.25  # no gripper clamp
    assert seen[0]["noise"].shape == (1, 50, 32)
    assert policy.metadata["input_joint7_already_offset"] is True


def test_engine_signature_rejects_h15_or_token208():
    class Engine:
        num_io_tensors = 7
        def get_tensor_name(self, i):return (*serve.INPUT_SHAPES, "actions")[i]
        def get_tensor_mode(self, name):return "input" if name in serve.INPUT_SHAPES else "output"
        def get_tensor_shape(self, name):
            if name == "noise":return (1, 15, 32)
            return serve.INPUT_SHAPES.get(name, serve.OUTPUT_SHAPE)
    trt = SimpleNamespace(TensorIOMode=SimpleNamespace(INPUT="input"))
    with pytest.raises(ValueError, match="H50"):
        serve.validate_engine_signature(Engine(), trt)


def test_offline_archive_preserves_fixture_ids_noise_and_metrics_contract(tmp_path):
    helpers = serve.fixture_helpers()
    raw = np.array([.1, -.2, .3, -2., .2, 1.5, .8, .3], np.float32)
    model = helpers.model_joint_state(raw)
    pose = np.array([.5, .1, .2, 0., 0., 0., 1., .3], np.float32)
    sample = dict(front_rgb=observation()["observation/exterior_image_1_left"],
        wrist_rgb=observation()["observation/wrist_image_left"], raw_joint_state=raw,
        model_joint_state=model, recorded_cartesian_state=pose, recorded_action=pose,
        noise=noise(), prompt=np.asarray(observation()["prompt"]))
    policy = serve.TensorRTPolicy(lambda _: np.zeros((1,50,32),np.float32), lambda _:transformed(),
        lambda _:dict(actions=np.tile(pose,(50,1))), {})
    record = dict(id="evaluation_episode001_frame001", split="evaluation", noise_sha256=serve.array_sha256(noise()))
    output = tmp_path / "prediction.npz"
    serve.offline_predictions(policy, [(record,sample)], output)
    with np.load(output) as archive:
        assert archive["fixture_ids"].tolist() == [record["id"]]
        assert archive["noise_sha256"].tolist() == [record["noise_sha256"]]
        assert archive["actions"].shape == (1,50,8)
    assert json.loads(output.with_suffix(".json").read_text())["robot_connections"] == 0
    with pytest.raises(ValueError, match="replace"):
        serve.offline_predictions(policy, [(record,sample)], output)


def test_actual_main_config_tokenization_and_assets_match_serving(monkeypatch):
    """Real saved stats/tokenizer, while parameter restore/network are forbidden."""
    from openpi import transforms
    from openpi.shared import download, normalize
    from openpi.training import config
    checkpoint = next((ROOT / "checkpoints/pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k").glob("*/39999"))
    tokenizer = ROOT / ".cache/openpi/big_vision/paligemma_tokenizer.model"
    def local_only(url, **kwargs):
        if str(url) == "gs://big_vision/paligemma_tokenizer.model":return tokenizer
        path = Path(url)
        if not path.is_absolute():path = ROOT / path
        assert path.exists(), f"Network forbidden: {url}"
        return path
    monkeypatch.setattr(download,"maybe_download",local_only)
    metadata,stats_path = serve.load_assets(checkpoint)
    actual_input,actual_output = serve.canonical_transforms(stats_path,tokenizer)
    cfg = config.get_config("pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k")
    data = cfg.data.create(cfg.assets_dirs,cfg.model)
    stats = normalize.deserialize_json(stats_path.read_text())
    expected_input = transforms.compose([transforms.InjectDefaultPrompt(None),*data.data_transforms.inputs,
        transforms.Normalize(stats,use_quantiles=data.use_quantile_norm),*data.model_transforms.inputs])
    expected_output = transforms.compose([*data.model_transforms.outputs,
        transforms.Unnormalize(stats,use_quantiles=data.use_quantile_norm),*data.data_transforms.outputs])
    actual,expected = actual_input(copy.deepcopy(observation())),expected_input(copy.deepcopy(observation()))
    for key in ("state","tokenized_prompt","tokenized_prompt_mask"):
        np.testing.assert_array_equal(actual[key],expected[key],err_msg=key)
    assert len(actual["tokenized_prompt"]) == 200
    z = dict(state=actual["state"],actions=np.linspace(-1,1,50*32).reshape(50,32).astype(np.float32))
    np.testing.assert_array_equal(actual_output(copy.deepcopy(z))["actions"],expected_output(copy.deepcopy(z))["actions"])
    assert metadata["initialization_model"] == "pi05_base"


def test_help_does_not_import_tensorrt_or_require_cuda():
    result = subprocess.run([sys.executable,str(TOOL),"--help"],capture_output=True,text=True,
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"","JAX_PLATFORMS":"cpu"},timeout=10)
    assert result.returncode == 0,result.stderr
    assert "--fixtures" in result.stdout
