#!/usr/bin/env python3
"""Run the Cartesian base40k H50 TensorRT engine without loading model weights.

The engine is device/TensorRT specific: build it separately on RTX 5090 and
Thor. Only checkpoint assets and a local SentencePiece model are needed here.
Wire observations follow the existing client contract: joint 7 already has
pi/4 subtracted. This server must not subtract it again. No RTC graph is
implemented by the ordinary six-input exported engine.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "packages/openpi-client/src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from openpi_client.base_policy import BasePolicy

HORIZON, ACTION_DIM, PHYSICAL_DIM, TOKEN_LENGTH = 50, 32, 8, 200
ASSET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
INPUT_SHAPES = dict(images=(1, 9, 224, 224), img_masks=(1, 3),
                    lang_tokens=(1, TOKEN_LENGTH), lang_masks=(1, TOKEN_LENGTH),
                    state=(1, ACTION_DIM), noise=(1, HORIZON, ACTION_DIM))
INPUT_DTYPES = dict(images=np.dtype("float16"), img_masks=np.dtype("bool"),
                    lang_tokens=np.dtype("int64"), lang_masks=np.dtype("bool"),
                    state=np.dtype("float16"), noise=np.dtype("float16"))
OUTPUT_SHAPE = (1, HORIZON, ACTION_DIM)
RTC_FIELDS = {"prev_action_chunk", "inference_delay", "execute_horizon", "enable_rtc",
              "mask_prefix_delay", "max_guidance_weight"}


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_assets(checkpoint: Path) -> tuple[dict, Path]:
    """Validate assets only; model.safetensors/Orbax parameters are never read."""
    assets = Path(checkpoint) / "assets"
    metadata = json.loads((assets / "conversion_policy_metadata.json").read_text())
    expected = dict(action_space="absolute_cartesian_pose", initialization_model="pi05_base",
                    action_horizon=HORIZON, action_dim=PHYSICAL_DIM, orientation="quaternion_xyzw",
                    base_frame="fr3_link0", target_frame="fr3_link8", position_units="m",
                    gripper_convention="closed_fraction", rtc_enabled=False,
                    training_recipe="cartesian_flange_vision_full_action_full_language_lora_40k",
                    training_image_encoder_full=True, training_action_expert_full=True,
                    training_language_backbone_frozen=True, image_lora_rank=0,
                    language_lora_rank=16, optimizer_updates=40000)
    for key, wanted in expected.items():
        require(type(metadata.get(key)) is type(wanted) and metadata[key] == wanted,
                f"Wrong Cartesian base40k assets: {key}")
    for key, wanted in (("policy_dt", 1 / 15), ("action_dt", 1 / 15),
                        ("joint7_input_offset_rad", np.pi / 4), ("joint7_output_offset_rad", 0.)):
        value = metadata.get(key)
        require(type(value) in (int, float) and math.isclose(value, wanted, abs_tol=1e-7, rel_tol=0),
                f"Wrong observation/action contract: {key}")
    stats_path = assets / ASSET_ID / "norm_stats.json"
    stats = json.loads(stats_path.read_text())["norm_stats"]
    require(set(stats) == {"state", "actions"}, "Expected state/actions normalization")
    for feature in stats.values():
        for key in ("mean", "std", "q01", "q99"):
            value = np.asarray(feature[key])
            require(value.shape == (PHYSICAL_DIM,) and np.isfinite(value).all(),
                    "Expected finite eight-dimensional normalization statistics")
        require(np.all(np.asarray(feature["q99"]) >= np.asarray(feature["q01"])),
                "Invalid normalization quantile order")
    return metadata, stats_path


def canonical_transforms(stats_path: Path, tokenizer_path: Path):
    """Reuse the main repository's transforms and exact Pi05 tokenization.

    PaligemmaTokenizer.__init__ normally calls a downloader. Constructing its
    existing tokenize implementation with an explicit local SentencePiece
    processor avoids both network access and changing the tokenizer algorithm.
    Imports may load Python JAX/Torch modules, but never instantiate a model or
    restore parameters. JAX transforms are kept on CPU.
    """
    tokenizer_path = Path(tokenizer_path).expanduser().resolve(strict=True)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from openpi import transforms
    from openpi.models.model import ModelType
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.policies.droid_policy import DroidInputs, DroidOutputs
    from openpi.shared.normalize import deserialize_json
    import sentencepiece

    tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    tokenizer._max_len = TOKEN_LENGTH
    tokenizer._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=tokenizer_path.read_bytes())
    stats = deserialize_json(Path(stats_path).read_text())
    inputs = transforms.compose([
        DroidInputs(model_type=ModelType.PI05),
        transforms.Normalize(stats, use_quantiles=True),
        transforms.ResizeImages(224, 224),
        transforms.TokenizePrompt(tokenizer, discrete_state_input=True),
        transforms.MakeActionLossMask(ACTION_DIM),
        transforms.PadStatesAndActions(ACTION_DIM),
    ])
    outputs = transforms.compose([
        transforms.Unnormalize(stats, use_quantiles=True), DroidOutputs(),
    ])
    return inputs, outputs


def validate_observation(obs: dict) -> dict:
    require(not (RTC_FIELDS & obs.keys()),
            "This ordinary six-input TensorRT engine does not implement RTC; use a non-RTC client")
    require(obs.get("action_space", "absolute_cartesian_pose") == "absolute_cartesian_pose",
            "Expected absolute_cartesian_pose action space")
    copied = dict(obs)
    for key, shape in (("observation/joint_position", (7,)), ("observation/gripper_position", (1,))):
        value = np.asarray(obs[key], dtype=np.float32)
        if key.endswith("gripper_position") and value.ndim == 0:
            value = value.reshape(1)
        require(value.shape == shape and np.isfinite(value).all(), f"Invalid {key}")
        copied[key] = value.copy()
    require(0 <= copied["observation/gripper_position"][0] <= 1, "Expected closed_fraction gripper state")
    for key in ("observation/exterior_image_1_left", "observation/wrist_image_left"):
        value = np.asarray(obs[key])
        require(value.dtype == np.uint8 and value.ndim == 3 and value.shape[-1] == 3
                and value.shape[0] > 0 and value.shape[1] > 0, f"Expected uint8 HWC RGB: {key}")
        copied[key] = value.copy()
    prompt = obs.get("prompt")
    require(isinstance(prompt, str) and bool(prompt.strip()), "Expected a nonempty text prompt")
    # Client already shifted joint 7. No raw hardware joint transform belongs here.
    return copied


def validated_noise(noise: np.ndarray) -> np.ndarray:
    value = np.asarray(noise)
    if value.shape == OUTPUT_SHAPE:
        value = value[0]
    require(value.shape == (HORIZON, ACTION_DIM) and np.issubdtype(value.dtype, np.floating)
            and np.isfinite(value).all(), "Expected finite noise[50,32] or noise[1,50,32]")
    require(np.max(np.abs(value)) <= np.finfo(np.float16).max, "Noise overflows FP16 engine input")
    return np.ascontiguousarray(value.astype(np.float16).astype(np.float32))


def prepare_inputs(processed: dict, noise: np.ndarray) -> dict[str, np.ndarray]:
    """Map canonical transformed data to the six FP16/BOOL/INT64 engine inputs."""
    images = []
    for key in IMAGE_KEYS:
        image = np.asarray(processed["image"][key])
        require(image.dtype == np.uint8 and image.shape == (224, 224, 3), f"Invalid canonical image {key}")
        image = image.astype(np.float32) / np.float32(255) * np.float32(2) - np.float32(1)
        images.append(image.transpose(2, 0, 1))
    values = dict(images=np.concatenate(images, axis=0)[None],
                  img_masks=np.asarray([[processed["image_mask"][key] for key in IMAGE_KEYS]]),
                  lang_tokens=np.asarray(processed["tokenized_prompt"])[None],
                  lang_masks=np.asarray(processed["tokenized_prompt_mask"])[None],
                  state=np.asarray(processed["state"])[None], noise=validated_noise(noise)[None])
    values = {name: np.ascontiguousarray(value, dtype=INPUT_DTYPES[name]) for name, value in values.items()}
    validate_engine_inputs(values)
    return values


def validate_engine_inputs(inputs: dict[str, np.ndarray]) -> None:
    require(set(inputs) == set(INPUT_SHAPES), "Expected exactly six engine inputs")
    for name, shape in INPUT_SHAPES.items():
        value = np.asarray(inputs[name])
        require(value.shape == shape and value.dtype == INPUT_DTYPES[name] and np.isfinite(value).all(),
                f"Wrong engine shape/dtype/value for {name}")


def validate_engine_signature(engine, trt) -> None:
    inputs, outputs = {}, []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs[name] = tuple(engine.get_tensor_shape(name))
        else:
            outputs.append(name)
    require(inputs == INPUT_SHAPES, "Engine inputs must be static H50 / token200 / action32")
    require(outputs == ["actions"] and tuple(engine.get_tensor_shape("actions")) == OUTPUT_SHAPE,
            "Expected engine output actions[1,50,32]")
    for name in inputs:
        require(np.dtype(trt.nptype(engine.get_tensor_dtype(name))) == INPUT_DTYPES[name],
                f"Wrong engine dtype for {name}")
    require(np.dtype(trt.nptype(engine.get_tensor_dtype("actions"))) in (np.dtype("float16"), np.dtype("float32")),
            "Expected floating-point engine output")


class TensorRTRunner:
    """Persistent CUDA buffers and one serialized TensorRT execution context."""

    def __init__(self, engine_path: Path, *, device: str = "cuda:0", expected_sha256: str | None = None):
        engine_path = Path(engine_path).resolve(strict=True)
        self.engine_sha256 = sha256(engine_path)
        require(expected_sha256 is None or self.engine_sha256 == expected_sha256, "Engine SHA256 mismatch")
        import tensorrt as trt
        import torch
        self._torch, self._device = torch, torch.device(device)
        require(self._device.type == "cuda", "TensorRT requires a CUDA device")
        require(torch.cuda.is_available(), "CUDA unavailable; install a TensorRT/PyTorch runtime for this device")
        self._lock = threading.Lock()
        with torch.cuda.device(self._device):
            self._logger = trt.Logger(trt.Logger.WARNING)
            trt.init_libnvinfer_plugins(self._logger, "")
            self._runtime = trt.Runtime(self._logger)
            self._engine = self._runtime.deserialize_cuda_engine(engine_path.read_bytes())
            require(self._engine is not None,
                    "Cannot deserialize engine; rebuild for this GPU architecture and TensorRT version")
            validate_engine_signature(self._engine, trt)
            self._context = self._engine.create_execution_context()
            require(self._context is not None, "Cannot create TensorRT context")
            self._stream = torch.cuda.Stream(device=self._device)
            self._buffers = {}
            for name in (*INPUT_SHAPES, "actions"):
                dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self._engine.get_tensor_dtype(name)))).dtype
                shape = OUTPUT_SHAPE if name == "actions" else INPUT_SHAPES[name]
                self._buffers[name] = torch.empty(shape, dtype=dtype, device=self._device)
                require(self._context.set_tensor_address(name, self._buffers[name].data_ptr()),
                        f"Cannot bind TensorRT buffer {name}")

    def __call__(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        validate_engine_inputs(inputs)
        torch = self._torch
        with self._lock, torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            for name, array in inputs.items():
                self._buffers[name].copy_(torch.from_numpy(array), non_blocking=False)
            require(self._context.execute_async_v3(self._stream.cuda_stream), "TensorRT execution failed")
            self._stream.synchronize()
            # Copy before the next request can reuse the persistent output buffer.
            value = self._buffers["actions"].float().cpu().numpy().copy()
        require(value.shape == OUTPUT_SHAPE and np.isfinite(value).all(), "Invalid normalized TensorRT actions")
        return value


class TensorRTPolicy(BasePolicy):
    def __init__(self, runner, input_transform, output_transform, metadata: dict, *, seed: int = 0,
                 fixed_noise: np.ndarray | None = None):
        self._runner = runner
        self._input_transform, self._output_transform = input_transform, output_transform
        self._metadata = dict(metadata, inference_backend="tensorrt_fp8", rtc_enabled=False,
                              input_joint7_already_offset=True)
        self._rng = np.random.default_rng(seed)
        self._noise_lock = threading.Lock()
        self._fixed_noise = None if fixed_noise is None else validated_noise(fixed_noise)

    @property
    def metadata(self) -> dict:
        return self._metadata.copy()

    def predict(self, obs: dict, *, noise: np.ndarray | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
        inputs = self._input_transform(validate_observation(obs))
        if noise is None:
            with self._noise_lock:
                noise = self._fixed_noise if self._fixed_noise is not None else self._rng.standard_normal((HORIZON, ACTION_DIM))
        used_noise = validated_noise(noise)
        engine_inputs = prepare_inputs(inputs, used_noise)
        started = time.perf_counter()
        normalized = np.asarray(self._runner(engine_inputs), dtype=np.float32)
        require(normalized.shape == OUTPUT_SHAPE and np.isfinite(normalized).all(), "Invalid normalized actions")
        infer_ms = (time.perf_counter() - started) * 1000
        outputs = self._output_transform(dict(state=np.asarray(inputs["state"]).copy(), actions=normalized[0].copy()))
        actions = np.asarray(outputs["actions"], dtype=np.float32)
        require(actions.shape == (HORIZON, PHYSICAL_DIM) and np.isfinite(actions).all(), "Invalid physical actions[50,8]")
        # No quaternion repair, gripper clamp, EMA, queue fusion, IK, or robot calls.
        outputs["actions"] = actions
        outputs["policy_timing"] = dict(infer_ms=infer_ms)
        return outputs, normalized[0], used_noise

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        return self.predict(obs, noise=noise)[0]


def fixture_helpers():
    spec = importlib.util.spec_from_file_location("base40k_trt_fixtures", Path(__file__).with_name("fixtures.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def offline_predictions(policy: TensorRTPolicy, records, output: Path, *, noise_override=None) -> dict:
    helpers = fixture_helpers()
    output = Path(output)
    require(output.suffix == ".npz", "Offline predictions must use a .npz archive")
    require(not output.exists() and not output.with_suffix(".json").exists(),
            "Refusing to replace an existing prediction archive or report")
    actions, normalized, ids, noises, timings, splits = [], [], [], [], [], []
    for entry, sample in records:
        require(entry["id"] not in ids, "Duplicate offline fixture identifier")
        prediction, internal, noise = policy.predict(helpers.observation_from_fixture(sample),
                                                     noise=sample["noise"] if noise_override is None else noise_override)
        noise_hash = array_sha256(noise)
        if noise_override is None and "noise_sha256" in entry:
            require(noise_hash == entry["noise_sha256"], "Offline fixture noise hash differs")
        actions.append(prediction["actions"]); normalized.append(internal)
        ids.append(entry["id"]); noises.append(noise_hash); splits.append(entry.get("split", "single"))
        timings.append(prediction["policy_timing"]["infer_ms"])
    require(len(actions) > 0, "No offline fixture records")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, actions=np.stack(actions), normalized_actions=np.stack(normalized),
                            fixture_ids=np.asarray(ids), noise_sha256=np.asarray(noises), splits=np.asarray(splits),
                            timings_ms=np.asarray(timings))
    temporary.replace(output)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), backend="tensorrt_fp8",
                  samples=len(actions), prediction_archive=str(output),
                  output_shape=list(np.stack(actions).shape), model_load="assets_only_no_model_weights",
                  action_space="absolute_cartesian_pose", action_horizon=HORIZON,
                  model_assets=policy.metadata, fixed_fixture_noise=noise_override is None,
                  archive_sha256=sha256(output), robot_connections=0, camera_connections=0,
                  note="Offline backend predictions; no insertion-success or physical-accuracy acceptance claimed.")
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Directory containing base40k assets/; weights not read")
    parser.add_argument("--tokenizer", type=Path,
                        default=Path.home() / ".cache/openpi/big_vision/paligemma_tokenizer.model")
    parser.add_argument("--engine-sha256")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fixture", type=Path, help="One lossless fixture NPZ; defaults to its fixed noise")
    modes.add_argument("--fixtures", type=Path, help="Checksummed fixture directory containing manifest.json")
    modes.add_argument("--port", type=int, help="Explicitly opt into a WebSocket server, e.g. 8014")
    parser.add_argument("--split", choices=("evaluation", "calibration", "all"), default="evaluation")
    parser.add_argument("--noise", type=Path, help="Optional fixed noise .npy, float[50,32]; rounded to engine FP16")
    parser.add_argument("--output", type=Path, help="Required for offline mode; prediction .npz")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    if args.port is None and args.output is None:
        parser.error("--output is required for offline mode")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if args.output is not None and args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.output is not None and (args.output.exists() or args.output.with_suffix(".json").exists()):
        parser.error("--output archive/report already exists; choose a new path")
    metadata, stats_path = load_assets(args.checkpoint)
    inputs, outputs = canonical_transforms(stats_path, args.tokenizer)
    fixed_noise = None if args.noise is None else validated_noise(np.load(args.noise, allow_pickle=False))
    runner = TensorRTRunner(args.engine, device=args.device, expected_sha256=args.engine_sha256)
    policy = TensorRTPolicy(runner, inputs, outputs, metadata, seed=args.seed, fixed_noise=fixed_noise)
    if args.port is not None:
        from openpi.serving.websocket_policy_server import WebsocketPolicyServer
        WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()
        return
    helpers = fixture_helpers()
    if args.fixture is not None:
        records = [(dict(id=args.fixture.stem, split="single"), helpers.load_fixture(args.fixture))]
    else:
        splits = ("calibration", "evaluation") if args.split == "all" else (args.split,)
        records = (record for split in splits for record in helpers.iter_fixtures(args.fixtures, split=split))
    report = offline_predictions(policy, records, args.output, noise_override=fixed_noise)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
