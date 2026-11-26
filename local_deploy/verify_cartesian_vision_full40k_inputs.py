"""CPU-only audit: full SigLIP/action expert and language LoRA, Cartesian 40k.

Only abstract model shapes and recorded files are inspected. No GPU weights,
robot connection, camera or policy socket is created.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from verify_cartesian_lora40k_inputs import audit_base_shapes, audit_dataset, component, require, sha256


CONFIG_NAME = "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"
DATASET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"


def audit_trainable_scope(flat: dict, trainable: dict) -> dict:
    """Reject a frozen image leaf, image adapters, or full language training."""
    require(set(trainable) <= set(flat), "Trainable tree contains unknown leaves")
    groups = defaultdict(lambda: dict(parameters=0, leaves=0, trainable_parameters=0, trainable_leaves=0))
    expected_trainable = {"vision_backbone", "language_lora", "action_expert", "action_projections"}
    for path, value in flat.items():
        group = component(path)
        require(group != "vision_lora", f"SigLIP must be full without image LoRA: {path}")
        require(group != "action_expert" or "lora" not in path, f"Action expert must be full without adapters: {path}")
        is_trainable = path in trainable
        require(is_trainable == (group in expected_trainable), f"Unexpected trainability: {path}, trainable={is_trainable}")
        count = math.prod(value.shape)
        summary = groups[group]
        summary["parameters"] += count
        summary["leaves"] += 1
        if is_trainable:
            summary["trainable_parameters"] += count
            summary["trainable_leaves"] += 1
    expected_groups = expected_trainable | {"language_backbone"}
    require(set(groups) == expected_groups, f"Missing parameter groups: {expected_groups - set(groups)}")
    return dict(total_parameters=sum(x["parameters"] for x in groups.values()),
                trainable_parameters=sum(x["trainable_parameters"] for x in groups.values()),
                parameter_leaves=len(flat), trainable_leaves=len(trainable),
                components=dict(sorted(groups.items())), exact_training_scope_verified=True,
                image_lora_leaves=0, siglip_fully_trainable=True)


def verify(repo: Path) -> dict:
    import flax.nnx as nnx
    import flax.traverse_util
    import jax

    from openpi.training import config

    cfg = config.get_config(CONFIG_NAME)
    require(cfg.num_train_steps == 40000, "Expected 40k optimizer updates")
    require((cfg.batch_size, cfg.gradient_accumulation_steps, cfg.fsdp_devices) == (8, 1, 1), "Expected batch8/accumulation1/one GPU")
    require(cfg.ema_decay is None and not cfg.resume and not cfg.overwrite, "Expected fresh experiment without EMA/resume/overwrite")
    require(cfg.model.pi05 and cfg.model.action_horizon == 50 and cfg.model.action_dim == 32, "Unexpected pi05 model shape")
    require(cfg.model.paligemma_variant == "gemma_2b_lora" and cfg.model.action_expert_variant == "gemma_300m", "Expected language LoRA and complete action expert")
    require(cfg.model.image_lora_rank == 0, "Full SigLIP experiment must not create image LoRA")
    require((cfg.lr_schedule.warmup_steps, cfg.lr_schedule.decay_steps) == (2000, 40000), "LR schedule must cover all40k updates")
    require(math.isclose(cfg.lr_schedule.peak_lr, 5e-5) and math.isclose(cfg.lr_schedule.decay_lr, 5e-6), "Unexpected learning rate endpoints")
    require(isinstance(cfg.data, config.LeRobotFR3CartesianDataConfig), "Expected Cartesian data transforms")
    require(cfg.data.repo_id == cfg.data.assets.asset_id == DATASET_ID, "Unexpected dataset or normalization asset")
    for key, expected in {
        "action_space": "absolute_cartesian_pose", "dataset_observation_column": "observation.joint_state",
        "base_frame": "fr3_link0", "target_frame": "fr3_link8", "orientation": "quaternion_xyzw",
        "initialization_model": "pi05_base", "rtc_enabled": False,
    }.items():
        require(cfg.policy_metadata.get(key) == expected, f"Unexpected policy metadata: {key}")
    shape = jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
    flat = flax.traverse_util.flatten_dict(shape.to_pure_dict(), sep="/")
    trainable = flax.traverse_util.flatten_dict(shape.filter(cfg.trainable_filter).to_pure_dict(), sep="/")
    scope = audit_trainable_scope(flat, trainable)
    require(scope["total_parameters"] == 3381303056 and scope["trainable_parameters"] == 872771344, "Unexpected complete model parameter counts")
    require(scope["parameter_leaves"] == 61 and scope["trainable_leaves"] == 52, "Unexpected complete model parameter leaves")
    expected_counts = {
        "vision_backbone": 414803696, "language_backbone": 2508531712,
        "language_lora": 27869184, "action_expert": 427932672, "action_projections": 2165792,
    }
    for group, count in expected_counts.items():
        require(scope["components"][group]["parameters"] == count, f"Unexpected parameter count: {group}")
    base = Path(cfg.weight_loader.params_path)
    if not base.is_absolute():
        base = repo / base
    require(base.resolve() == (repo / "models/pi05_base/params").resolve(), "Expected original official pi05 base, not a previous finetune")
    provenance = json.loads((base.parent / "base_provenance.json").read_text())
    require(provenance["model_id"] == "pi05_base" and provenance["all_objects_checksum_verified"], "Official base checksum provenance missing")
    metadata_path = base / "_METADATA"
    require(sha256(metadata_path) == provenance["params_metadata_sha256"], "Official base metadata checksum differs")
    base_report = audit_base_shapes(flat, json.loads(metadata_path.read_text()))
    require(base_report["base_parameter_leaves"] == 51 and base_report["newly_initialized_lora_leaves"] == 10, "Expected only language adapter additions to official base")
    return dict(status="passed", config=CONFIG_NAME, **scope, **base_report, **audit_dataset(cfg, repo),
                initializer=str(base), base_metadata_sha256=provenance["params_metadata_sha256"],
                model=dict(paligemma=cfg.model.paligemma_variant, action_expert=cfg.model.action_expert_variant,
                           image_lora_rank=cfg.model.image_lora_rank, action_horizon=cfg.model.action_horizon),
                num_train_steps=cfg.num_train_steps, batch_size=cfg.batch_size, accumulation=cfg.gradient_accumulation_steps,
                lr_schedule=dict(warmup_steps=cfg.lr_schedule.warmup_steps, peak_lr=cfg.lr_schedule.peak_lr,
                                 decay_steps=cfg.lr_schedule.decay_steps, decay_lr=cfg.lr_schedule.decay_lr),
                robot_connections=0, gpu_training_started=False, preflight_backend=jax.default_backend())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.repo_root.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.report)
    print(json.dumps({k: v for k, v in report.items() if k != "parquet_sha256"}, indent=2))


if __name__ == "__main__":
    main()
