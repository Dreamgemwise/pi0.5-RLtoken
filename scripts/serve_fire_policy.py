"""Serve DROID-initialized FIRe arm/gripper actions with correct batch semantics.

This endpoint serves the frozen VLA after supervised fine-tuning. It is not the
force-residual controller. No cameras, robot state or robot action connection
are opened here. Batch requests are evaluated sequentially, not GPU-vectorized.
"""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import hashlib
import json
import logging
import math
from pathlib import Path
import time

import numpy as np

from openpi.policies.fire_batch_policy import FIRE_ACTION_CONTRACT
from openpi.policies.fire_batch_policy import FireBatchPolicy

CONFIG_NAME = "pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k"
ASSET_ID = "fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _equal(saved, expected) -> bool:
    if isinstance(expected, float):
        return type(saved) in (int, float) and math.isclose(saved, expected, rel_tol=0, abs_tol=1e-8)
    return type(saved) is type(expected) and saved == expected


def validate_checkpoint(checkpoint: Path, cfg, *, repo: Path = REPO_ROOT) -> dict:
    """Validate the committed coordinate/training contract before model loading."""
    checkpoint = checkpoint.resolve(strict=True)
    commit = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    if not commit.get("commit_timestamp_nsecs"):
        raise ValueError("FIRe checkpoint is not committed")
    for relative in ("params/manifest.ocdbt", "params/_METADATA"):
        path = checkpoint / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete FIRe parameter file: {relative}")
    expected = cfg.policy_metadata
    for key, value in FIRE_ACTION_CONTRACT.items():
        if key not in expected or not _equal(expected[key], value):
            raise ValueError(f"Configured policy is not the FIRe arm/gripper/padding contract: {key}")
    if expected.get("initialization_model") != "pi05_droid" or expected.get("rtc_enabled") is not False:
        raise ValueError("FIRe serving requires its DROID-initialized ordinary sampler")
    if cfg.model.action_horizon != 15 or cfg.model.action_dim != 32 or expected.get("action_horizon") != 15:
        raise ValueError("FIRe DROID serving requires H15, internal dimension32 and eight wire channels")
    actual = json.loads((checkpoint / "assets/conversion_policy_metadata.json").read_text())
    for key, value in expected.items():
        if key not in actual or not _equal(actual[key], value):
            raise ValueError(f"FIRe checkpoint metadata mismatch: {key}")
    if cfg.data.assets.asset_id != ASSET_ID or cfg.data.repo_id != ASSET_ID:
        raise ValueError("Wrong FIRe dataset/normalization asset")
    configured_assets = Path(cfg.data.assets.assets_dir)
    if not configured_assets.is_absolute():
        configured_assets = repo / configured_assets
    configured_assets /= ASSET_ID
    configured_norm = configured_assets / "norm_stats.json"
    saved_norm = checkpoint / "assets" / ASSET_ID / "norm_stats.json"
    configured = json.loads(configured_norm.read_text())["norm_stats"]
    saved = json.loads(saved_norm.read_text())["norm_stats"]
    if set(configured) != {"state", "actions"} or set(saved) != set(configured):
        raise ValueError("FIRe normalization needs separate state/actions entries")
    for name, dimension in (("state", 9), ("actions", 7)):
        for field in ("mean", "std", "q01", "q99"):
            a, b = np.asarray(configured[name][field]), np.asarray(saved[name][field])
            if a.shape != (dimension,) or b.shape != (dimension,) or not np.isfinite(a).all():
                raise ValueError(f"Invalid FIRe normalization dimension/value: {name}.{field}")
            if not np.array_equal(a, b):
                raise ValueError(f"Saved FIRe normalization differs: {name}.{field}")
    provenance = json.loads((configured_assets / "norm_stats_provenance.json").read_text())
    norm_sha256 = _sha256(configured_norm)
    if provenance.get("norm_stats_sha256") != norm_sha256 or _sha256(saved_norm) != norm_sha256:
        raise ValueError("FIRe normalization SHA256 differs from its provenance")
    for key, value in {
        "action_dimensions": 7,
        "observation_dimensions": 9,
        "wire_action_dimensions": 8,
        "zero_padding_column": 7,
        "padding_dimensions_excluded_from_norm": True,
        "action_horizon": cfg.model.action_horizon,
        "native_translation_scale_m": 0.05,
        "action_sequence_key": "target.eef_pose",
        "input_quaternion": "wxyz",
        "gripper_sequence_key": "target.gripper_position",
        "action_sequence_keys": ["target.eef_pose", "target.gripper_position"],
        "gripper_action_trained": True,
    }.items():
        if key not in provenance or not _equal(provenance[key], value):
            raise ValueError(f"Wrong FIRe normalization provenance: {key}")
    return {
        "checkpoint": str(checkpoint),
        "config": cfg.name,
        "checkpoint_committed": True,
        "all_checkpoint_metadata_match": True,
        "normalization_arrays_match": True,
        "normalization_sha256": norm_sha256,
        "policy_metadata": actual,
        "robot_connections": 0,
        "camera_connections": 0,
        "output_layout": "H15x8: native relative pose6, clipped gripper, exact zero",
        "gripper_output_rule": "clip(raw_prediction, 0, 1)",
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; use 0.0.0.0 for a remote simulator")
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--default-prompt", default=None)
    parser.add_argument("--diagnostic-log", default=None)
    parser.add_argument("--metadata-output", type=Path, default=None)
    parser.add_argument("--check-assets-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.host or not 1 <= args.port <= 65535:
        parser.error("Expected a nonempty host and port in [1,65535]")
    return args


def main(argv: list[str] | None = None) -> None:
    # Keep model/server imports after CLI parsing and outside pure preflight.
    args = parse_args(argv)
    from openpi.training import config  # noqa: PLC0415

    cfg = config.get_config(CONFIG_NAME)
    report = validate_checkpoint(args.checkpoint, cfg)
    metadata_output = args.metadata_output or (
        REPO_ROOT / "tmp/fire_serving" / f"{args.checkpoint.parent.name}_{args.checkpoint.name}_metadata.json"
    )
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    if args.check_assets_only:
        report.update(status="assets_verified", model_loaded=False)
        metadata_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    from openpi.policies import policy_config  # noqa: PLC0415
    from openpi.serving import websocket_policy_server  # noqa: PLC0415
    from openpi.serving.diagnostic_log import DiagnosticLog  # noqa: PLC0415

    started = time.monotonic()
    wrapped = FireBatchPolicy(
        policy_config.create_trained_policy(cfg, args.checkpoint, default_prompt=args.default_prompt)
    )
    report.update(
        status="ready_to_serve",
        model_loaded=True,
        model_loading_ms=(time.monotonic() - started) * 1000,
        server_metadata=wrapped.metadata,
        host=args.host,
        port=args.port,
        created_at_utc=datetime.now(UTC).isoformat(),
    )
    metadata_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    logging.warning("FIRe batch adapter evaluates environments sequentially; simulator batch latency scales with B.")
    diagnostics = DiagnosticLog(args.diagnostic_log) if args.diagnostic_log else None
    try:
        server = websocket_policy_server.WebsocketPolicyServer(
            policy=wrapped,
            host=args.host,
            port=args.port,
            metadata=wrapped.metadata,
            diagnostics=diagnostics,
        )
        server.serve_forever()
    finally:
        if diagnostics:
            diagnostics.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
