"""Descriptive fixed-input/fixed-noise errors for Cartesian quantization.

The metrics do not certify insertion success or set a physical acceptance gate.
Reference and candidate action arrays are unnormalized physical 50x8 targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _summary(values: np.ndarray) -> dict:
    values = np.asarray(values, np.float64)
    if values.size == 0:
        return {key: None for key in ("mean", "median", "p95", "maximum", "rms")}
    return dict(mean=float(values.mean()), median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(values.max()), rms=float(np.sqrt(np.mean(values * values))))


def compare_predictions(reference: np.ndarray, candidate: np.ndarray, *, gripper_threshold: float = .5,
                        quaternion_eps: float = 1e-8) -> dict:
    reference = np.asarray(reference, np.float64)
    candidate = np.asarray(candidate, np.float64)
    if reference.shape != candidate.shape or reference.ndim not in (2, 3) or reference.shape[-2:] != (50, 8):
        raise ValueError("Expected matching physical [50,8] or [N,50,8] Cartesian arrays")
    if reference.ndim == 2:
        reference, candidate = reference[None], candidate[None]
    if not np.isfinite(reference).all():
        raise ValueError("Reference predictions must be finite")
    if not 0 <= gripper_threshold <= 1 or not np.isfinite(gripper_threshold) or quaternion_eps <= 0:
        raise ValueError("Invalid gripper threshold or quaternion epsilon")
    valid_xyz = np.isfinite(candidate[..., :3]).all(axis=-1)
    delta_mm = (candidate[..., :3] - reference[..., :3])[valid_xyz] * 1000
    translation = _summary(np.linalg.norm(delta_mm, axis=-1))
    translation.update(units="mm", valid_rows=int(valid_xyz.sum()), invalid_rows=int((~valid_xyz).sum()),
                       component_rmse_mm=np.sqrt(np.mean(delta_mm * delta_mm, axis=0)).tolist() if len(delta_mm) else None,
                       component_mae_mm=np.mean(np.abs(delta_mm), axis=0).tolist() if len(delta_mm) else None)
    rq, cq = reference[..., 3:7], candidate[..., 3:7]
    rn, cn = np.linalg.norm(rq, axis=-1), np.linalg.norm(cq, axis=-1)
    rv = rn > quaternion_eps
    cv = np.isfinite(cq).all(axis=-1) & np.isfinite(cn) & (cn > quaternion_eps)
    valid_q = rv & cv
    dots = np.sum((rq[valid_q] / rn[valid_q, None]) * (cq[valid_q] / cn[valid_q, None]), axis=-1)
    # q and -q describe the same rotation; magnitudes do not define angle.
    angles = 2 * np.arccos(np.clip(np.abs(dots), 0, 1)) * 180 / np.pi
    rotation = _summary(angles)
    finite_cn = cn[np.isfinite(cn)]
    rotation.update(units="degrees", valid_rows=int(valid_q.sum()),
                    invalid_reference_quaternions=int((~rv).sum()), invalid_candidate_quaternions=int((~cv).sum()),
                    candidate_norm_min=float(finite_cn.min()) if len(finite_cn) else None,
                    candidate_norm_max=float(finite_cn.max()) if len(finite_cn) else None,
                    candidate_norm_max_abs_deviation=float(np.abs(finite_cn - 1).max()) if len(finite_cn) else None)
    valid_grip = np.isfinite(candidate[..., 7])
    rg, cg = reference[..., 7][valid_grip], candidate[..., 7][valid_grip]
    rg_clip, cg_clip = np.clip(rg, 0, 1), np.clip(cg, 0, 1)
    raw_error, clipped_error = np.abs(cg - rg), np.abs(cg_clip - rg_clip)
    flips = (rg_clip >= gripper_threshold) != (cg_clip >= gripper_threshold)
    gripper = dict(threshold=gripper_threshold, units="closed_fraction", valid_rows=int(valid_grip.sum()),
                   invalid_rows=int((~valid_grip).sum()), threshold_flip_count=int(flips.sum()),
                   threshold_flip_fraction=float(flips.mean()) if len(flips) else None,
                   raw_absolute_error=_summary(raw_error), clipped_absolute_error=_summary(clipped_error),
                   candidate_outside_closed_fraction_range=int(np.count_nonzero((cg < 0) | (cg > 1))))
    cosine_values = []
    for r, c in zip(reference, candidate, strict=True):
        if not np.isfinite(c).all():
            continue
        denominator = np.linalg.norm(r.ravel()) * np.linalg.norm(c.ravel())
        if denominator > 0:
            cosine_values.append(float(np.dot(r.ravel(), c.ravel()) / denominator))
    cosine_values = np.asarray(cosine_values)
    return dict(format="base40k_cartesian_prediction_errors_v1", sample_count=reference.shape[0],
                rows_per_sample=50, physical_action_dim=8, candidate_all_finite=bool(np.isfinite(candidate).all()),
                candidate_nonfinite_elements=int(np.count_nonzero(~np.isfinite(candidate))),
                translation_l2_mm=translation, rotation_geodesic_degrees=rotation, gripper=gripper,
                cosine_similarity=dict(valid_samples=len(cosine_values),
                                       mean=float(cosine_values.mean()) if len(cosine_values) else None,
                                       minimum=float(cosine_values.min()) if len(cosine_values) else None),
                quality_assessment="Descriptive same-observation/same-noise errors; no insertion-success or physical-tolerance gate implied.")


def compare_archives(reference_path: Path, candidate_path: Path, *, comparison_label: str, gripper_threshold: float = .5) -> dict:
    records = []
    for path in (reference_path, candidate_path):
        with np.load(path, allow_pickle=False) as value:
            required = {"actions", "fixture_ids", "noise_sha256"}
            if not required.issubset(value.files):
                raise ValueError("Prediction archives require actions, fixture_ids and noise_sha256")
            records.append({key: value[key] for key in required})
    reference, candidate = records
    ids = reference["fixture_ids"]
    if ids.ndim != 1 or len(set(ids.tolist())) != len(ids):
        raise ValueError("Prediction archive identifiers must be unique")
    if not np.array_equal(ids, candidate["fixture_ids"]):
        raise ValueError("Prediction fixtures/order differ; not a controlled comparison")
    if not np.array_equal(reference["noise_sha256"], candidate["noise_sha256"]):
        raise ValueError("Prediction noise hashes differ; not a controlled comparison")
    if reference["noise_sha256"].shape != ids.shape or any(len(str(x)) != 64 for x in reference["noise_sha256"]):
        raise ValueError("Prediction archives have incomplete noise hashes")
    if reference["actions"].shape != (len(ids), 50, 8):
        raise ValueError("Prediction sample count does not match identifiers")
    result = compare_predictions(reference["actions"], candidate["actions"], gripper_threshold=gripper_threshold)
    result.update(comparison_label=comparison_label, reference_archive=str(reference_path),
                  candidate_archive=str(candidate_path), fixture_ids=ids.tolist(),
                  same_fixture_ids_verified=True, same_noise_hashes_verified=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--comparison-label", required=True,
                        help="For example jax_to_dense_torch, torch_fp16_to_fp8, or jax_to_fp8")
    parser.add_argument("--gripper-threshold", type=float, default=.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_archives(args.reference, args.candidate, comparison_label=args.comparison_label,
                              gripper_threshold=args.gripper_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
