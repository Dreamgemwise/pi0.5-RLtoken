"""Pure contracts for the nominal-flange model; no robot or GPU dependencies."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from cartesian_orientation import QUATERNION_NORM_EPS, normalize_quaternions

NOMINAL_URDF_SHA256 = "6a6078119481b0403b631587b010cd055a7819a95abdd12426d696073d312673"
SUPPORTED_CARTESIAN_HORIZONS = (15, 50)


def validate_cartesian_metadata(metadata: dict) -> tuple[int, float]:
    expected = {
        "action_space": "absolute_cartesian_pose", "pose_kind": "nominal_model_base_to_flange_fk",
        "base_frame": "fr3_link0", "target_frame": "fr3_link8", "position_units": "m",
        "orientation": "quaternion_xyzw", "observation_state": "joint_position_plus_gripper",
        "dataset_observation_column": "observation.joint_state",
        "action_dim": 8, "rtc_enabled": False, "gripper_convention": "closed_fraction",
    }
    for key, value in expected.items():
        actual = metadata.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Cartesian policy metadata mismatch {key}: {actual!r}, expected {value!r}")
    horizon = metadata.get("action_horizon")
    if type(horizon) is not int or horizon not in SUPPORTED_CARTESIAN_HORIZONS:
        raise ValueError(f"Cartesian policy metadata mismatch action_horizon: {horizon!r}, expected 15 or 50")
    for key, expected_value in [("policy_dt",1/15), ("action_dt",1/15),
                                ("joint7_input_offset_rad",np.pi/4), ("joint7_output_offset_rad",0.)]:
        value = metadata.get(key)
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not np.isclose(value,expected_value,atol=1e-7,rtol=0):
            raise ValueError(f"Cartesian policy metadata mismatch {key}")
    return horizon, 1/15


def load_cartesian_contract(dataset: Path, urdf: Path | None = None) -> dict:
    dataset = Path(dataset).expanduser().resolve(strict=True)
    report = json.loads((dataset / "conversion_report.json").read_text())
    for key, value in {"action_space":"absolute_cartesian_pose", "base_frame":"fr3_link0",
                       "target_frame":"fr3_link8", "position_units":"m",
                       "original_joint_state_column":"observation.joint_state"}.items():
        if report.get(key) != value:
            raise ValueError(f"Cartesian dataset conversion mismatch {key}")
    if report.get("model_sha256") != NOMINAL_URDF_SHA256 or report.get("tool_transform_applied") is not False:
        raise ValueError("Expected the exact training nominal flange URDF without a tool transform")
    low, high = (np.asarray(report[k],dtype=float) for k in ["xyz_min_m","xyz_max_m"])
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite([low,high]).all() or np.any(high<=low):
        raise ValueError("Invalid training nominal-flange workspace envelope")
    if urdf is None:
        urdf = (dataset / report["model_snapshot"]).resolve(strict=True)
        if not urdf.is_relative_to(dataset):
            raise ValueError("Training URDF snapshot escapes dataset")
    else:
        urdf = Path(urdf).expanduser().resolve(strict=True)
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != NOMINAL_URDF_SHA256:
        raise ValueError("Nominal Cartesian training URDF checksum mismatch")
    return {"dataset":str(dataset), "urdf":str(urdf), "urdf_sha256":NOMINAL_URDF_SHA256,
            "xyz_min_m":low, "xyz_max_m":high, "workspace_margin_m":.05}


def normalize_cartesian_actions(actions, contract: dict, horizon: int = 50) -> tuple[np.ndarray, dict]:
    if type(horizon) is not int or horizon not in SUPPORTED_CARTESIAN_HORIZONS:
        raise ValueError("Cartesian action horizon must be 15 or 50")
    array = np.asarray(actions,dtype=np.float64)
    if array.shape != (horizon,8) or not np.isfinite(array).all():
        raise ValueError(f"Expected finite [{horizon},8] xyz/xyzw/gripper Cartesian targets")
    margin = float(contract.get("workspace_margin_m",.05))
    if not np.isfinite(margin) or not 0 <= margin <= .05:
        raise ValueError("Cartesian workspace margin must be in [0,0.05]m")
    low, high = np.asarray(contract["xyz_min_m"]), np.asarray(contract["xyz_max_m"])
    if np.any(array[:,:3] < low-margin) or np.any(array[:,:3] > high+margin):
        raise ValueError("Cartesian target exceeds training nominal-flange workspace plus margin")
    quaternions, norms = normalize_quaternions(array[:,3:7])
    result = array.copy()
    result[:,3:7] = quaternions
    flips = 0
    for index in range(1,horizon):
        if np.dot(result[index-1,3:7],result[index,3:7]) < 0:
            result[index,3:7] *= -1
            flips += 1
    result[:,7] = np.clip(result[:,7],0.,1.)
    return result.astype(np.float32), {"raw_quaternion_norm_min":float(norms.min()),
        "raw_quaternion_norm_max":float(norms.max()), "quaternion_norm_epsilon":QUATERNION_NORM_EPS,
        "raw_quaternion_norm_range_gate":False, "quaternion_sign_flips":flips,
        "gripper_values_clipped":int(np.count_nonzero(result[:,7] != array[:,7]))}


@dataclass
class CartesianActionChunk:
    """Absolute nominal-flange poses sent directly to the Cartesian server.

    Row i is the target at capture_ts + (i+1)*policy_dt. No application-side
    IK or joint target is present. A stop message contains the last valid pose
    payload for protocol validation, but the server must ignore its targets
    and brake its current reference instead.
    """

    actions: np.ndarray
    capture_ts: float
    policy_dt: float
    action_id: int
    stop_requested: bool = False
    action_space: str = "absolute_cartesian_pose"

    @property
    def trajectory_start_ts(self) -> float:
        return self.capture_ts

    def to_msg(self) -> dict:
        actions = np.asarray(self.actions,dtype=np.float32)
        if (actions.ndim != 2 or actions.shape[1] != 8
                or actions.shape[0] not in SUPPORTED_CARTESIAN_HORIZONS or not np.isfinite(actions).all()):
            raise ValueError("Cartesian wire payload requires finite [15,8] or [50,8] pose/gripper targets")
        if self.action_space != "absolute_cartesian_pose":
            raise ValueError("Cartesian wire action space must be absolute_cartesian_pose")
        if not np.isfinite(self.capture_ts) or self.capture_ts <= 0:
            raise ValueError("Cartesian capture timestamp must be finite and positive")
        if not np.isclose(self.policy_dt,1/15,rtol=0,atol=1e-8):
            raise ValueError("Cartesian wire clock must match 15Hz training")
        if isinstance(self.action_id,bool) or not isinstance(self.action_id,int) or not 0 < self.action_id < 2**64:
            raise ValueError("Cartesian action id must be a positive uint64 integer")
        if not np.allclose(np.linalg.norm(actions[:,3:7],axis=1),1.,rtol=0,atol=1e-5):
            raise ValueError("Cartesian wire quaternions must be unit xyzw")
        if np.any(actions[:,7]<0) or np.any(actions[:,7]>1):
            raise ValueError("Cartesian wire gripper must be a closed fraction in [0,1]")
        return {
            "actions":actions.tobytes(), "actions_shape":list(actions.shape),
            "capture_ts":float(self.capture_ts),"trajectory_start_ts":float(self.capture_ts),
            "policy_dt":float(self.policy_dt),"action_id":self.action_id,
            "action_space":self.action_space,"pose_kind":"nominal_model_base_to_flange_fk",
            "base_frame":"fr3_link0","target_frame":"fr3_link8",
            "position_units":"m","orientation":"quaternion_xyzw",
            "stop_requested":bool(self.stop_requested),
        }
