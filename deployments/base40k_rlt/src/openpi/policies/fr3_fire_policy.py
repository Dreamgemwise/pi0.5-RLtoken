"""FR3 adaptation of FIRe's request-anchored relative-pose action contract.

All public pose arrays are ``[..., x, y, z, qw, qx, qy, qz]``. Positions
are metres; rotation offsets are extrinsic xyz Euler
angles (SciPy ``as_euler("xyz")``, equivalently ``Rz @ Ry @ Rx``), in radians.
They are neither rotation vectors nor differences between absolute Euler angles.

A whole action chunk shares the pose of its observation as its anchor. FIRe's
wire actions divide local translation by 0.05 m and leave relative Euler angles
unchanged. Its decoder is ``p = p_ref + 0.05 R_ref a_xyz`` and
``R = R_ref Rz(yaw) Ry(pitch) Rx(roll)``. Action rows must never be cumulatively applied.

The converted historical data describes a nominal flange, not measured TCP or
fingertip truth. Two finger coordinates may be derived from recorded width; no
force or missing third-camera measurement is fabricated by these transforms.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.spatial.transform import Rotation

from openpi import transforms
from openpi.models import model as _model

EEF_POSITION_SCALE_M = 0.05
EEF_POS_SCALE = EEF_POSITION_SCALE_M
POSE7_WXYZ_NAMES = ("x", "y", "z", "quat_w", "quat_x", "quat_y", "quat_z")
ACTION6_SI_NAMES = ("delta_x", "delta_y", "delta_z", "delta_roll", "delta_pitch", "delta_yaw")
ACTION_SI_NAMES = (*ACTION6_SI_NAMES, "gripper_closed_fraction")
PHYSICAL_ACTION_DIM = 7
WIRE_ACTION_DIM = 8
OBSERVATION_STATE_NAMES = (*POSE7_WXYZ_NAMES, "finger_left_derived", "finger_right_derived")
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _finite_array(value, last_dimension: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape[-1:] != (last_dimension,) or not np.isfinite(array).all():
        raise ValueError(f"Expected finite {name} with last dimension {last_dimension}")
    return array


def _position_scale(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("position_scale_m must be finite and positive")
    return float(value)


def pose7_wxyz_to_matrix(pose7_wxyz: np.ndarray) -> np.ndarray:
    """Convert xyz + scalar-first quaternion to homogeneous transforms.

    Quaternions are normalized without changing the input. A zero quaternion is
    rejected rather than silently replaced by an identity rotation.
    """
    pose = _finite_array(pose7_wxyz, 7, "pose xyz/quaternion-wxyz")
    norms = np.linalg.norm(pose[..., 3:7], axis=-1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Pose quaternion has zero length")
    quaternion = pose[..., 3:7] / norms
    quaternion_xyzw = quaternion[..., [1, 2, 3, 0]]
    rotation = Rotation.from_quat(quaternion_xyzw.reshape(-1, 4)).as_matrix()
    matrix = np.broadcast_to(np.eye(4), (*pose.shape[:-1], 4, 4)).copy()
    matrix[..., :3, :3] = rotation.reshape(*pose.shape[:-1], 3, 3)
    matrix[..., :3, 3] = pose[..., :3]
    return matrix


def matrix_to_pose7_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Convert a proper homogeneous transform to xyz/quaternion-wxyz."""
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape[-2:] != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Expected finite homogeneous transforms ending in 4x4")
    if not np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError("Invalid homogeneous transform last row")
    rotation = value[..., :3, :3]
    if not np.allclose(np.swapaxes(rotation, -1, -2) @ rotation, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError("Transform rotation is not orthogonal")
    if not np.allclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0):
        raise ValueError("Transform rotation must have determinant +1")
    xyzw = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat()
    wxyz = xyzw[:, [3, 0, 1, 2]].reshape(*value.shape[:-2], 4)
    # A canonical quaternion sign is useful for serialized state observations;
    # orientation equivalence, not component equality, defines round trips.
    wxyz = np.where(wxyz[..., :1] < 0, -wxyz, wxyz)
    return np.concatenate([value[..., :3, 3], wxyz], axis=-1)


def relative_pose_si(anchor_pose7_wxyz: np.ndarray, target_pose7_wxyz: np.ndarray) -> np.ndarray:
    """Return local translation in metres and relative xyz Euler in radians.

    Leading dimensions follow NumPy broadcasting. In particular an anchor of
    shape (7,) and any horizon of shape (H,7) produce (H,6) offsets sharing that
    single anchor. For batched horizons use anchors shaped (B,1,7).
    """
    anchor = pose7_wxyz_to_matrix(anchor_pose7_wxyz)
    target = pose7_wxyz_to_matrix(target_pose7_wxyz)
    inverse_rotation = np.swapaxes(anchor[..., :3, :3], -1, -2)
    delta_position = np.einsum("...ij,...j->...i", inverse_rotation, target[..., :3, 3] - anchor[..., :3, 3])
    delta_rotation = inverse_rotation @ target[..., :3, :3]
    angles = Rotation.from_matrix(delta_rotation.reshape(-1, 3, 3)).as_euler("xyz")
    angles = angles.reshape(*delta_rotation.shape[:-2], 3)
    return np.concatenate([delta_position, angles], axis=-1)


def compose_relative_pose_si(anchor_pose7_wxyz: np.ndarray, action_si: np.ndarray) -> np.ndarray:
    """Decode each SI action against the same anchor; do not integrate rows."""
    anchor = pose7_wxyz_to_matrix(anchor_pose7_wxyz)
    action = _finite_array(action_si, 6, "relative xyz/Euler action")
    local_rotation = Rotation.from_euler("xyz", action[..., 3:6].reshape(-1, 3)).as_matrix()
    local_rotation = local_rotation.reshape(*action.shape[:-1], 3, 3)
    target_rotation = anchor[..., :3, :3] @ local_rotation
    target_position = anchor[..., :3, 3] + np.einsum("...ij,...j->...i", anchor[..., :3, :3], action[..., :3])
    target = np.broadcast_to(np.eye(4), (*target_position.shape[:-1], 4, 4)).copy()
    target[..., :3, :3] = target_rotation
    target[..., :3, 3] = target_position
    return matrix_to_pose7_wxyz(target)


def si_to_native_actions(action_si: np.ndarray, position_scale_m: float = EEF_POSITION_SCALE_M) -> np.ndarray:
    """Convert [metres, radians] to FIRe's [.05-m units, radians]."""
    action = _finite_array(action_si, 6, "SI relative action").copy()
    action[..., :3] /= _position_scale(position_scale_m)
    return action


def native_to_si_actions(action_native: np.ndarray, position_scale_m: float = EEF_POSITION_SCALE_M) -> np.ndarray:
    """Convert FIRe's [.05-m units, radians] to [metres, radians]."""
    action = _finite_array(action_native, 6, "native FIRe relative action").copy()
    action[..., :3] *= _position_scale(position_scale_m)
    return action


def observation_state_from_pose(
    pose7_wxyz: np.ndarray,
    gripper_closed_fraction: np.ndarray,
    max_width_m: float = 0.08,
) -> np.ndarray:
    """Derive symmetric finger positions; these are not measured finger qpos.

    Historical closed fraction g is interpreted using width=max_width*(1-g).
    Both derived finger values equal half of that opening, in metres. Callers
    must preserve this derivation in dataset provenance, not call it measured.
    """
    pose = matrix_to_pose7_wxyz(pose7_wxyz_to_matrix(pose7_wxyz))
    grip = np.asarray(gripper_closed_fraction, dtype=np.float64)
    if not np.isfinite(grip).all() or np.any((grip < 0) | (grip > 1)):
        raise ValueError("gripper_closed_fraction must be finite and in [0,1]")
    if not math.isfinite(max_width_m) or max_width_m <= 0:
        raise ValueError("max_width_m must be finite and positive")
    if grip.shape == (*pose.shape[:-1], 1):
        grip = grip[..., 0]
    grip = np.broadcast_to(grip, pose.shape[:-1])
    finger = (max_width_m * (1.0 - grip) / 2)[..., None]
    return np.concatenate([pose, finger, finger], axis=-1)


def _state9(value) -> np.ndarray:
    state = _finite_array(value, 9, "xyz/quaternion-wxyz/two-finger observation")
    if state.shape != (9,):
        raise ValueError("FR3 FIRe transforms accept one observation at a time, with state shape (9,)")
    if np.linalg.norm(state[3:7]) < 1e-12:
        raise ValueError("Observation quaternion has zero length")
    if np.any(state[7:9] < 0):
        raise ValueError("Finger positions must be nonnegative opening coordinates")
    state = state.copy()
    state[:7] = matrix_to_pose7_wxyz(pose7_wxyz_to_matrix(state[:7]))
    return state.astype(np.float32)


def _image(value) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError("Expected one HWC or CHW RGB image")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError("Expected a nonempty RGB image")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or np.any((image < 0) | (image > 1)):
            raise ValueError("Floating image values must be finite and in [0,1]")
        image = (255 * image).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError("RGB images must use uint8 or floating values in [0,1]")
    return image


def _first_present(data: dict, names: tuple[str, ...], *, required: bool = True):
    for name in names:
        if name in data:
            return data[name]
    if required:
        raise KeyError(f"Missing image field; expected one of {names}")
    return None


@dataclasses.dataclass(frozen=True)
class FR3FIReRepack(transforms.DataTransformFn):
    """Build native six-DoF plus gripper chunks from one observation anchor.

    The dataset's eight-channel ``action`` audit record contains SI arm deltas,
    next gripper position and zero padding. It is intentionally not read:
    LeRobot must request both ``target.eef_pose`` and
    ``target.gripper_position`` as future sequences. Arm targets share this
    observation's pose anchor; the gripper remains an absolute closed fraction.
    """

    position_scale_m: float = EEF_POSITION_SCALE_M

    def __call__(self, data: dict) -> dict:
        state = _state9(data["observation.state"])
        targets = _finite_array(data["target.eef_pose"], 7, "future absolute pose targets")
        if targets.ndim != 2 or not len(targets):
            raise ValueError("Expected a nonempty Hx7 future absolute pose chunk")
        gripper = _finite_array(data["target.gripper_position"], 1, "future gripper target")
        if gripper.shape != (len(targets), 1) or np.any((gripper < 0) | (gripper > 1)):
            raise ValueError("Expected Hx1 future gripper closed fraction in [0,1]")
        arm_actions = si_to_native_actions(relative_pose_si(state[:7], targets), self.position_scale_m)
        actions = np.concatenate([arm_actions, gripper], axis=-1)
        result = {
            "observation/state": state,
            "observation/images/left_view": data["observation.images.exterior_image_1_left"],
            "observation/wrist_view": data["observation.images.wrist_image_left"],
            "actions": actions.astype(np.float32),
        }
        right = _first_present(data, ("observation.images.right_view", "observation/images/right_view"), required=False)
        if right is not None:
            result["observation/images/right_view"] = right
        mask_keys = ("target.eef_pose_is_pad", "target.gripper_position_is_pad")
        if any(key in data for key in mask_keys):
            if not all(key in data for key in mask_keys):
                raise ValueError("Both future pose and gripper padding masks must be provided together")
            pose_mask, grip_mask = [np.asarray(data[key], dtype=np.bool_) for key in mask_keys]
            if pose_mask.shape != (len(targets),) or grip_mask.shape != pose_mask.shape:
                raise ValueError("Future pose/gripper padding masks must have shape (H,)")
            if not np.array_equal(pose_mask, grip_mask):
                raise ValueError("Future pose and gripper padding masks must agree")
            result["action_is_pad"] = pose_mask.copy()
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class FR3FIReInputs(transforms.DataTransformFn):
    """Map unbatched FIRe wire observations to OpenPI's image/state inputs.

    Historical training has two cameras. A third right-view image, if supplied,
    can be mapped for a future dataset/server adapter; it was not observed in
    the current two-camera dataset. Batched simulator requests must be split by
    their server adapter before applying these ordinary OpenPI transforms.
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        if self.model_type not in (_model.ModelType.PI0, _model.ModelType.PI05):
            raise ValueError(f"Unsupported model type: {self.model_type}")
        # Also accept a raw dataset sample for standalone audit tools.
        if "observation.state" in data and "target.eef_pose" in data:
            data = FR3FIReRepack()(data)
        state = _state9(data.get("observation/state", data.get("observation.state")))
        base = _image(
            _first_present(
                data,
                (
                    "observation/images/left_view",
                    "observation/exterior_image_1_left",
                    "observation.images.exterior_image_1_left",
                ),
            )
        )
        wrist = _image(
            _first_present(
                data,
                (
                    "observation/wrist_view",
                    "observation/wrist_image_left",
                    "observation.images.wrist_image_left",
                ),
            )
        )
        right = _first_present(data, ("observation/images/right_view", "observation.images.right_view"), required=False)
        result = {
            "state": state,
            "image": dict(
                zip(IMAGE_KEYS, (base, wrist, np.zeros_like(base) if right is None else _image(right)), strict=True)
            ),
            "image_mask": dict(zip(IMAGE_KEYS, (np.True_, np.True_, np.bool_(right is not None)), strict=True)),
        }
        if "actions" in data:
            actions = _finite_array(data["actions"], PHYSICAL_ACTION_DIM, "native FIRe arm/gripper actions")
            if actions.ndim != 2:
                raise ValueError("Expected Hx7 native FIRe arm/gripper actions")
            result["actions"] = actions.astype(np.float32)
        for key in ("action_loss_mask", "action_is_pad", "actions_is_pad"):
            if key in data:
                result[key] = np.asarray(data[key]).copy()
        if "prompt" in data:
            prompt = data["prompt"]
            result["prompt"] = prompt.decode("utf-8") if isinstance(prompt, bytes) else prompt
        return result


@dataclasses.dataclass(frozen=True)
class FR3FIReOutputs(transforms.DataTransformFn):
    """Return six native arm channels, clipped gripper and exact zero padding.

    Raw model gripper predictions can exceed the training range. Clip only the
    physical closed-fraction channel to [0,1]; arm offsets retain their native
    FIRe units, and the untrained eighth wire channel is always regenerated.
    """

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.ndim < 2 or actions.shape[-1] < PHYSICAL_ACTION_DIM or not np.isfinite(actions[..., :7]).all():
            raise ValueError("Expected finite action chunks with at least seven model channels")
        physical = actions[..., :PHYSICAL_ACTION_DIM].copy()
        physical[..., 6] = np.clip(physical[..., 6], 0.0, 1.0)
        return {"actions": np.concatenate([physical, np.zeros_like(physical[..., :1])], axis=-1)}
