"""Separate FR3 joint-state and Cartesian-state absolute flange-pose policies."""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies import droid_policy

JOINT7_INPUT_OFFSET_RAD = np.float32(np.pi / 4.0)
POSE_NAMES = ("x", "y", "z", "quat_x", "quat_y", "quat_z", "quat_w", "gripper_position")


def model_joint_state(raw_joint_state: np.ndarray) -> np.ndarray:
    """The observation is joint angles, not the Cartesian dataset state column."""
    state = np.asarray(raw_joint_state, dtype=np.float32)
    if state.shape[-1:] != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected finite raw seven-joint angles plus gripper closed fraction")
    result = state.copy()
    result[..., 6] -= JOINT7_INPUT_OFFSET_RAD
    return result


@dataclasses.dataclass(frozen=True)
class FR3CartesianRepack(transforms.DataTransformFn):
    """Retain measured joint observations while supervising Cartesian targets.

    observation.state in this exported dataset contains a Cartesian pose. It
    must never be sent through the ordinary FR3 joint-state repack by accident.
    """

    def __call__(self, data: dict) -> dict:
        state = model_joint_state(data["observation.joint_state"])
        actions = np.asarray(data["action"], dtype=np.float32)
        if actions.shape[-1:] != (8,) or not np.isfinite(actions).all():
            raise ValueError("Expected finite Cartesian xyz/quaternion-xyzw/gripper actions")
        result = {
            "observation/exterior_image_1_left": data["observation.images.exterior_image_1_left"],
            "observation/wrist_image_left": data["observation.images.wrist_image_left"],
            "observation/joint_position": state[..., :7],
            "observation/gripper_position": state[..., 7:8],
            "actions": actions,
        }
        if "action_is_pad" in data:
            result["action_is_pad"] = np.asarray(data["action_is_pad"], dtype=np.bool_)
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


def model_cartesian_pose_state(raw_pose_state: np.ndarray) -> np.ndarray:
    """Validate xyz, quaternion xyzw, and closed-fraction gripper without offsets."""
    state = np.asarray(raw_pose_state, dtype=np.float32)
    if state.shape[-1:] != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected finite Cartesian xyz/quaternion-xyzw/gripper state with 8 dimensions")
    if not np.allclose(np.linalg.norm(state[..., 3:7], axis=-1), 1.0, atol=1e-3, rtol=0):
        raise ValueError("Cartesian state must contain unit quaternion xyzw")
    if np.any((state[..., 7] < 0) | (state[..., 7] > 1)):
        raise ValueError("Cartesian state gripper must be a closed fraction in [0, 1]")
    return state.copy()


@dataclasses.dataclass(frozen=True)
class FR3CartesianPoseStateRepack(transforms.DataTransformFn):
    """Use the exported Cartesian observation column for a separate pose-state run.

    Retained observation.joint_state is deliberately unused. In particular,
    quaternion w at index 6 must never receive the joint-seven angle offset.
    """

    def __call__(self, data: dict) -> dict:
        state = model_cartesian_pose_state(data["observation.state"])
        actions = np.asarray(data["action"], dtype=np.float32)
        if actions.shape[-1:] != (8,) or not np.isfinite(actions).all():
            raise ValueError("Expected finite Cartesian xyz/quaternion-xyzw/gripper actions")
        result = {
            "observation/exterior_image_1_left": data["observation.images.exterior_image_1_left"],
            "observation/wrist_image_left": data["observation.images.wrist_image_left"],
            "observation/cartesian_pose": state[..., :7],
            "observation/gripper_position": state[..., 7:8],
            "actions": actions,
        }
        if "action_is_pad" in data:
            result["action_is_pad"] = np.asarray(data["action_is_pad"], dtype=np.bool_)
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class FR3CartesianPoseStateInputs(transforms.DataTransformFn):
    """Assemble eight pose-state channels and the existing two-camera layout.

    The public pose key makes the observation contract explicit. DroidInputs
    only concatenates its first seven channels with the gripper; its temporary
    joint_position key here does not change the Cartesian values or units.
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        pose = np.asarray(data["observation/cartesian_pose"], dtype=np.float32)
        if pose.shape != (7,):
            raise ValueError("Expected Cartesian xyz/quaternion-xyzw pose with shape (7,)")
        gripper = np.asarray(data["observation/gripper_position"], dtype=np.float32)
        if gripper.ndim == 0:
            gripper = gripper[np.newaxis]
        if gripper.shape != (1,):
            raise ValueError("Expected Cartesian gripper closed fraction with shape (1,)")
        state = model_cartesian_pose_state(np.concatenate([pose, gripper]))
        return droid_policy.DroidInputs(model_type=self.model_type)(
            {
                **data,
                "observation/joint_position": state[:7],
                "observation/gripper_position": state[7:8],
            }
        )
