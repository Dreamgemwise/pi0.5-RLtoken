"""Nominal FR3 flange FK and local IK for the Cartesian policy adapter.

This uses exactly the URDF convention used to export training labels. It does
not use the model-side joint-seven offset, a TCP, a robot connection, or ROS.
The resulting joint targets still require the downstream continuous OTG.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


JOINT_NAMES = tuple(f"fr3_joint{i}" for i in range(1, 8))
SOFT_LOW = np.array([-2.85, -1.76, -2.85, -3.04, -2.85, .40, -2.85])
SOFT_HIGH = np.array([2.85, 1.76, 2.85, -.15, 2.85, 3.65, 2.85])


class CartesianIKError(ValueError):
    """A complete Cartesian proposal must be rejected rather than clipped."""


def _vector(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise CartesianIKError(f"Expected finite {name} with shape {shape}, got {result.shape}")
    return result


class NominalFr3Kinematics:
    def __init__(
        self, urdf: str | Path, expected_sha256: str | None = None, *,
        position_tolerance_m: float = 1e-5,
        orientation_tolerance_rad: float = 1e-4,
        max_joint_jump_rad: float = .15,
        max_iterations: int = 80,
    ) -> None:
        self.urdf_path = Path(urdf).resolve(strict=True)
        self.urdf_sha256 = hashlib.sha256(self.urdf_path.read_bytes()).hexdigest()
        if expected_sha256 is not None and self.urdf_sha256 != expected_sha256:
            raise CartesianIKError("Nominal FK URDF checksum differs from the training-label model")
        for value, name in [(position_tolerance_m, "position tolerance"),
                            (orientation_tolerance_rad, "orientation tolerance"),
                            (max_joint_jump_rad, "joint jump")]:
            if not np.isfinite(value) or value <= 0:
                raise CartesianIKError(f"Expected positive finite {name}")
        if not isinstance(max_iterations, int) or max_iterations < 1:
            raise CartesianIKError("max_iterations must be a positive integer")
        self.position_tolerance_m = float(position_tolerance_m)
        self.orientation_tolerance_rad = float(orientation_tolerance_rad)
        self.max_joint_jump_rad = float(max_joint_jump_rad)
        self.max_iterations = max_iterations
        self.lower = SOFT_LOW.copy()
        self.upper = SOFT_HIGH.copy()
        root = ET.parse(self.urdf_path).getroot()
        by_child = {}
        for joint in root.findall("joint"):
            child = joint.find("child").attrib["link"]
            if child in by_child:
                raise CartesianIKError("URDF has duplicate child joints")
            by_child[child] = joint
        chain, child, visited = [], "fr3_link8", set()
        while child != "fr3_link0":
            if child in visited or child not in by_child:
                raise CartesianIKError("No acyclic fr3_link0-to-fr3_link8 chain in nominal URDF")
            visited.add(child)
            joint = by_child[child]
            chain.append(joint)
            child = joint.find("parent").attrib["link"]
        chain.reverse()
        active = [j.attrib["name"] for j in chain if j.attrib["type"] != "fixed"]
        if tuple(active) != JOINT_NAMES:
            raise CartesianIKError("Nominal URDF must have the raw hardware fr3_joint1..7 order")
        self._chain = []
        for joint in chain:
            origin = joint.find("origin")
            xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            _vector(xyz, (3,), "URDF origin xyz")
            _vector(rpy, (3,), "URDF origin rpy")
            fixed = np.eye(4)
            fixed[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            fixed[:3, 3] = xyz
            if joint.attrib["type"] == "fixed":
                self._chain.append((fixed, None, None))
                continue
            if joint.attrib["type"] != "revolute" or joint.find("mimic") is not None:
                raise CartesianIKError("Only seven known revolute joints and fixed flange joints are supported")
            axis = _vector(np.fromstring(joint.find("axis").attrib["xyz"], sep=" "), (3,), "URDF axis")
            if not np.isclose(np.linalg.norm(axis), 1., rtol=0, atol=1e-12):
                raise CartesianIKError("Nominal URDF joint axis is not normalized")
            index = JOINT_NAMES.index(joint.attrib["name"])
            limit = joint.find("limit")
            if limit is None:
                raise CartesianIKError("Nominal joint is missing its position limits")
            self.lower[index] = max(self.lower[index], float(limit.attrib["lower"]))
            self.upper[index] = min(self.upper[index], float(limit.attrib["upper"]))
            self._chain.append((fixed, axis.copy(), index))
        if not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all() or np.any(self.lower >= self.upper):
            raise CartesianIKError("Invalid effective nominal/hardware soft joint limits")

    def _fk_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        transform = np.eye(4)
        axes, origins = np.zeros((3, 7)), np.zeros((3, 7))
        for fixed, axis, index in self._chain:
            transform = transform @ fixed
            if index is not None:
                origins[:, index] = transform[:3, 3]
                axes[:, index] = transform[:3, :3] @ axis
                moving = np.eye(4)
                moving[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
                transform = transform @ moving
        jacobian = np.empty((6, 7))
        jacobian[:3] = np.cross(axes.T, (transform[:3, 3, None] - origins).T).T
        jacobian[3:] = axes
        return transform, jacobian

    def pose(self, q7) -> np.ndarray:
        """Return base-to-nominal-flange [xyz(m), quaternion xyzw]."""
        q = _vector(q7, (7,), "raw hardware joints")
        transform, _ = self._fk_jacobian(q)
        quat = Rotation.from_matrix(transform[:3, :3]).as_quat()
        if quat[3] < 0:
            quat *= -1
        return np.concatenate((transform[:3, 3], quat))

    def _seed(self, seed7) -> np.ndarray:
        seed = _vector(seed7, (7,), "raw hardware IK seed").copy()
        if np.any(seed < self.lower - 1e-8) or np.any(seed > self.upper + 1e-8):
            raise CartesianIKError("IK seed is outside effective nominal/hardware soft joint limits")
        return np.clip(seed, self.lower, self.upper)

    @staticmethod
    def _error(target_position, target_rotation, transform):
        return np.concatenate((target_position - transform[:3, 3],
                               Rotation.from_matrix(target_rotation @ transform[:3, :3].T).as_rotvec()))

    def solve_pose(self, pose7, seed7) -> tuple[np.ndarray, dict]:
        """Solve near the supplied raw-q seed; never search another IK branch."""
        started = time.perf_counter()
        target = _vector(pose7, (7,), "flange xyz/quaternion-xyzw target")
        norm = float(np.linalg.norm(target[3:]))
        if not .5 <= norm <= 1.5:
            raise CartesianIKError(f"Invalid predicted quaternion norm: {norm}")
        quat = target[3:] / norm
        seed = self._seed(seed7)
        transform, _ = self._fk_jacobian(seed)
        seed_quat = Rotation.from_matrix(transform[:3, :3]).as_quat()
        sign_flipped = np.dot(quat, seed_quat) < 0
        if sign_flipped:
            quat = -quat
        target_rotation = Rotation.from_quat(quat).as_matrix()
        q = seed.copy()
        # Scale rotation to an approximate 15 cm lever arm for the least-
        # squares objective. Acceptance still uses separate physical units.
        weights = np.array([1., 1., 1., .15, .15, .15])
        damping = 1e-7
        for iteration in range(self.max_iterations + 1):
            transform, jacobian = self._fk_jacobian(q)
            error = self._error(target[:3], target_rotation, transform)
            position_error = float(np.linalg.norm(error[:3]))
            orientation_error = float(np.linalg.norm(error[3:]))
            # Leave room for the float32 wire conversion checked by solve_chunk;
            # stopping exactly on the public tolerance can cause a valid double
            # solution to fail solely because of final target quantization.
            if position_error <= .5*self.position_tolerance_m and orientation_error <= .5*self.orientation_tolerance_rad:
                jump = float(np.max(np.abs(q - seed)))
                if jump > self.max_joint_jump_rad:
                    raise CartesianIKError(f"Local IK changed joint branch or exceeded row jump: {jump:.6f} rad")
                return q.copy(), {
                    "iterations": iteration,
                    "position_error_m": position_error,
                    "orientation_error_rad": orientation_error,
                    "max_joint_delta_rad": jump,
                    "input_quaternion_norm": norm,
                    "quaternion_sign_flipped_to_seed": bool(sign_flipped),
                    "solve_ms": (time.perf_counter() - started) * 1000,
                }
            if iteration == self.max_iterations:
                break
            weighted_j = weights[:, None] * jacobian
            weighted_error = weights * error
            step = weighted_j.T @ np.linalg.solve(weighted_j @ weighted_j.T + damping * np.eye(6), weighted_error)
            step *= min(1., .04 / max(1e-12, float(np.max(np.abs(step)))))
            objective = float(weighted_error @ weighted_error)
            accepted = False
            for fraction in [1., .5, .25, .125, .0625, .03125]:
                trial = np.clip(q + fraction * step, self.lower, self.upper)
                candidate, _ = self._fk_jacobian(trial)
                residual = weights * self._error(target[:3], target_rotation, candidate)
                if float(residual @ residual) < objective:
                    q, accepted = trial, True
                    break
            if not accepted:
                break
        raise CartesianIKError(
            f"Local flange IK did not converge: position={position_error:.6g}m, "
            f"rotation={orientation_error:.6g}rad, iterations={iteration}"
        )

    def solve_chunk(self, actions50x8, seed7, *, first_row: int = 0) -> tuple[np.ndarray, dict]:
        """Solve a complete suffix transactionally, retaining original row times.

        Expired prefix joint rows are filled with the seed and must NEVER be
        replayed by the controller. Gripper values are preserved unchanged;
        the client clips/range-checks them under its separate action contract.
        """
        started = time.perf_counter()
        actions = _vector(actions50x8, (50, 8), "50x8 Cartesian action chunk")
        if not isinstance(first_row, (int, np.integer)) or not 0 <= first_row <= 48:
            raise CartesianIKError("first_row must leave at least two unexpired targets")
        seed = self._seed(seed7)
        joints = np.repeat(seed[None, :], 50, axis=0)
        diagnostics = []
        for row in range(int(first_row), 50):
            try:
                seed, info = self.solve_pose(actions[row, :7], seed)
            except CartesianIKError as exc:
                raise CartesianIKError(f"Reject complete Cartesian chunk at row {row}: {exc}") from exc
            joints[row] = seed
            diagnostics.append({"row": row, **info})
        output = np.column_stack((joints, actions[:, 7])).astype(np.float32)
        # Check float32 wire targets as well as the double-precision solve.
        for row in range(int(first_row), 50):
            current = self.pose(output[row, :7])
            position_error = float(np.linalg.norm(current[:3] - actions[row, :3]))
            rotation_error = float((Rotation.from_quat(current[3:]).inv() * Rotation.from_quat(actions[row, 3:7])).magnitude())
            if position_error > self.position_tolerance_m or rotation_error > self.orientation_tolerance_rad:
                raise CartesianIKError(f"Float32 IK target residual exceeds tolerance at row {row}")
            diagnostics[row-int(first_row)]["wire_position_error_m"] = position_error
            diagnostics[row-int(first_row)]["wire_orientation_error_rad"] = rotation_error
        return output, {
            "urdf_sha256": self.urdf_sha256,
            "base_frame": "fr3_link0", "target_frame": "fr3_link8",
            "joint_convention": "raw_hardware_radians_no_joint7_offset",
            "first_solved_row": int(first_row), "skipped_prefix_rows": int(first_row),
            "solved_rows": len(diagnostics), "expired_prefix_kind": "seed_placeholder_not_for_execution",
            "max_position_error_m": max(r["wire_position_error_m"] for r in diagnostics),
            "max_orientation_error_rad": max(r["wire_orientation_error_rad"] for r in diagnostics),
            "max_joint_delta_rad": max(r["max_joint_delta_rad"] for r in diagnostics),
            "total_ms": (time.perf_counter() - started) * 1000,
            "rows": diagnostics,
        }
