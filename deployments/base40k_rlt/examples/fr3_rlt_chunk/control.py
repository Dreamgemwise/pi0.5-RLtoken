"""Pure client-side ownership envelopes and Cartesian teleoperation geometry."""
from __future__ import annotations

import secrets
import time

import numpy as np
from scipy.spatial.transform import Rotation

VERSION = "fr3_base40k_chunk_rlt_v2"


class ControlSession:
    def __init__(self, session_id=None):
        self.session_id = session_id or secrets.randbelow(2**52 - 1) + 1
        self.epoch = 0
        self.command_id = 0
        self.owner = "hold"
        self.planner_recovery_count = 0
        self.pending_recovery = None

    def packet(self, kind, *, owner=None, **fields):
        if kind == "handoff":
            if owner not in {"hold", "policy", "human"}:
                raise ValueError("handoff requires an owner")
            self.epoch += 1
            self.owner = owner
            fields["planner_recovery_ack"] = self.planner_recovery_count
        self.command_id += 1
        return dict(version=VERSION, kind=kind, session_id=self.session_id,
                    epoch=self.epoch, command_id=self.command_id,
                    owner=self.owner, sent_ts=time.time(), **fields)

    def observe(self, status):
        control = status.get("rlt_control", {})
        if control.get("version") != VERSION:
            raise RuntimeError("Need the dedicated Base40k cartesian_rlt_robot_server, not the ordinary server")
        active_session = control.get("session_id", 0)
        if active_session not in (0, self.session_id):
            raise RuntimeError("RLT controller belongs to another session; restart its terminal")
        if control.get("stop_latched"):
            raise RuntimeError("Explicit RLT stop remains latched; restart controller")
        recovery_count = control.get("planner_recovery_count", 0)
        if type(recovery_count) is not int or recovery_count < 0:
            raise RuntimeError("Malformed planner recovery count")
        if active_session == self.session_id and recovery_count > self.planner_recovery_count:
            # A numerical planning fallback is a deliberate, acknowledged
            # transition to bounded braking/hold. It is distinct from an
            # expired ownership lease and never authorizes automatic motion.
            recovery_epoch = control.get("epoch")
            if (control.get("planner_recovery_hold") is not True
                    or control.get("planner_last_error_code") != -111
                    or control.get("owner") != "hold"
                    or control.get("lease_fresh") is not True
                    or type(recovery_epoch) is not int or recovery_epoch <= 0):
                raise RuntimeError("Planner recovery lacks a fresh confirmed hold; restart controller")
            # Discard even locally reserved future handoffs: their stale
            # recovery acknowledgement prevents them from reviving the server.
            self.epoch = recovery_epoch
            self.owner = "hold"
            self.planner_recovery_count = recovery_count
            self.pending_recovery = dict(control)
        if active_session == self.session_id and control.get("epoch", 0) > self.epoch:
            # A lease expiry must never silently resume policy or human motion.
            self.epoch = int(control["epoch"])
            self.owner = "hold"
            raise RuntimeError("RLT ownership lease expired; controller invalidated the epoch")
        return control

    def take_recovery(self):
        recovery = self.pending_recovery
        self.pending_recovery = None
        return recovery


def flange_from_ee(ee_matrix, flange_ee):
    ee = np.asarray(ee_matrix, dtype=float).reshape(4, 4, order="F")
    tool = np.asarray(flange_ee, dtype=float).reshape(4, 4, order="F")
    flange = ee @ np.linalg.inv(tool)
    return np.r_[flange[:3, 3], Rotation.from_matrix(flange[:3, :3]).as_quat()]


def reference_flange(state):
    status = state.execution_status or {}
    return flange_from_ee(status["rlt_control"]["reference_pose_ee"], status["F_T_EE"])


def measured_flange(state):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(state.eef_quat_xyzw).as_matrix()
    pose[:3, 3] = state.eef_pos
    return flange_from_ee(pose.flatten(order="F"), state.execution_status["F_T_EE"])


def integrate_twist(pose7, twist6, dt, reference7, *, max_lead_m=.005):
    """Base-frame twist; finite local rotation; bound target lead over OTG."""
    pose = np.asarray(pose7, dtype=float).copy()
    twist = np.asarray(twist6, dtype=float)
    if pose.shape != (7,) or twist.shape != (6,) or not np.isfinite(np.r_[pose, twist, dt]).all():
        raise ValueError("Invalid teleoperation pose/twist")
    if not 0 < dt <= .1:
        raise ValueError("Teleoperation step must be at most 100ms")
    pose[:3] += twist[:3] * dt
    lead = pose[:3] - np.asarray(reference7)[:3]
    norm = np.linalg.norm(lead)
    if norm > max_lead_m:
        pose[:3] = np.asarray(reference7)[:3] + lead * max_lead_m / norm
    rotation = Rotation.from_rotvec(twist[3:] * dt) * Rotation.from_quat(pose[3:7])
    error = rotation * Rotation.from_quat(np.asarray(reference7)[3:7]).inv()
    vec = error.as_rotvec()
    if np.linalg.norm(vec) > .04:
        rotation = Rotation.from_rotvec(vec * .04 / np.linalg.norm(vec)) * Rotation.from_quat(reference7[3:7])
    pose[3:7] = rotation.as_quat()
    return pose
