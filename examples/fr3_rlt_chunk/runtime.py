"""Pure C10 execution contracts; importing this module never opens hardware."""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
import numpy as np

PROTOCOL = "fr3_base40k_chunk_rlt_v2"
CHUNK = 10
DT = 1 / 15
EPISODE_FORMAT = "fr3_base40k_chunk_rlt_episode_v1"


def pose_chunk(actions, contract):
    a = np.asarray(actions, np.float64).copy()
    if a.shape != (CHUNK, 8) or not np.isfinite(a).all():
        raise ValueError("Direct Actor must output finite C10x8 absolute poses")
    low, high = (np.asarray(contract[k]) for k in ("xyz_min_m", "xyz_max_m"))
    if np.any(a[:, :3] < low - .05) or np.any(a[:, :3] > high + .05):
        raise ValueError("Actor pose outside verified model workspace")
    norms = np.linalg.norm(a[:, 3:7], axis=-1)
    if np.any(norms < 1e-8):
        raise ValueError("Actor quaternion must be nonzero")
    a[:, 3:7] /= norms[:, None]
    for i in range(1, CHUNK):
        if a[i-1, 3:7] @ a[i, 3:7] < 0:
            a[i, 3:7] *= -1
    a[:, 7] = np.clip(a[:, 7], 0, 1)
    return a.astype(np.float32)


def chunk_message(actions, capture_ts, action_id):
    a = np.asarray(actions, np.float32)
    if a.shape != (CHUNK, 8) or not np.isfinite(a).all():
        raise ValueError("Chunk wire requires C10x8 finite absolute poses")
    if not np.allclose(np.linalg.norm(a[:, 3:7], axis=-1), 1., atol=1e-5, rtol=0):
        raise ValueError("Wire quaternions must be normalized")
    if np.any((a[:, 7] < 0) | (a[:, 7] > 1)):
        raise ValueError("Wire gripper values must be closed fractions")
    if not np.isfinite(capture_ts) or capture_ts <= 0 or type(action_id) is not int or action_id <= 0:
        raise ValueError("Original capture timestamp and positive action ID required")
    return dict(actions=a.tobytes(), actions_shape=[CHUNK, 8], capture_ts=float(capture_ts),
        trajectory_start_ts=float(capture_ts), chunk_clock="adoption", policy_dt=DT,
        action_id=action_id, action_space="absolute_cartesian_pose",
        pose_kind="nominal_model_base_to_flange_fk", base_frame="fr3_link0", target_frame="fr3_link8",
        position_units="m", orientation="quaternion_xyzw", stop_requested=False)


@dataclass
class ChunkCycle:
    """Track controller acknowledgement without claiming physical arrival.

    ``observe`` consumes ``execution_status`` from the state packet. A full
    horizon produces ``chunk_complete``; a matching interrupted horizon
    produces ``chunk_interrupted`` and releases pending ownership without
    advancing ``completed_at``. The caller must move to HOLD and preserve a
    partial episode rather than treating that event as a completed chunk.

    This helper does not alter the controller's inherited gripper close lock,
    per-row gripper schedule, or OTG lookahead. Row counts describe the adopted
    time axis, not measured pose arrival or completed gripper hardware calls.
    """
    pending_id: int | None = None
    acknowledged: bool = False
    sent_at: float = 0.
    adopted_at: float = 0.
    completed_at: float = 0.
    anchor_inflight: bool = False
    generation: int = 0

    def submitted(self, identity, sent_at):
        if self.pending_id is not None:
            raise RuntimeError("Cannot replace an unfinished C10 chunk")
        self.pending_id, self.sent_at, self.acknowledged = identity, sent_at, False
        self.adopted_at = 0.

    def observe(self, status):
        if self.pending_id is None or status.get("action_id") != self.pending_id:
            return []
        c = status.get("rlt_control", {})
        if status.get("total_rows") != CHUNK or c.get("chunk_clock") != "adoption":
            raise RuntimeError("Wrong controller chunk/clock contract")
        if type(status.get("first_row")) is not int or status["first_row"] != 0:
            raise RuntimeError("Controller must explicitly acknowledge first_row zero")
        adopted = c.get("adoption_ts_unix")
        if (type(adopted) not in (float, int) or not math.isfinite(adopted)
                or adopted <= 0 or adopted < self.sent_at - .01):
            raise RuntimeError("Controller did not acknowledge a finite real adoption clock")
        adopted = float(adopted)
        if self.acknowledged and adopted != self.adopted_at:
            raise RuntimeError("Controller changed an adopted chunk clock")
        rows = status.get("completed_rows")
        if type(rows) is not int or not 0 <= rows <= CHUNK:
            raise RuntimeError("Controller row count is outside the adopted chunk")
        completion = c.get("chunk_completion")
        if completion not in ("running", "horizon_consumed", "interrupted"):
            raise RuntimeError("Controller chunk completion state is invalid")
        if completion != "running":
            stamp = c.get("completion_ts_unix")
            if (type(stamp) not in (float, int) or not math.isfinite(stamp)
                    or stamp < adopted):
                raise RuntimeError("Controller completion requires a finite clock after adoption")
            stamp = float(stamp)
            if completion == "horizon_consumed" and (rows != CHUNK or stamp < adopted + CHUNK * DT - .003):
                raise RuntimeError("Controller completion lacks all ten elapsed rows")
        events = []
        if not self.acknowledged:
            self.acknowledged, self.adopted_at = True, adopted
            events.append(dict(event="chunk_ack", decision_id=self.pending_id, adopted_ts=self.adopted_at,
                               first_row=status["first_row"], total_rows=CHUNK))
        if completion == "horizon_consumed":
            events.append(dict(event="chunk_complete", decision_id=self.pending_id,
                               completed_rows=CHUNK, complete_ts=stamp))
            self.pending_id, self.completed_at = None, stamp
        elif completion == "interrupted":
            events.append(dict(event="chunk_interrupted", decision_id=self.pending_id,
                               completed_rows=rows, interrupted_ts=stamp))
            self.pending_id = None
        return events

    def cancel(self):
        self.pending_id = None
        self.anchor_inflight = False
        self.generation += 1

    def can_request(self):
        return self.pending_id is None and not self.anchor_inflight

    def accept_anchor(self, capture_ts, generation, now=None):
        now = time.time() if now is None else now
        return (generation == self.generation and self.pending_id is None
                and capture_ts >= self.completed_at and 0 <= now - capture_ts <= .5)
