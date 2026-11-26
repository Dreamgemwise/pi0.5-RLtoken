# FR3 Base40k H50 RLT control protocol v1

Dedicated executable: `cartesian_rlt_robot_server`. The original Cartesian server
and original unwrapped chunk wire are unchanged; this executable accepts only
RLT envelopes on tcp 5576 and publishes state on tcp 5575.

Every envelope is a MessagePack map:

```text
version: "fr3_base40k_rlt_v1"
kind: "handoff" | "policy" | "teleop" | "heartbeat" | "stop"
session_id: positive uint64, fixed for one server lifetime
epoch: positive uint64, increment at every handoff
command_id: positive uint64, strictly increasing within session, allocated at send
sent_ts: real wall Unix seconds, must be <=250ms old and <=100ms future
owner: "hold" | "policy" | "human"
```

`handoff` adds `lease_sec` (0.05..0.25, normally .25) and
`planner_recovery_ack` (nonnegative uint64, the last observed recovery count,
initially zero); the acknowledgement must equal the server's current recovery
count. Even a future-epoch handoff queued before a failure cannot release HOLD.
The first claim must
request `hold`. Later handoffs require same session and epoch greater than
current. Every accepted handoff immediately cancels the old motion plan and
queued gripper work, brakes continuously, and acknowledges the new owner/epoch.
Motion begins only on a subsequent matching `policy` or `teleop` packet.
Explicit `stop` remains permanently latched; it cannot be resumed by handoff.
Owned stop packets use a separate mailbox and cannot be discarded behind normal
heartbeats. The servo validates ownership again; a newer heartbeat ID cannot
invalidate an otherwise current owned stop. The last_command_id stays monotonic.
After lease expiration, a fresh explicit stop matching the now-confirmed
session/epoch/hold owner may still permanently latch stop: relinquishing motion
does not require a live motion lease. Existing-owner heartbeats and motion still
require a fresh lease; recovery requires an explicit newer-epoch handoff.

`policy` requires owner policy and adds `chunk`: the exact existing
`CartesianActionChunk.to_msg()` map, H50 only, original observation capture_ts.
The nested action_id equals envelope command_id. No timestamp rejuvenation.

`teleop` requires owner human and adds `pose`: 8 numeric values, nominal
fr3_link0->fr3_link8 xyz[m], unit xyzw, closed_fraction[0,1]. Updates at 15Hz;
It also requires `gripper_intent: "hold" | "open" | "close"`. Neutral `hold`
never dispatches a gripper command, regardless of pose[7]. Explicit open/close
sets the target intent to 0/1; the first explicit intent is dispatched even if
initial commanded-state history is unknown (for example, starting while holding
an object). Later identical known intents are deduplicated. Neither object width
nor a startup boolean is used to guess an initial open/closed command state.
The target is tracked directly by the same continuously retained OTG state,
with independent constrained axes and no model lookahead. No 66.7ms artificial
curve or common arrival deadline is attached to a human endpoint. Model policy
chunks retain their original time synchronization and lookahead.
Position goal must stay within 20mm / 0.1rad of the current OTG reference
at adoption (reject without granting extra control). Manual RT opening bypasses
the automatic close latch only while this human epoch remains current.

`heartbeat` contains no target; it renews the ownership lease only. Send at 20Hz
from an independent control loop, never from the blocked inference worker.
Teleop goals also expire after 250ms without a new teleop goal, even if ownership
heartbeats continue. Policy plans expire on their original H*dt deadline.

Lease expiration invalidates the old epoch, increments epoch, changes owner to
hold and brakes. New commands need an explicit newer handoff; old heartbeats,
old infer results and old handoff retries cannot revive it. Client should read
state acknowledgement before acting. Session stealing is refused: a new process
must restart the dedicated controller. This is arbitration, not authentication.

`execution_status.rlt_control` fields:

```text
version, session_id, epoch, owner, last_command_id, lease_fresh, stop_latched,
rejected_count, last_rejected_command_id, reference_pose_ee (16 col-major),
reference_chart (6), reference_chart_velocity (6), reference_chart_acceleration (6)
phase_sec, adoption_elapsed_sec, target_timestamp,
target_pose_flange (8), target_source (policy|human|hold)
gripper_intent (hold|open|close)
planner_recovery_count, planner_last_error_code, planner_recovery_hold
```

Derivative coordinates are base XYZ and fixed-initial-EE SO(3) log chart;
they are not spatial twist. `last_command_id` acknowledges servo adoption of
control or target, not physical arrival. `action_id/action_seq/row` retain
motion-plan meaning; heartbeats do not change them. Original state and gripper
feedback fields remain. Gripper commands already executing in libfranka cannot
be retroactively erased; both their start/completion and ownership changes are
logged, and new pending commands remain cancelled.

An exact position-solver `-111` triggers one validated braking integration from
the unchanged continuous/discrete reference history. It then revokes the epoch,
cancels the active plan and pending gripper commands, and enters a live HOLD.
Telemetry, preview and collection continue; old inference and old manual packets
are rejected. The client must first release RB and press it again to resume
manual control, or explicitly press START/o after release to resume policy.
Heartbeats alone never resume motion. Other errors, invalid bounds, gripper
faults and an invalid recovery brake remain fatal; lease expiry stays distinct.
`target_timestamp` for human endpoints is the current servo sample time;
policy targets retain sample time plus policy lookahead.


Base40k identity is also checked before ownership is claimed: the policy must
identify `pi05_base`, H50 / 15 Hz, exact full-vision/full-action Base40k config,
and the dedicated `fr3_base40k_rlt_v1` feature protocol. A DROID token, Actor,
or replay contract cannot be used. Default policy request frequency is 0.5 Hz;
the action clock remains 15 Hz. Execution recording remains anchored through
the full 50/15-second prediction horizon, including samples after one second.
