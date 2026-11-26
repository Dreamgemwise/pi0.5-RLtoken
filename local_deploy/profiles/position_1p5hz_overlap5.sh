#!/usr/bin/env bash
# Explicit experiment profile. Source only from the dedicated launchers below;
# this legacy experiment selects blending explicitly, independently of the
# main launcher's RTC-suffix default.
# These agreed experiment values intentionally replace inherited tuning values.
# Robot/network, camera, checkpoint and logging environment remain caller-owned.
export POSITION_DEPLOY_PROFILE=position_1p5hz_overlap5
export CONTROLLER_MODE=joint
export POSITION_REFERENCE_MODE=otg
export POSITION_QUEUE_MODE=blend
export POSITION_LOOKAHEAD_SEC=0.08
export DYNAMICS_FACTOR=0.2
export POSITION_ACCELERATION_FACTOR=0.1
export POSITION_JERK_FACTOR=0.04
export POSITION_OVERLAP_STEPS=5
export POSITION_MIN_OVERLAP_STEPS=4
export REQUEST_HZ=1.5
export POSITION_EMA_ALPHA=0.35
export POSITION_EMA_BLEND=0.35
export BOUNDARY_BLEND_STEPS=0
export RTC_EXECUTE_HORIZON=15
export RTC_GUIDANCE=0.3
export GRIPPER_STATE_TIMEOUT=0.25
