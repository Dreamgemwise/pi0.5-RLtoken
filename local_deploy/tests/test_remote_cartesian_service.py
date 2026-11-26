from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("remote_cartesian_service_check", ROOT / "local_deploy/check_remote_cartesian_service.py")
check = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = check
SPEC.loader.exec_module(check)


def metadata():
    return dict(server="flashrt_droid_cartesian", precision="bf16", cache_frames=2,
                action_shape=[15, 8], action_horizon=15, action_dim=8,
                action_space="absolute_cartesian_pose", pose_kind="nominal_model_base_to_flange_fk",
                base_frame="fr3_link0", target_frame="fr3_link8", position_units="m",
                orientation="quaternion_xyzw", observation_state="joint_position_plus_gripper",
                dataset_observation_column="observation.joint_state", rtc_enabled=False,
                gripper_convention="closed_fraction", policy_dt=1/15, action_dt=1/15,
                joint7_input_offset_rad=np.pi/4, joint7_output_offset_rad=0.)


def observation():
    return {"observation/exterior_image_1_left": np.zeros((224, 224, 3), np.uint8),
            "observation/wrist_image_left": np.ones((224, 224, 3), np.uint8),
            "observation/joint_position": np.arange(7, dtype=np.float32)/10,
            "observation/gripper_position": np.array([.25], np.float32),
            "prompt": "Insert the red block into the green block"}


def actions():
    value = np.zeros((15, 8), np.float32)
    value[:, :3] = [.5, .2, .1]
    value[:, 6] = 1
    value[:, 7] = .2
    return value


class FakePolicy:
    def __init__(self, meta=None, outputs=None):
        self.meta = metadata() if meta is None else meta
        self.outputs = outputs
        self.requests = []
        self._ws = self
        self.closed = False

    def get_server_metadata(self):
        return self.meta

    def infer(self, obs):
        self.requests.append(obs)
        if self.outputs is not None:
            return self.outputs[len(self.requests)-1]
        return dict(actions=actions(), reused=len(self.requests) == 2,
                    server_timing=dict(infer_ms=123.))

    def close(self):
        self.closed = True


@pytest.fixture
def setup(tmp_path, monkeypatch):
    args = argparse.Namespace(host="10.10.30.187", port=8010, dataset=tmp_path,
                              episode=109, frames=[0, 5, 10], prompt=None,
                              observation_npz=None, request_hz=1e9,
                              report=tmp_path / "result.json")
    contract = dict(xyz_min_m=np.zeros(3), xyz_max_m=np.ones(3), workspace_margin_m=.05)
    monkeypatch.setattr(check, "load_cartesian_contract", lambda _: contract)
    return args


def inputs(_):
    return [(observation(), dict(episode=109, frame=frame)) for frame in (0, 5, 10)]


def test_one_connection_reset_normal_force_and_recorded_timing(setup):
    policy = FakePolicy()
    report = check.run_check(setup, policy_factory=lambda *_: policy, input_loader=inputs)
    assert report["status"] == "passed"
    assert report["robot_actions_sent"] == report["robot_connections"] == report["camera_connections"] == 0
    assert policy.requests[0]["reset"] is True
    assert "reset" not in policy.requests[1] and "force_refresh" not in policy.requests[1]
    assert policy.requests[2]["force_refresh"] is True
    assert report["kv_sequence_observed"] == [False, True, False]
    assert [item["server_infer_ms"] for item in report["results"]] == [123.] * 3
    assert all(item["client_rtt_ms"] >= 0 for item in report["results"])
    assert policy.closed
    for index in range(3):
        with np.load(setup.report.parent / f"result_request{index+1:03d}.npz") as saved:
            np.testing.assert_array_equal(saved["raw_actions"], actions())
            np.testing.assert_array_equal(saved["model_input_joints"], observation()["observation/joint_position"])
    assert json.loads(setup.report.read_text())["precision"] == "bf16"


def test_metadata_not_filled_or_relaxed(setup):
    meta = metadata()
    del meta["pose_kind"]
    policy = FakePolicy(meta)
    with pytest.raises(ValueError, match="pose_kind"):
        check.run_check(setup, policy_factory=lambda *_: policy, input_loader=inputs)
    assert not policy.requests and policy.closed
    assert json.loads(setup.report.read_text())["status"] == "failed"


@pytest.mark.parametrize("bad", [np.zeros((50, 8), np.float32), np.full((15, 8), np.nan, np.float32)])
def test_bad_output_stops_and_preserves_error(setup, bad):
    policy = FakePolicy(outputs=[dict(actions=bad)])
    with pytest.raises(ValueError):
        check.run_check(setup, policy_factory=lambda *_: policy, input_loader=inputs)
    assert len(policy.requests) == 1 and policy.closed
    assert json.loads(setup.report.read_text())["error_type"] == "ValueError"


def test_workspace_violation_rejected(setup):
    bad = actions(); bad[:, 0] = 2
    policy = FakePolicy(outputs=[dict(actions=bad)])
    with pytest.raises(ValueError, match="workspace"):
        check.run_check(setup, policy_factory=lambda *_: policy, input_loader=inputs)


def test_wrong_cache_sequence_fails_after_saved_outputs(setup):
    policy = FakePolicy(outputs=[dict(actions=actions(), reused=False)] * 3)
    with pytest.raises(ValueError, match="refresh sequence"):
        check.run_check(setup, policy_factory=lambda *_: policy, input_loader=inputs)
    report = json.loads(setup.report.read_text())
    assert report["status"] == "failed" and len(report["results"]) == 3


def test_non_flashrt_does_not_send_cache_fields_or_require_sequence(setup):
    meta = metadata(); meta["server"] = "openpi_pytorch"
    policy = FakePolicy(meta, outputs=[dict(actions=actions())] * 3)
    report = check.run_check(setup, policy_factory=lambda *_: policy, input_loader=inputs)
    assert report["status"] == "passed"
    assert all("reset" not in r and "force_refresh" not in r for r in policy.requests)
    assert "kv_sequence_expected" not in report


@pytest.mark.parametrize("key,bad", [("reused", "false"), ("server_timing", {"infer_ms": float("nan")})])
def test_bad_response_diagnostics_rejected(setup, key, bad):
    output = dict(actions=actions()); output[key] = bad
    policy = FakePolicy(outputs=[output])
    with pytest.raises(ValueError):
        check.run_check(setup, policy_factory=lambda *_: policy, input_loader=inputs)


def test_fixture_npz_is_already_offset_and_not_mutated(tmp_path):
    p = tmp_path / "fixture.npz"
    state = np.arange(8, dtype=np.float32)/10
    state[6] -= np.float32(np.pi/4)
    np.savez(p, model_joint_state=state, front_rgb=np.zeros((224,224,3),np.uint8),
             wrist_rgb=np.zeros((224,224,3),np.uint8), prompt=np.asarray("insert"))
    obs, source = check.observation_from_npz(p)
    np.testing.assert_array_equal(obs["observation/joint_position"], state[:7])
    assert source["joint7_transform"] == "already_offset_no_second_shift"


def test_existing_report_is_not_overwritten(setup):
    setup.report.write_text("existing")
    with pytest.raises(FileExistsError):
        check.run_check(setup)
    assert setup.report.read_text() == "existing"
