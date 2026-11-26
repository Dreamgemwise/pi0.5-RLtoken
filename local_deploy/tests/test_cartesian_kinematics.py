"""Nominal FK/IK contract tests; no ROS, model, camera, or robot connection."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/fr3_realtime"))
from cartesian_kinematics import CartesianIKError, NominalFr3Kinematics

DATASET = ROOT / "datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange"
URDF = DATASET / "kinematics/fr3_nominal_arm.urdf"
Q0 = np.array([.09255766123533249, .01652565412223339, .23077096045017242,
               -2.3538546562194824, -.030089683830738068, 2.2036571502685547, 1.3130764961242676])


@pytest.fixture
def model():
    return NominalFr3Kinematics(URDF, json.loads((DATASET / "conversion_report.json").read_text())["model_sha256"])


def test_recorded_nominal_flange_pose_and_raw_joint_seven(model):
    expected = np.asarray(json.loads((DATASET / "conversion_report.json").read_text())["episode_109_frame_0_cartesian_state"][:7])
    actual = model.pose(Q0)
    np.testing.assert_allclose(actual[:3], expected[:3], rtol=0, atol=2e-8)
    assert (Rotation.from_quat(actual[3:]).inv() * Rotation.from_quat(expected[3:])).magnitude() < 1e-7
    wrong = Q0.copy(); wrong[6] -= np.pi/4
    assert (Rotation.from_quat(model.pose(wrong)[3:]).inv()*Rotation.from_quat(actual[3:])).magnitude() > .7


def test_analytic_world_jacobian_matches_independent_pose_differences(model):
    rng = np.random.default_rng(41)
    for _ in range(8):
        q = Q0 + rng.uniform(-.15, .15, 7)
        _, jac = model._fk_jacobian(q)
        numeric = np.empty((6,7)); h = 1e-6
        for joint in range(7):
            plus, minus = q.copy(), q.copy(); plus[joint] += h; minus[joint] -= h
            a, b = model.pose(plus), model.pose(minus)
            numeric[:3,joint] = (a[:3]-b[:3])/(2*h)
            numeric[3:,joint] = (Rotation.from_quat(a[3:])*Rotation.from_quat(b[3:]).inv()).as_rotvec()/(2*h)
        np.testing.assert_allclose(jac, numeric, rtol=0, atol=2e-9)


def test_local_pose_perturbations_solve_without_branch_switch(model):
    rng = np.random.default_rng(18)
    for _ in range(30):
        target = model.pose(Q0)
        target[:3] += rng.uniform(-.01,.01,3)
        target[3:] = (Rotation.from_quat(target[3:])*Rotation.from_rotvec(rng.uniform(-.025,.025,3))).as_quat()
        q, diag = model.solve_pose(target, Q0)
        assert diag["position_error_m"] <= model.position_tolerance_m
        assert diag["orientation_error_rad"] <= model.orientation_tolerance_rad
        assert np.max(np.abs(q-Q0)) <= model.max_joint_jump_rad
        assert np.all(q >= model.lower) and np.all(q <= model.upper)


def test_quaternion_sign_and_small_norm_error_do_not_change_joint_solution(model):
    target = model.pose(Q0); target[0] += .003
    a, _ = model.solve_pose(target, Q0)
    target[3:] *= -1.003
    b, info = model.solve_pose(target, Q0)
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    assert info["input_quaternion_norm"] == pytest.approx(1.003)


def test_suffix_keeps_gripper_and_skips_expired_unreachable_prefix(model):
    target = model.pose(Q0)
    actions = np.repeat(np.r_[target,.9375][None],50,axis=0)
    actions[:2,:3] = 20  # expired prefix must not be solved or replayed
    original = actions.copy()
    result, info = model.solve_chunk(actions,Q0,first_row=2)
    assert result.shape == (50,8) and result.dtype == np.float32
    np.testing.assert_array_equal(actions,original)
    np.testing.assert_array_equal(result[:,7], actions[:,7])
    np.testing.assert_allclose(result[:2,:7],np.repeat(Q0[None],2,axis=0),atol=1e-7)
    assert info["first_solved_row"] == 2 and info["solved_rows"] == 48
    assert info["max_position_error_m"] <= 1e-5 and info["max_orientation_error_rad"] <= 1e-4
    assert info["total_ms"] >= 0


def test_moving_chunk_warm_starts_each_row_and_preserves_endpoint(model):
    q = np.repeat(Q0[None],50,axis=0)
    q[:,0] += np.linspace(0,.07,50)
    q[:,3] -= np.linspace(0,.04,50)
    actions = np.column_stack(([model.pose(row) for row in q],np.linspace(0,1,50)))
    result, info = model.solve_chunk(actions,Q0)
    assert info["max_joint_delta_rad"] < .01
    np.testing.assert_allclose(model.pose(result[-1,:7])[:3],actions[-1,:3],atol=1e-5)


def test_checksum_mismatch_fails_before_any_ik():
    with pytest.raises(CartesianIKError,match="checksum"):
        NominalFr3Kinematics(URDF,"0"*64)


@pytest.mark.parametrize("corruption", ["unreachable","zero_quaternion","nan","limit_seed","row_jump"])
def test_bad_pose_or_seed_rejects_without_modifying_input(model,corruption):
    target=model.pose(Q0); seed=Q0.copy()
    if corruption=="unreachable": target[:3]=[4,4,4]
    elif corruption=="zero_quaternion": target[3:]=0
    elif corruption=="nan": target[1]=np.nan
    elif corruption=="limit_seed": seed[3]=0
    elif corruption=="row_jump":
        model.max_joint_jump_rad=.0001; target[0]+=.01
    with pytest.raises(CartesianIKError): model.solve_pose(target,seed)


def test_bad_row_rejects_the_whole_chunk_and_keeps_callers_seed(model):
    actions=np.repeat(np.r_[model.pose(Q0),0][None],50,axis=0)
    actions[19,:3]=[8,8,8]
    seed=Q0.copy(); saved=actions.copy()
    with pytest.raises(CartesianIKError,match="row 19"):
        model.solve_chunk(actions,seed)
    np.testing.assert_array_equal(actions,saved);np.testing.assert_array_equal(seed,Q0)
    for row in [-1,49,50,1.5]:
        with pytest.raises(CartesianIKError,match="first_row"):
            model.solve_chunk(saved,seed,first_row=row)
