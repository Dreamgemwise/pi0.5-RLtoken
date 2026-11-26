import json

import pytest

from openpi.policies.policy_config import _validate_checkpoint_action_metadata

CONTRACT = {
    "action_space": "joint_position",
    "action_horizon": 50,
    "action_dim": 8,
    "gripper_convention": "closed_fraction",
    "policy_dt": 1 / 15,
    "joint7_input_offset_rad": 0.7853981852531433,
    "joint7_output_offset_rad": 0.0,
}


def test_velocity_checkpoints_cannot_be_relabelled_as_position(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        _validate_checkpoint_action_metadata(tmp_path, CONTRACT)
    directory = tmp_path / "assets"
    directory.mkdir()
    marker = directory / "conversion_policy_metadata.json"
    marker.write_text(json.dumps({**CONTRACT, "action_space": "joint_velocity"}))
    with pytest.raises(ValueError, match="action_space"):
        _validate_checkpoint_action_metadata(tmp_path, CONTRACT)
    marker.write_text(json.dumps(CONTRACT))
    _validate_checkpoint_action_metadata(tmp_path, CONTRACT)


def test_position_coordinate_and_horizon_contracts_are_checked(tmp_path):
    directory = tmp_path / "assets"
    directory.mkdir()
    marker = directory / "conversion_policy_metadata.json"
    for changed in ({"joint7_output_offset_rad": 0.785}, {"action_horizon": 16}):
        marker.write_text(json.dumps({**CONTRACT, **changed}))
        with pytest.raises(ValueError, match="mismatch"):
            _validate_checkpoint_action_metadata(tmp_path, CONTRACT)
    _validate_checkpoint_action_metadata(tmp_path, {})


@pytest.mark.parametrize("initializer", [None, "pi05_droid", "insert_task_weights"])
def test_original_base_contract_rejects_missing_or_different_initializer(tmp_path, initializer):
    directory = tmp_path / "assets"
    directory.mkdir()
    actual = dict(CONTRACT)
    if initializer is not None:
        actual["initialization_model"] = initializer
    marker = directory / "conversion_policy_metadata.json"
    marker.write_text(json.dumps(actual))
    expected = {**CONTRACT, "initialization_model": "pi05_base"}
    with pytest.raises(ValueError, match="initialization_model"):
        _validate_checkpoint_action_metadata(tmp_path, expected)
    marker.write_text(json.dumps(expected))
    _validate_checkpoint_action_metadata(tmp_path, expected)
