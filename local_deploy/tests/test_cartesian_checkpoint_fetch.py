"""Check remote-checkpoint contracts without network or a GPU."""
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cartesian_fetch", DEPLOY / "fetch_server_cartesian_checkpoint.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def manifest():
    return {
        "checkpoint_commit_timestamp_nsecs": 123,
        "policy_metadata": {
            "action_space": "absolute_cartesian_pose", "initialization_model": "pi05_base",
            "action_dim": 8, "action_horizon": 50, "pose_kind": "nominal_model_base_to_flange_fk",
            "base_frame": "fr3_link0", "target_frame": "fr3_link8", "position_units": "m",
            "orientation": "quaternion_xyzw", "observation_state": "joint_position_plus_gripper",
            "dataset_observation_column": "observation.joint_state", "gripper_convention": "closed_fraction",
            "rtc_enabled": False, "policy_dt": 1 / 15, "action_dt": 1 / 15,
        },
        "files": {name: {"size": 1, "sha256": "0" * 64} for name in (
            "params/manifest.ocdbt", "params/_METADATA", "_CHECKPOINT_METADATA",
            "assets/conversion_policy_metadata.json", f"assets/{fetch.ASSET_ID}/norm_stats.json")},
    }


def test_current_cartesian_contract_and_destination_are_separate():
    fetch.validate_manifest(manifest())
    assert "cartesian_flange_server" in str(fetch.LOCAL_CHECKPOINT)
    assert "joint_position_server" not in str(fetch.LOCAL_CHECKPOINT)


@pytest.mark.parametrize("key,value", [
    ("action_space", "joint_position"), ("target_frame", "tcp"),
    ("pose_kind", "measured_tcp_pose"), ("orientation", "quaternion_wxyz"),
    ("position_units", "mm"), ("rtc_enabled", True), ("action_dt", 1 / 50),
    ("observation_state", "cartesian_pose_plus_gripper"),
])
def test_incompatible_control_contract_is_rejected(key, value):
    data = manifest(); data["policy_metadata"][key] = value
    with pytest.raises(ValueError): fetch.validate_manifest(data)


@pytest.mark.parametrize("name", ["../joint_model/params/x", "/tmp/params/x", "train_state/optimizer"])
def test_manifest_cannot_write_outside_inference_checkpoint(name):
    data = manifest(); data["files"][name] = {"size": 1, "sha256": "0" * 64}
    with pytest.raises(ValueError): fetch.validate_manifest(data)


def test_partial_or_uncommitted_checkpoint_is_rejected():
    data = manifest(); del data["files"]["params/manifest.ocdbt"]
    with pytest.raises(ValueError): fetch.validate_manifest(data)
    data = manifest(); data["checkpoint_commit_timestamp_nsecs"] = None
    with pytest.raises(ValueError): fetch.validate_manifest(data)


def manifest40k():
    data = manifest()
    data["checkpoint"] = "/server/cartesian_lora40k/39999"
    data["policy_metadata"].update(
        training_recipe="cartesian_flange_language_image_lora_action_full_40k",
        training_image_backbone_frozen=True, training_language_backbone_frozen=True,
        training_action_expert_full=True, image_lora_rank=16, image_lora_alpha=16.0,
        language_lora_rank=16, optimizer_updates=40000,
    )
    return data


def test_40k_download_requires_the_final_step_and_correct_adapter_recipe():
    data = manifest40k()
    recipe = data["policy_metadata"]["training_recipe"]
    fetch.validate_manifest(data, expected_step=39999, expected_recipe=recipe)
    with pytest.raises(ValueError): fetch.validate_manifest(data, expected_step=19999, expected_recipe=recipe)
    with pytest.raises(ValueError): fetch.validate_manifest(data, expected_step=39999, expected_recipe="old_recipe")


@pytest.mark.parametrize("key,value", [
    ("training_image_backbone_frozen", False), ("training_language_backbone_frozen", False),
    ("training_action_expert_full", False), ("image_lora_rank", 0),
    ("image_lora_alpha", 32.0), ("optimizer_updates", 20000),
])
def test_40k_download_rejects_different_training_scope(key, value):
    data = manifest40k()
    data["policy_metadata"][key] = value
    with pytest.raises(ValueError):
        fetch.validate_manifest(data, expected_step=39999, expected_recipe="cartesian_flange_language_image_lora_action_full_40k")


FULL_VISION_RECIPE = "cartesian_flange_vision_full_action_full_language_lora_40k"


def manifest_full_vision40k():
    data = manifest()
    data["checkpoint"] = "/server/cartesian_vision_full40k/39999"
    data["policy_metadata"].update(
        training_recipe=FULL_VISION_RECIPE,
        training_image_encoder_frozen=False, training_image_backbone_frozen=False,
        training_image_encoder_full=True, training_language_backbone_frozen=True,
        training_action_expert_full=True, image_lora_rank=0,
        language_lora_rank=16, optimizer_updates=40000,
    )
    return data


def test_full_vision40k_download_accepts_the_distinct_training_scope():
    fetch.validate_manifest(manifest_full_vision40k(), expected_step=39999, expected_recipe=FULL_VISION_RECIPE)


@pytest.mark.parametrize("key,value", [
    ("training_image_encoder_frozen", True), ("training_image_backbone_frozen", True),
    ("training_image_encoder_full", False), ("training_language_backbone_frozen", False),
    ("training_action_expert_full", False), ("image_lora_rank", 16),
    ("language_lora_rank", 8), ("optimizer_updates", 20000),
    ("image_lora_rank", False), ("training_image_encoder_full", 1),
])
def test_full_vision40k_download_rejects_mislabelled_or_mistyped_scope(key, value):
    data = manifest_full_vision40k()
    data["policy_metadata"][key] = value
    with pytest.raises(ValueError, match=key):
        fetch.validate_manifest(data, expected_step=39999, expected_recipe=FULL_VISION_RECIPE)


@pytest.mark.parametrize("key", [
    "training_image_encoder_frozen", "training_image_backbone_frozen", "training_image_encoder_full",
    "training_language_backbone_frozen", "training_action_expert_full", "image_lora_rank",
    "language_lora_rank", "optimizer_updates",
])
def test_full_vision40k_download_requires_complete_scope_metadata(key):
    data = manifest_full_vision40k()
    del data["policy_metadata"][key]
    with pytest.raises(ValueError, match=key):
        fetch.validate_manifest(data, expected_step=39999, expected_recipe=FULL_VISION_RECIPE)


def test_image_lora_checkpoint_cannot_impersonate_full_vision_by_renaming_recipe():
    data = manifest40k()
    data["policy_metadata"]["training_recipe"] = FULL_VISION_RECIPE
    with pytest.raises(ValueError):
        fetch.validate_manifest(data, expected_step=39999, expected_recipe=FULL_VISION_RECIPE)


def manifest_droid15():
    data = manifest_full_vision40k()
    data["checkpoint"] = "/server/cartesian_droid15/39999"
    data["policy_metadata"].update(initialization_model="pi05_droid", action_horizon=15,
                                   training_recipe=fetch.DROID_RECIPE, wire_action_dim=8, model_action_dim=32)
    return data


def validate_droid(data, **kwargs):
    fetch.validate_manifest(data, expected_step=39999, expected_recipe=fetch.DROID_RECIPE,
                            expected_initializer="pi05_droid", expected_action_horizon=15, **kwargs)


def test_droid15_requires_explicit_initializer_and_horizon_and_complete_scope():
    data = manifest_droid15()
    validate_droid(data)
    with pytest.raises(ValueError, match="initialization_model"):
        fetch.validate_manifest(data)


@pytest.mark.parametrize("key,value", [
    ("initialization_model", "pi05_base"), ("action_horizon", 50),
    ("training_recipe", FULL_VISION_RECIPE), ("wire_action_dim", 7), ("model_action_dim", 8),
    ("wire_action_dim", True), ("image_lora_rank", 16), ("training_image_encoder_full", False),
    ("training_language_backbone_frozen", False), ("training_action_expert_full", False),
])
def test_droid15_rejects_base_or_h50_or_other_training_scope(key, value):
    data = manifest_droid15()
    data["policy_metadata"][key] = value
    with pytest.raises(ValueError):
        validate_droid(data)


@pytest.mark.parametrize("initializer,horizon", [("pi05_base", 15), ("pi05_droid", 50), ("other", 15), ("pi05_droid", True)])
def test_only_explicit_supported_initializer_horizon_pairs_are_allowed(initializer, horizon):
    with pytest.raises(ValueError, match="initializer/horizon"):
        fetch.validate_manifest(manifest_droid15(), expected_initializer=initializer, expected_action_horizon=horizon)


def downloaded_droid(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    checkpoint = repo / "checkpoints/droid/39999"
    data = manifest_droid15()
    norm = {"norm_stats": {key: {field: [0.] * 8 for field in ("mean", "std", "q01", "q99")}
                            for key in ("state", "actions")}}
    for name in data["files"]:
        p = checkpoint / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if name == "assets/conversion_policy_metadata.json":
            content = json.dumps(data["policy_metadata"]).encode()
        elif name.endswith("norm_stats.json"):
            content = json.dumps(norm).encode()
        else:
            content = b"checkpoint content"
        p.write_bytes(content)
        data["files"][name] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    asset = repo / "assets/pi05_fr3_cartesian_droid_h15" / fetch.ASSET_ID
    asset.mkdir(parents=True)
    (asset / "norm_stats.json").write_text(json.dumps(norm))
    dataset = repo / "datasets" / fetch.ASSET_ID
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text('{"fps":15}')
    (dataset / "conversion_report.json").write_text('{"source":"recorded joints"}')
    provenance = dict(
        config_name="pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k",
        action_horizon=15, stat_dimensions=8, model_action_dimensions_after_padding=32,
        action_space="absolute_cartesian_pose", base_frame="fr3_link0", target_frame="fr3_link8",
        dataset_observation_column="observation.joint_state", action_vectors_including_horizon_padding=648150,
    )
    for key, path in [("norm_stats_sha256", asset / "norm_stats.json"),
                      ("source_info_sha256", dataset / "meta/info.json"),
                      ("conversion_report_sha256", dataset / "conversion_report.json")]:
        provenance[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (asset / "norm_stats_provenance.json").write_text(json.dumps(provenance))
    monkeypatch.setattr(fetch, "REPO", repo)
    return checkpoint, data, asset, dataset


def test_droid_download_uses_dedicated_h15_norm_and_checks_sources(tmp_path, monkeypatch):
    checkpoint, data, asset, dataset = downloaded_droid(tmp_path, monkeypatch)
    old = fetch.REPO / "assets/pi05_fr3_insert_cartesian_flange" / fetch.ASSET_ID
    old.mkdir(parents=True)
    (old / "norm_stats.json").write_text('{"old_h50": true}')
    fetch.verify(checkpoint, data)


@pytest.mark.parametrize("mutation", ["missing_h15", "h50_provenance", "changed_norm", "changed_info", "changed_conversion"])
def test_droid_download_rejects_h50_or_changed_norm_sources(tmp_path, monkeypatch, mutation):
    checkpoint, data, asset, dataset = downloaded_droid(tmp_path, monkeypatch)
    if mutation == "missing_h15":
        (asset / "norm_stats.json").unlink()
    elif mutation == "h50_provenance":
        p = asset / "norm_stats_provenance.json"
        provenance = json.loads(p.read_text())
        provenance["action_horizon"] = 50
        p.write_text(json.dumps(provenance))
    elif mutation == "changed_norm":
        (asset / "norm_stats.json").write_text('{"wrong":"norm"}')
    elif mutation == "changed_info":
        (dataset / "meta/info.json").write_text('{"fps":30}')
    else:
        (dataset / "conversion_report.json").write_text('{"source":"other"}')
    with pytest.raises(ValueError, match="normalization"):
        fetch.verify(checkpoint, data)
