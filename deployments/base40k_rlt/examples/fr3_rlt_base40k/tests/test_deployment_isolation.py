"""Check deployment boundaries before model allocation or training updates."""
import ast
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.fr3_rlt_base40k import backfill, feature_policy, init_actor, learn, stage1
from examples.fr3_rlt_base40k.contract import CONFIG_NAME, finalized_episode_paths, owned_path, sha256
from examples.fr3_rlt_base40k.tests.test_backfill import FakeFeaturePolicy, events
from examples.fr3_rlt_base40k.tests.test_init_actor import token


def test_owned_paths_reject_external_symlinks_including_new_outputs(tmp_path):
    root = tmp_path / "deployment"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (root / "escaped").symlink_to(external, target_is_directory=True)
    for path in (external / "output", root / "escaped/output"):
        with pytest.raises(ValueError, match="belong to this deployment"):
            owned_path(path, root=root)
    assert owned_path(root / "new/output", root=root) == root / "new/output"


def learning_files(tmp_path, monkeypatch):
    root = tmp_path / "deployment"
    root.mkdir()
    source = {"id": "owned-base", "config": CONFIG_NAME}
    monkeypatch.setattr(learn, "ROOT", root)
    monkeypatch.setattr(learn, "source_fingerprint", lambda path: source)
    checkpoint = root / "checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz"
    token(checkpoint, source)
    contract = {"rlt_source_id": source["id"], "rlt_token_id": sha256(checkpoint)}
    path = root / "contract.json"
    path.write_text(json.dumps(contract))
    return root, source, checkpoint, path, contract


@pytest.mark.parametrize("changed", ["rlt_source_id", "rlt_token_id"])
def test_learner_rejects_foreign_source_or_token_before_optimizer(tmp_path, monkeypatch, changed):
    root, source, checkpoint, path, contract = learning_files(tmp_path, monkeypatch)
    assert learn.learning_contract(path) == contract
    contract[changed] = "foreign-droid-or-token"
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="deployment's Base40k source and trained token"):
        learn.learning_contract(path)


def test_learner_rejects_external_contract_and_token_even_if_identity_matches(tmp_path, monkeypatch):
    root, source, checkpoint, path, contract = learning_files(tmp_path, monkeypatch)
    outside_contract = tmp_path / "foreign-contract.json"
    outside_contract.write_text(path.read_text())
    outside_token = tmp_path / "foreign-token.npz"
    outside_token.write_bytes(checkpoint.read_bytes())
    for contract_path, token_path in [(outside_contract, checkpoint), (path, outside_token)]:
        with pytest.raises(ValueError, match="belong to this deployment"):
            learn.learning_contract(contract_path, token_path)


@pytest.mark.parametrize("argument", ["--episodes", "--output"])
def test_learner_cli_rejects_external_replay_and_output_before_contract_load(tmp_path, monkeypatch, argument):
    root, source, checkpoint, path, contract = learning_files(tmp_path, monkeypatch)
    outside = tmp_path / "foreign"
    outside.mkdir()
    argv = ["learn", "--episodes", str(root), "--output", str(root / "output"), "--contract", str(path)]
    argv[argv.index(argument) + 1] = str(outside)
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(learn, "RLTTrainer", lambda *a, **kw: pytest.fail("Optimizer must not be constructed"))
    with pytest.raises(ValueError, match="belong to this deployment"):
        learn.main()


def test_stage1_rejects_same_family_cache_from_different_base_checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "deployment"
    root.mkdir()
    path = root / "manifest.json"
    path.write_text(json.dumps({"format": "fr3_base40k_h50_feature_cache_v1",
        "source": {"config": CONFIG_NAME, "id": "another-base"},
        "records": [{"episode": 1, "split": "train"}, {"episode": 10, "split": "validation"}]}))
    monkeypatch.setattr(stage1, "ROOT", root)
    monkeypatch.setattr(stage1, "source_fingerprint", lambda path: {"config": CONFIG_NAME, "id": "owned-base"})
    with pytest.raises(ValueError, match="source differs"):
        stage1.checked_cache(path)


def test_stage1_rejects_external_output_before_vla_load(tmp_path, monkeypatch):
    root = tmp_path / "deployment"
    root.mkdir()
    monkeypatch.setattr(stage1, "ROOT", root)
    monkeypatch.setattr(stage1, "load_feature_policy", lambda *a: pytest.fail("No VLA allocation"))
    with pytest.raises(ValueError, match="belong to this deployment"):
        stage1.cache(SimpleNamespace(output=tmp_path / "outside", checkpoint=None, dataset=None))


def test_initializer_cannot_write_actor_into_another_deployment(tmp_path, monkeypatch):
    root = tmp_path / "deployment"
    root.mkdir()
    monkeypatch.setattr(init_actor, "ROOT", root)
    with pytest.raises(ValueError, match="belong to this deployment"):
        init_actor.initialize(root / "token", tmp_path / "outside")


def test_feature_loader_cannot_read_external_token_before_model_allocation(tmp_path, monkeypatch):
    root = tmp_path / "deployment"
    checkpoint, dataset = root / "checkpoint", root / "dataset"
    checkpoint.mkdir(parents=True)
    dataset.mkdir()
    outside = tmp_path / "token.npz"
    outside.touch()
    monkeypatch.setattr(feature_policy, "ROOT", root)
    monkeypatch.setattr(feature_policy, "DEFAULT_CHECKPOINT", checkpoint)
    monkeypatch.setattr(feature_policy, "DEFAULT_DATASET", dataset)
    monkeypatch.setattr(feature_policy, "validate_saved_contract", lambda *a: pytest.fail("No model validation/load"))
    with pytest.raises(ValueError, match="belong to this deployment"):
        feature_policy.load_feature_policy(checkpoint, dataset, outside)


def test_backfill_rejects_external_observation_paths(tmp_path):
    recorded = tmp_path / "foreign-observations"
    recorded.mkdir()
    original = events(recorded)
    root = tmp_path / "deployment"
    root.mkdir()
    with pytest.raises(ValueError, match="belong to this deployment"):
        backfill.backfill_events(original, FakeFeaturePolicy(), {}, artifact_root=root)


def test_recursive_finalized_selection_excludes_master_and_pending(tmp_path):
    names = ["run/rollout.jsonl", "run/metrics.jsonl", "run/session/episodes/episode_001.jsonl",
             "run/session/episodes/episode_002.pending", "other/episode_001.jsonl"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert [p.relative_to(tmp_path).as_posix() for p in finalized_episode_paths(tmp_path)] == [
        "other/episode_001.jsonl", "run/session/episodes/episode_001.jsonl"]
    with pytest.raises(ValueError, match="finalized"):
        finalized_episode_paths(tmp_path / "run/session/episodes/episode_002.pending")


@pytest.mark.parametrize("name,required,abbreviation", [
    ("serve_features", [], ["--por", "8023"]),
    ("rollout", ["--run-dir", "internal"], ["--policy-por", "8023"]),
    ("stage1", ["train", "--manifest", "internal", "--output", "internal"], ["--ste", "1"]),
    ("backfill", ["--episodes", "internal", "--output", "internal", "--token-checkpoint", "internal"], ["--window-s", ".4"]),
    ("learn", ["--episodes", "internal", "--output", "internal", "--contract", "internal"], ["--updat", "1"]),
    ("init_actor", ["--token-checkpoint", "internal"], ["--outp", "external"]),
])
def test_all_dedicated_cli_parsers_reject_flag_abbreviations(name, required, abbreviation, capsys):
    # Execute actual parser setup without the device/model/training code after parse_args.
    module = importlib.import_module("examples.fr3_rlt_base40k." + name)
    if name == "rollout":
        parser = module.parser()
    else:
        path = Path(__file__).resolve().parents[1] / (name + ".py")
        main = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "main")
        setup = []
        for statement in main.body:
            if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Attribute)
                    and statement.value.func.attr == "parse_args"):
                break
            setup.append(statement)
        setup.append(ast.Assign(targets=[ast.Name(id="built_parser", ctx=ast.Store())],
                                value=ast.Name(id="parser", ctx=ast.Load())))
        namespace = vars(module).copy()
        tree = ast.fix_missing_locations(ast.Module(body=setup, type_ignores=[]))
        exec(compile(tree, str(path), "exec"), namespace)
        parser = namespace["built_parser"]
    parser.parse_args(required)
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        parser.parse_args(required + abbreviation)
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
