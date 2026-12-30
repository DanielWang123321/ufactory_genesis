from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.training import (
    ArtifactError,
    load_training_config,
    validate_and_load_rsl_checkpoint,
    validate_checkpoint_artifacts,
    write_checkpoint_index,
    write_checkpoint_meta,
    write_run_metadata,
    write_training_config,
)


def test_safe_checkpoint_meta_and_weights_only_compatible(tmp_path: Path):
    torch = pytest.importorskip("torch")
    config_path = tmp_path / "config.yaml"
    write_training_config(
        config_path,
        task="pick_place",
        robot_key="xarm6_1305",
        env={"physics_profile": G2_PHYSICS_PROFILE, "num_obs": 18, "num_actions": 6},
        reward={},
        robot={"joint_names": [f"joint{i}" for i in range(1, 7)]},
        train={"policy": {}},
    )
    checkpoint = tmp_path / "model_0.pt"
    torch.save({"model_state_dict": {"weight": torch.ones(2)}, "iter": 0}, checkpoint)
    artifact = load_training_config(config_path)
    write_checkpoint_meta(
        checkpoint,
        training_config=artifact,
        executor_action_contract="servo_j",
    )
    validated, meta = validate_checkpoint_artifacts(
        checkpoint, config_path, expected_task="pick_place", expected_robot_key="xarm6_1305"
    )
    assert validated["task"] == meta.task == "pick_place"
    loaded = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert loaded["iter"] == 0


def test_checkpoint_with_conflicting_runtime_body_is_rejected(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    saved_env = {
        "physics_profile": G2_PHYSICS_PROFILE,
        "num_obs": 35,
        "num_actions": 4,
        "workspace_upper": [0.65, 0.35, 0.45],
    }
    write_training_config(
        config_path,
        task="pick_place",
        robot_key="xarm6_1305",
        env=saved_env,
        reward={},
        robot={"joint_names": [f"joint{i}" for i in range(1, 7)]},
        train={},
    )
    checkpoint = tmp_path / "model_0.pt"
    checkpoint.write_bytes(b"checkpoint integrity fixture")
    artifact = load_training_config(config_path)
    write_checkpoint_meta(checkpoint, training_config=artifact, executor_action_contract="cartesian_delta")

    expected_env = dict(saved_env)
    expected_env["workspace_upper"] = [0.60, 0.35, 0.45]
    with pytest.raises(ArtifactError, match=r"runtime config body .*workspace_upper"):
        validate_checkpoint_artifacts(
            checkpoint,
            config_path,
            expected_runtime_env=expected_env,
        )


@pytest.mark.parametrize("saved_profile", [None, "legacy_profile"])
def test_checkpoint_generic_contract_keys_action_and_task_validator(
    tmp_path: Path,
    monkeypatch,
    saved_profile: str | None,
) -> None:
    torch = pytest.importorskip("torch")
    config_path = tmp_path / "config.yaml"
    saved_env: dict[str, object] = {
        "num_obs": 48,
        "num_actions": 4,
        "substeps": 32,
        "extra_ignored": "a",
    }
    if saved_profile is not None:
        saved_env["physics_profile"] = saved_profile
    write_training_config(
        config_path,
        task="custom_task",
        robot_key="xarm6_1305",
        env=saved_env,
        reward={},
        robot={},
        train={},
    )
    checkpoint = tmp_path / "model_0.pt"
    torch.save({"actor_state_dict": {}, "critic_state_dict": {}, "iter": 0}, checkpoint)
    artifact = load_training_config(config_path)
    write_checkpoint_meta(
        checkpoint,
        training_config=artifact,
        executor_action_contract="cartesian_delta_v1",
    )

    expected_env = {**saved_env, "physics_profile": G2_PHYSICS_PROFILE, "extra_ignored": "b"}
    with pytest.raises(ArtifactError, match="runtime config body.*physics_profile"):
        validate_checkpoint_artifacts(
            checkpoint,
            config_path,
            expected_runtime_env=expected_env,
            runtime_env_keys=("num_obs", "physics_profile"),
        )

    with pytest.raises(ArtifactError, match="executor action contract"):
        validate_checkpoint_artifacts(
            checkpoint,
            config_path,
            expected_action_contract="other_contract",
        )

    called = False

    def forbidden_load(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("torch.load must not run when task_validator fails")

    def reject_task(cfg, meta):
        raise ArtifactError(f"task rejected for {meta.task}: {cfg['env'].get('physics_profile')}")

    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(ArtifactError, match="task rejected for custom_task"):
        validate_and_load_rsl_checkpoint(
            checkpoint,
            config_path,
            expected_task="custom_task",
            expected_action_contract="cartesian_delta_v1",
            task_validator=reject_task,
        )
    assert called is False


def test_checkpoint_index_contains_resolved_config_and_entries(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    write_training_config(
        config_path,
        task="pick_place",
        robot_key="xarm6_1305",
        env={
            "physics_profile": G2_PHYSICS_PROFILE,
            "num_obs": 18,
            "num_actions": 6,
        },
        reward={"keypoints": 1.0},
        robot={"joint_names": [f"joint{i}" for i in range(1, 7)]},
        train={"seed": 1},
    )
    checkpoint = tmp_path / "model_0.pt"
    checkpoint.write_bytes(b"checkpoint integrity fixture")
    artifact = load_training_config(config_path)
    output = write_checkpoint_index(
        tmp_path / "evaluation_artifacts.yaml",
        training_config=artifact,
        checkpoints=[checkpoint],
        selected_checkpoint=checkpoint,
    )

    ckpt_index = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert ckpt_index["format_version"] == 1
    assert ckpt_index["training_config"] == artifact
    assert ckpt_index["selected_checkpoint"] == "model_0.pt"
    assert ckpt_index["checkpoints"][0] == {
        "file": "model_0.pt",
        "meta_file": "model_0.checkpoint_meta.json",
    }


def test_run_metadata_records_packages_and_sources(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text("# metadata input\n", encoding="utf-8")
    output = write_run_metadata(
        tmp_path / "run_metadata.json",
        training_config={"task": "reach", "robot_key": "xarm6_1305", "env": {"substeps": 32}},
        source_paths=[source],
    )

    meta = json.loads(output.read_text(encoding="utf-8"))
    assert "quadrants" in meta["packages"]
    assert meta["sources"] == [str(source.resolve())]
    assert meta["task"] == "reach"
    assert meta["robot_key"] == "xarm6_1305"


def test_legacy_config_and_checkpoint_meta_ignore_extra_sha256_fields(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "task": "pick_place",
                "robot_key": "xarm6_1305",
                "env": {"num_obs": 18, "num_actions": 4},
                "reward": {},
                "robot": {"dof": 6},
                "train": {},
                "config_sha256": "0" * 64,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    ckpt = tmp_path / "model_0.pt"
    ckpt.write_bytes(b"legacy checkpoint")
    meta_path = tmp_path / "model_0.checkpoint_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "task": "pick_place",
                "robot_key": "xarm6_1305",
                "dof": 6,
                "observation_dim": 18,
                "action_dim": 4,
                "executor_action_contract": "cartesian_delta",
                "code_version": "abc123",
                "checkpoint_file": "model_0.pt",
                "config_sha256": "0" * 64,
                "checkpoint_sha256": "1" * 64,
                "vec_normalize_sha256": "2" * 64,
            }
        ),
        encoding="utf-8",
    )
    validated_cfg, meta = validate_checkpoint_artifacts(
        ckpt, cfg_path, expected_task="pick_place", expected_robot_key="xarm6_1305"
    )
    assert validated_cfg["format_version"] == 1
    assert "config_sha256" not in validated_cfg
    assert meta.format_version == 1
    assert meta.task == "pick_place"


def test_validated_rsl_loader_uses_weights_only_mode(tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    config_path = tmp_path / "config.yaml"
    write_training_config(
        config_path,
        task="pick_place",
        robot_key="xarm6_1305",
        env={"physics_profile": G2_PHYSICS_PROFILE, "num_obs": 44, "num_actions": 4},
        reward={},
        robot={},
        train={},
    )
    checkpoint = tmp_path / "model_0.pt"
    payload = {
        "actor_state_dict": {"weight": torch.ones(2)},
        "critic_state_dict": {"weight": torch.ones(2)},
        "iter": 0,
    }
    torch.save(payload, checkpoint)
    artifact = load_training_config(config_path)
    write_checkpoint_meta(
        checkpoint,
        training_config=artifact,
        executor_action_contract="cartesian_delta",
    )
    real_load = torch.load
    calls = []

    def recording_load(*args, **kwargs):
        calls.append(kwargs.copy())
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", recording_load)
    loaded, validated, meta = validate_and_load_rsl_checkpoint(
        checkpoint,
        config_path,
        map_location="cpu",
        expected_task="pick_place",
    )

    assert loaded["iter"] == 0
    assert validated["task"] == meta.task == "pick_place"
    assert calls == [{"map_location": "cpu", "weights_only": True}]


def test_validated_rsl_loader_rejects_config_before_deserialization(
    tmp_path: Path,
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    config_path = tmp_path / "config.yaml"
    write_training_config(
        config_path,
        task="pick_place",
        robot_key="xarm6_1305",
        env={"physics_profile": G2_PHYSICS_PROFILE, "num_obs": 44, "num_actions": 4},
        reward={},
        robot={},
        train={},
    )
    checkpoint = tmp_path / "model_0.pt"
    torch.save(
        {"actor_state_dict": {}, "critic_state_dict": {}, "iter": 0},
        checkpoint,
    )
    artifact = load_training_config(config_path)
    write_checkpoint_meta(
        checkpoint,
        training_config=artifact,
        executor_action_contract="cartesian_delta",
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("num_obs: 44", "num_obs: 45"),
        encoding="utf-8",
    )
    called = False

    def forbidden_load(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("torch.load must not run before artifact validation")

    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(ArtifactError, match="observation/action dimensions"):
        validate_and_load_rsl_checkpoint(checkpoint, config_path)
    assert called is False


@pytest.mark.parametrize("action_dim", [4, 7])
def test_checkpoint_meta_separates_robot_dof_from_action_dim(tmp_path: Path, action_dim: int) -> None:
    config_path = tmp_path / f"config_{action_dim}.yaml"
    write_training_config(
        config_path,
        task="push_box",
        robot_key="xarm6_1305",
        env={"num_obs": 32, "num_actions": action_dim},
        reward={},
        robot={"joint_names": [f"joint{i}" for i in range(1, 7)]},
        train={},
    )
    checkpoint = tmp_path / f"model_{action_dim}.pt"
    checkpoint.write_bytes(b"checkpoint fixture")
    artifact = load_training_config(config_path)
    meta_path = write_checkpoint_meta(
        checkpoint,
        training_config=artifact,
        executor_action_contract="cartesian_delta",
    )
    _cfg, meta = validate_checkpoint_artifacts(checkpoint, config_path)
    assert meta.dof == 6
    assert meta.action_dim == action_dim

    # Tampering metadata dof to action_dim (when action_dim != 6) must fail validation.
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["dof"] = action_dim
    meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ArtifactError, match="robot dof"):
        validate_checkpoint_artifacts(checkpoint, config_path)


def test_checkpoint_meta_rejects_inconsistent_or_missing_robot_dof(tmp_path: Path) -> None:
    # Conflicting robot.dof vs len(robot.joint_names)
    bad_conflict = tmp_path / "conflict.yaml"
    write_training_config(
        bad_conflict,
        task="custom",
        robot_key="xarm6_1305",
        env={"num_obs": 12, "num_actions": 4},
        reward={},
        robot={"dof": 7, "joint_names": [f"joint{i}" for i in range(1, 7)]},
        train={},
    )
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"ckpt")
    with pytest.raises(ArtifactError, match="does not match len"):
        write_checkpoint_meta(ckpt, training_config=load_training_config(bad_conflict), executor_action_contract="a")

    # Unknown robot_key with no robot.dof or robot.joint_names cannot silently fall back to num_actions.
    bad_missing = tmp_path / "missing.yaml"
    write_training_config(
        bad_missing,
        task="custom",
        robot_key="unknown_custom_arm",
        env={"num_obs": 12, "num_actions": 4},
        reward={},
        robot={},
        train={},
    )
    with pytest.raises(ArtifactError, match="cannot determine robot physical dof"):
        write_checkpoint_meta(ckpt, training_config=load_training_config(bad_missing), executor_action_contract="a")
