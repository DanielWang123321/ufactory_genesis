"""Strict YAML configuration and integrity manifests for RL checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from ufactory.robots.registry import get_robot_profile
from ufactory.training.env_protocol import SUPPORTED_FRAMEWORKS, normalize_framework_name


class ArtifactError(ValueError):
    pass


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise ArtifactError(f"training configuration contains unsupported type: {type(value).__name__}")


def _finite(value: Any, path: str = "config") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ArtifactError(f"{path} must be finite")


def _canonical_sha256(data: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_env_contract(
    env: Mapping[str, Any],
    *,
    keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return the normalized runtime environment contract mapping."""

    if keys is not None:
        return {str(key): _plain(env.get(key)) for key in keys}
    return {str(key): _plain(env[key]) for key in sorted(env)}


def _git_provenance(cwd: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=cwd,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain=v1", "--untracked-files=all")
    diff = run("diff", "--binary", "HEAD")
    return {
        "commit": None if commit is None else commit.strip(),
        "dirty": None if status is None else bool(status.strip()),
        "status_sha256": None if status is None else hashlib.sha256(status.encode()).hexdigest(),
        "diff_sha256": None if diff is None else hashlib.sha256(diff.encode()).hexdigest(),
    }


def write_run_provenance(
    path: str | Path,
    *,
    training_config: Mapping[str, Any],
    source_paths: list[str | Path],
    runtime_env_keys: Sequence[str] | None = None,
) -> Path:
    """Write machine, dependency, Git, config and source hashes."""

    target = Path(path)
    resolved_sources: list[dict[str, str]] = []
    for source_path in source_paths:
        source = Path(source_path).resolve()
        if not source.is_file():
            raise ArtifactError(f"provenance source does not exist: {source}")
        resolved_sources.append({"path": str(source), "sha256": _file_sha256(source)})

    package_versions: dict[str, str | None] = {}
    for name in (
        "genesis-world",
        "quadrants",
        "rsl-rl-lib",
        "stable-baselines3",
        "gymnasium",
        "torch",
        "tensordict",
        "numpy",
        "pyyaml",
    ):
        try:
            package_versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            package_versions[name] = None

    gpu_query = None
    try:
        gpu_query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass

    body = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "packages": package_versions,
        "gpu": gpu_query,
        "git": _git_provenance(Path.cwd()),
        "training_config_sha256": str(training_config["config_sha256"]),
        "runtime_env_contract_sha256": _canonical_sha256(
            runtime_env_contract(training_config["env"], keys=runtime_env_keys)
        ),
        "sources": resolved_sources,
    }
    target.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def write_training_config(
    path: str | Path,
    *,
    task: str,
    robot_key: str,
    env: Mapping[str, Any],
    reward: Mapping[str, Any],
    robot: Mapping[str, Any],
    train: Mapping[str, Any],
) -> str:
    target = Path(path)
    body = {
        "format_version": 1,
        "task": str(task),
        "robot_key": str(robot_key),
        "env": _plain(env),
        "reward": _plain(reward),
        "robot": _plain(robot),
        "train": _plain(train),
    }
    _finite(body)
    body["config_sha256"] = _canonical_sha256(body)
    target.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return str(body["config_sha256"])


def load_training_config(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ArtifactError(f"cannot read training config {source}: {exc}") from exc
    required = {"format_version", "task", "robot_key", "env", "reward", "robot", "train", "config_sha256"}
    if not isinstance(data, dict) or set(data) != required:
        raise ArtifactError(f"training config fields must be exactly {sorted(required)}")
    if data["format_version"] != 1:
        raise ArtifactError("unsupported training config format version")
    _finite(data)
    claimed = str(data.pop("config_sha256"))
    actual = _canonical_sha256(data)
    data["config_sha256"] = claimed
    if claimed != actual:
        raise ArtifactError("training config hash mismatch")
    for section in ("env", "reward", "robot", "train"):
        if not isinstance(data[section], dict):
            raise ArtifactError(f"training config {section} must be a mapping")
    return data


@dataclass(frozen=True)
class CheckpointManifest:
    format_version: int
    task: str
    robot_key: str
    dof: int
    observation_dim: int
    action_dim: int
    executor_action_contract: str
    config_sha256: str
    checkpoint_sha256: str
    code_version: str
    checkpoint_file: str
    framework: str = "rsl_rl"
    algorithm: str | None = None
    vec_normalize_file: str | None = None
    vec_normalize_sha256: str | None = None


_REQUIRED_MANIFEST_FIELDS = frozenset(
    {
        "format_version",
        "task",
        "robot_key",
        "dof",
        "observation_dim",
        "action_dim",
        "executor_action_contract",
        "config_sha256",
        "checkpoint_sha256",
        "code_version",
        "checkpoint_file",
    }
)
_OPTIONAL_MANIFEST_FIELDS = frozenset(
    {
        "framework",
        "algorithm",
        "vec_normalize_file",
        "vec_normalize_sha256",
    }
)


def _code_version() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _resolve_robot_dof(training_config: Mapping[str, Any]) -> int:
    """Resolve physical robot DOF independently from policy ``num_actions``."""

    robot = training_config["robot"]
    raw_dof = robot.get("dof")
    raw_joints = robot.get("joint_names")
    explicit_dof: int | None = None
    if raw_dof is not None:
        if isinstance(raw_dof, bool) or not isinstance(raw_dof, int) or raw_dof < 1:
            raise ArtifactError(f"training config robot.dof must be a positive integer, got {raw_dof!r}")
        explicit_dof = int(raw_dof)
    joints_dof: int | None = None
    if raw_joints is not None:
        if not isinstance(raw_joints, list | tuple) or not all(
            isinstance(name, str) and name.strip() for name in raw_joints
        ):
            raise ArtifactError("training config robot.joint_names must be a sequence of non-empty strings")
        if len(raw_joints) > 0:
            joints_dof = len(raw_joints)
    if explicit_dof is not None and joints_dof is not None and explicit_dof != joints_dof:
        raise ArtifactError(
            f"training config robot.dof ({explicit_dof}) does not match len(robot.joint_names) ({joints_dof})"
        )
    if explicit_dof is not None:
        return explicit_dof
    if joints_dof is not None:
        return joints_dof
    robot_key = str(training_config.get("robot_key", "")).strip()
    if robot_key:
        try:
            return int(get_robot_profile(robot_key).dof)
        except KeyError:
            pass
    raise ArtifactError(
        "cannot determine robot physical dof: provide robot.dof, non-empty robot.joint_names, or a known robot_key"
    )


def write_checkpoint_manifest(
    checkpoint_path: str | Path,
    *,
    training_config: Mapping[str, Any],
    executor_action_contract: str,
    output_path: str | Path | None = None,
    framework: str = "rsl_rl",
    algorithm: str | None = None,
    vec_normalize_path: str | Path | None = None,
) -> Path:
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise ArtifactError(f"checkpoint does not exist: {checkpoint}")
    selected_framework = normalize_framework_name(framework)
    vec_norm_file: str | None = None
    vec_norm_sha: str | None = None
    if vec_normalize_path is not None:
        vec_norm = Path(vec_normalize_path)
        if not vec_norm.is_file():
            raise ArtifactError(f"VecNormalize statistics file does not exist: {vec_norm}")
        if vec_norm.parent.resolve() != checkpoint.parent.resolve():
            raise ArtifactError("VecNormalize statistics file must reside beside the checkpoint")
        vec_norm_file = vec_norm.name
        vec_norm_sha = _file_sha256(vec_norm)

    env = training_config["env"]
    manifest = CheckpointManifest(
        format_version=1,
        task=str(training_config["task"]),
        robot_key=str(training_config["robot_key"]),
        dof=_resolve_robot_dof(training_config),
        observation_dim=int(env["num_obs"]),
        action_dim=int(env["num_actions"]),
        executor_action_contract=str(executor_action_contract),
        config_sha256=str(training_config["config_sha256"]),
        checkpoint_sha256=_file_sha256(checkpoint),
        code_version=_code_version(),
        checkpoint_file=checkpoint.name,
        framework=selected_framework,
        algorithm=None if algorithm is None else str(algorithm),
        vec_normalize_file=vec_norm_file,
        vec_normalize_sha256=vec_norm_sha,
    )
    payload = asdict(manifest)
    if selected_framework == "rsl_rl" and algorithm is None and vec_norm_file is None:
        for key in _OPTIONAL_MANIFEST_FIELDS:
            payload.pop(key, None)
    else:
        for key in ("algorithm", "vec_normalize_file", "vec_normalize_sha256"):
            if payload[key] is None:
                payload.pop(key, None)
    target = Path(output_path) if output_path is not None else checkpoint.with_suffix(".checkpoint_manifest.json")
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def write_artifact_inventory(
    path: str | Path,
    *,
    training_config: Mapping[str, Any],
    checkpoints: list[Path],
    selected_checkpoint: Path | None = None,
) -> Path:
    """Write the complete resolved config and deterministic checkpoint inventory."""

    body = {
        "format_version": 1,
        "training_config": _plain(training_config),
        "checkpoints": [
            {
                "file": checkpoint.name,
                "sha256": _file_sha256(checkpoint),
                "manifest": checkpoint.with_suffix(".checkpoint_manifest.json").name,
            }
            for checkpoint in checkpoints
        ],
        "selected_checkpoint": None if selected_checkpoint is None else selected_checkpoint.name,
    }
    _finite(body)
    target = Path(path)
    target.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return target


def load_checkpoint_manifest(path: str | Path) -> CheckpointManifest:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"cannot read checkpoint manifest {source}: {exc}") from exc
    allowed = _REQUIRED_MANIFEST_FIELDS | _OPTIONAL_MANIFEST_FIELDS
    if not isinstance(data, dict) or not _REQUIRED_MANIFEST_FIELDS.issubset(data) or not set(data).issubset(allowed):
        raise ArtifactError(
            f"checkpoint manifest missing required or containing unknown fields: {sorted(data) if isinstance(data, dict) else type(data).__name__}"
        )
    manifest = CheckpointManifest(**data)
    if manifest.format_version != 1 or len(manifest.checkpoint_sha256) != 64:
        raise ArtifactError("invalid checkpoint manifest format or hash")
    if manifest.framework not in SUPPORTED_FRAMEWORKS:
        raise ArtifactError(f"unsupported framework in checkpoint manifest: {manifest.framework!r}")
    if (manifest.vec_normalize_file is None) != (manifest.vec_normalize_sha256 is None):
        raise ArtifactError("checkpoint manifest vec_normalize_file and vec_normalize_sha256 must appear together")
    if manifest.vec_normalize_file is not None:
        assert manifest.vec_normalize_sha256 is not None
        if (
            Path(manifest.vec_normalize_file).name != manifest.vec_normalize_file
            or len(manifest.vec_normalize_sha256) != 64
        ):
            raise ArtifactError("invalid VecNormalize manifest reference or hash")
    return manifest


def detect_checkpoint_framework(
    checkpoint_path: str | Path,
    config_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> str:
    """Detect whether a checkpoint belongs to ``rsl_rl`` or ``sb3``."""

    checkpoint = Path(checkpoint_path)
    manifest = Path(manifest_path) if manifest_path is not None else checkpoint.with_suffix(".checkpoint_manifest.json")
    if manifest.is_file():
        return load_checkpoint_manifest(manifest).framework
    resolved_config = Path(config_path) if config_path is not None else checkpoint.parent / "config.yaml"
    if resolved_config.is_file():
        try:
            raw_cfg = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            raw_cfg = None
        if isinstance(raw_cfg, Mapping) and isinstance(raw_cfg.get("train"), Mapping):
            raw_fw = raw_cfg["train"].get("framework")
            if isinstance(raw_fw, str):
                return normalize_framework_name(raw_fw)
    suffix = checkpoint.suffix.lower()
    if suffix == ".zip":
        return "sb3"
    if suffix == ".pt":
        return "rsl_rl"
    raise ArtifactError(f"cannot determine RL framework for checkpoint {checkpoint}")


def validate_checkpoint_artifacts(
    checkpoint_path: str | Path,
    config_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    expected_task: str | None = None,
    expected_robot_key: str | None = None,
    expected_runtime_config_sha256: str | None = None,
    expected_runtime_env: Mapping[str, Any] | None = None,
    expected_framework: str | None = None,
    expected_action_contract: str | None = None,
    runtime_env_keys: Sequence[str] | None = None,
    task_validator: Callable[[Mapping[str, Any], CheckpointManifest], None] | None = None,
) -> tuple[dict[str, Any], CheckpointManifest]:
    checkpoint = Path(checkpoint_path)
    config = load_training_config(config_path)
    path = Path(manifest_path) if manifest_path else checkpoint.with_suffix(".checkpoint_manifest.json")
    manifest = load_checkpoint_manifest(path)
    failures: list[str] = []
    if _file_sha256(checkpoint) != manifest.checkpoint_sha256:
        failures.append("checkpoint hash")
    if config["config_sha256"] != manifest.config_sha256:
        failures.append("config hash")
    if manifest.checkpoint_file != checkpoint.name:
        failures.append("checkpoint filename")
    if expected_framework is not None and manifest.framework != normalize_framework_name(expected_framework):
        failures.append("framework")
    if expected_action_contract is not None and manifest.executor_action_contract != str(expected_action_contract):
        failures.append("executor action contract")
    if manifest.vec_normalize_file is not None:
        vec_path = checkpoint.parent / manifest.vec_normalize_file
        if not vec_path.is_file():
            failures.append("vec_normalize file")
        elif _file_sha256(vec_path) != manifest.vec_normalize_sha256:
            failures.append("vec_normalize hash")
    if expected_task is not None and manifest.task != expected_task:
        failures.append("task")
    if expected_robot_key is not None and manifest.robot_key != expected_robot_key:
        failures.append("robot")
    env = config["env"]
    if failures:
        raise ArtifactError(f"checkpoint artifact mismatch: {', '.join(failures)}")
    if task_validator is not None:
        task_validator(config, manifest)
    if expected_runtime_config_sha256 is not None and env.get("runtime_config_sha256") != str(
        expected_runtime_config_sha256
    ):
        failures.append("runtime config hash")
    if expected_runtime_env is not None:
        keys = tuple(runtime_env_keys) if runtime_env_keys is not None else tuple(sorted(expected_runtime_env))
        saved_contract = runtime_env_contract(env, keys=keys)
        expected_contract = runtime_env_contract(expected_runtime_env, keys=keys)
        mismatched_keys = [key for key in keys if saved_contract.get(key) != expected_contract.get(key)]
        if mismatched_keys:
            failures.append(f"runtime config body ({', '.join(mismatched_keys)})")
    if int(env["num_obs"]) != manifest.observation_dim or int(env["num_actions"]) != manifest.action_dim:
        failures.append("observation/action dimensions")
    expected_dof = _resolve_robot_dof(config)
    if manifest.dof != expected_dof:
        failures.append("robot dof")
    if failures:
        raise ArtifactError(f"checkpoint artifact mismatch: {', '.join(failures)}")
    return config, manifest


def validate_and_load_rsl_checkpoint(
    checkpoint_path: str | Path,
    config_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    map_location: Any = "cpu",
    expected_task: str | None = None,
    expected_robot_key: str | None = None,
    expected_runtime_config_sha256: str | None = None,
    expected_runtime_env: Mapping[str, Any] | None = None,
    expected_action_contract: str | None = None,
    runtime_env_keys: Sequence[str] | None = None,
    task_validator: Callable[[Mapping[str, Any], CheckpointManifest], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], CheckpointManifest]:
    """Validate a complete artifact bundle before safely loading RSL-RL weights.

    PyTorch's ``weights_only`` loader rejects arbitrary pickle globals.  Integrity
    validation deliberately happens first so a public entry point never asks
    PyTorch to deserialize an unverified checkpoint.
    """

    config, manifest = validate_checkpoint_artifacts(
        checkpoint_path,
        config_path,
        manifest_path,
        expected_task=expected_task,
        expected_robot_key=expected_robot_key,
        expected_runtime_config_sha256=expected_runtime_config_sha256,
        expected_runtime_env=expected_runtime_env,
        expected_framework="rsl_rl",
        expected_action_contract=expected_action_contract,
        runtime_env_keys=runtime_env_keys,
        task_validator=task_validator,
    )

    # Keep torch optional for configuration-only users and lightweight CI
    # collection.  It is required only when weights are actually requested.
    import torch

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise ArtifactError("RSL-RL checkpoint payload must be a mapping")
    required = {"actor_state_dict", "critic_state_dict"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ArtifactError(f"RSL-RL checkpoint is missing fields: {missing}")
    return checkpoint, config, manifest
