"""Evaluate a bare-arm UFACTORY reach checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from .runtime import (
    DEFAULT_RECIPE,
    REACH_BACKENDS,
    REACH_FRAMEWORKS,
    configure_runtime,
    reach_backend_constant,
    require_backend,
    require_checkpoint,
    require_rsl_runtime,
    require_sb3_runtime,
    resolve_reach_backend,
    resolve_reach_robot,
)

configure_runtime()

import genesis as gs
import torch

from ufactory.config import load_runtime_config
from ufactory.robots.paths import robot_urdf
from ufactory.simulation.compat import require_genesis_runtime
from ufactory.training import (
    REACH_RL_ROBOTS,
    build_reach_task_configs,
    detect_checkpoint_framework,
    validate_and_load_rsl_checkpoint,
    validate_checkpoint_artifacts,
)
from ufactory.training.reach_evaluation import evaluate_fixed_targets, sample_reach_targets, summarize_reach_reports

from .env import ReachEnv

OnPolicyRunner: Any = None


def _build_rsl_policy(env: Any, train_cfg: dict[str, Any], loaded_state: dict[str, Any], *, device: Any) -> Any:
    if OnPolicyRunner is not None:
        runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=device)
        runner.alg.load(loaded_state, None, strict=True)
        return runner.get_inference_policy(device=device)
    from rsl_rl.runners import OnPolicyRunner as _Runner

    from ufactory.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy

    runner = _Runner(RslRlVecEnvWrapper(env), train_cfg, log_dir=None, device=device)
    runner.alg.load(loaded_state, None, strict=True)
    return rsl_rl_inference_policy(runner.get_inference_policy(device=device))


def _build_sb3_policy(bundle: dict[str, Any], *, device: Any) -> Any:
    from ufactory.training.sb3 import sb3_inference_policy, validate_and_load_sb3_checkpoint

    model, vec_stats, _cfg, _manifest = validate_and_load_sb3_checkpoint(
        bundle["checkpoint"],
        bundle["checkpoint"].parent / "config.yaml",
        env=None,
        device=device,
        expected_task="reach",
        expected_robot_key=bundle["artifact"]["robot_key"],
        expected_runtime_env=bundle["expected_env"],
    )
    return sb3_inference_policy(model, device=device, vec_normalize=vec_stats, deterministic=True)


def _parse_args(argv: list[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse and validate CLI arguments for single- or multi-checkpoint Reach evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate one or more bare-arm UFACTORY reach checkpoints")
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--robot", default=None, choices=REACH_RL_ROBOTS)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("-B", "--num-envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, nargs="+", default=[17002], help="Fixed target and simulation seeds")
    parser.add_argument(
        "--framework",
        choices=REACH_FRAMEWORKS,
        default=None,
        help="RL framework: rsl_rl or sb3 (default: auto-detect from checkpoint manifest or extension)",
    )
    parser.add_argument(
        "--backend",
        choices=REACH_BACKENDS,
        default=None,
        help="Genesis backend: cpu, gpu, cuda, amdgpu, or metal (default: runtime config simulation.backend, normally gpu)",
    )
    parser.add_argument("--min-success-rate", type=float)
    parser.add_argument(
        "--summary-json",
        type=Path,
        nargs="+",
        default=None,
        help="Save summary, every episode, and artifact hashes",
    )
    parser.add_argument(
        "--quiet-episodes", action="store_true", help="Only print the summary; JSON retains every episode"
    )
    parser.add_argument(
        "--max-mean-distance-m",
        type=float,
        default=None,
        help="Exit with status 1 when the mean terminal distance exceeds this value",
    )
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.max_mean_distance_m is not None and (
        not math.isfinite(args.max_mean_distance_m) or args.max_mean_distance_m < 0.0
    ):
        parser.error("--max-mean-distance-m must be finite and non-negative")
    if args.min_success_rate is not None and not 0.0 <= args.min_success_rate <= 1.0:
        parser.error("--min-success-rate must be between 0 and 1")
    if args.summary_json is not None:
        expected_reports = len(args.checkpoint) * len(args.seed)
        if len(args.summary_json) != expected_reports:
            parser.error(
                f"--summary-json expects {expected_reports} paths "
                f"({len(args.checkpoint)} checkpoints x {len(args.seed)} seeds), got {len(args.summary_json)}"
            )
        resolved = [path.resolve() for path in args.summary_json]
        if len(set(resolved)) != len(resolved):
            parser.error("--summary-json paths must be unique")
        for summary_path in args.summary_json:
            if summary_path.exists():
                raise FileExistsError(f"evaluation report already exists: {summary_path}")
    return parser, args


def _load_checkpoint_bundles(args: argparse.Namespace, seeds: list[int]) -> tuple[str, list[dict]]:
    """Validate all requested checkpoints on CPU and verify they share one ReachEnv configuration."""
    bundles: list[dict] = []
    base_robot: str | None = None
    runtime_config = None
    expected_env = None
    backend: str | None = None

    for raw_path in args.checkpoint:
        checkpoint = require_checkpoint(raw_path)
        config_path = checkpoint.parent / "config.yaml"
        robot = resolve_reach_robot(args.robot, config_path)
        if base_robot is None:
            base_robot = robot
            runtime_config = load_runtime_config(robot, task="reach", config_path=args.runtime_config)
            backend = resolve_reach_backend(args.backend, runtime_config)
            expected_env, _reward, _robot = build_reach_task_configs(
                robot,
                recipe_path=args.recipe,
                runtime_config_path=args.runtime_config,
            )
        elif robot != base_robot:
            raise ValueError(
                f"all checkpoints in one evaluation batch must target the same robot: {base_robot} != {robot}"
            )
        assert runtime_config is not None
        framework = detect_checkpoint_framework(checkpoint, config_path)
        if args.framework is not None and args.framework != framework:
            raise ValueError(f"--framework {args.framework} does not match checkpoint {checkpoint.name} ({framework})")
        if framework == "rsl_rl":
            require_rsl_runtime()
            loaded, artifact, manifest = validate_and_load_rsl_checkpoint(
                checkpoint,
                config_path,
                map_location="cpu",
                expected_task="reach",
                expected_robot_key=runtime_config.robot.key,
                expected_runtime_env=expected_env,
            )
        else:
            require_sb3_runtime()
            loaded = None
            artifact, manifest = validate_checkpoint_artifacts(
                checkpoint,
                config_path,
                expected_task="reach",
                expected_robot_key=runtime_config.robot.key,
                expected_runtime_env=expected_env,
                expected_framework="sb3",
            )
        env_cfg = deepcopy(artifact["env"])
        reward_cfg = deepcopy(artifact["reward"])
        robot_cfg = deepcopy(artifact["robot"])
        train_cfg = deepcopy(artifact["train"])
        env_cfg["num_envs"] = int(args.num_envs)
        robot_cfg["urdf_path"] = robot_urdf(
            runtime_config.robot.key,
            runtime_config.robot.urdf,
            ft_sensor=runtime_config.robot.ft_sensor,
        )
        train_cfg["seed"] = int(seeds[0])
        if framework == "rsl_rl":
            train_cfg["runner"]["max_iterations"] = 0
            train_cfg["runner"]["resume"] = False
        bundle = {
            "checkpoint": checkpoint,
            "framework": framework,
            "loaded": loaded,
            "artifact": artifact,
            "manifest": manifest,
            "expected_env": expected_env,
            "env_cfg": env_cfg,
            "reward_cfg": reward_cfg,
            "robot_cfg": robot_cfg,
            "train_cfg": train_cfg,
            "urdf_sha256": hashlib.sha256(Path(robot_cfg["urdf_path"]).read_bytes()).hexdigest(),
        }
        if bundles:
            first = bundles[0]
            if (
                bundle["env_cfg"] != first["env_cfg"]
                or bundle["reward_cfg"] != first["reward_cfg"]
                or bundle["robot_cfg"] != first["robot_cfg"]
            ):
                raise ValueError(
                    "all checkpoints in one evaluation batch must share identical env, reward, and robot configs"
                )
        bundles.append(bundle)

    assert backend is not None
    return backend, bundles


def _write_summary_json(
    summary_path: Path,
    *,
    bundle: dict,
    targets: torch.Tensor,
    seed: int,
    backend: str,
    device: str,
    args: argparse.Namespace,
    passed: bool,
    summary: dict,
    reports: list[dict],
) -> None:
    """Write an immutable schema_version=1 evaluation report."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("x", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "schema_version": 1,
                    "framework": bundle["framework"],
                    "checkpoint": str(bundle["checkpoint"]),
                    "checkpoint_sha256": bundle["manifest"].checkpoint_sha256,
                    "config_sha256": bundle["artifact"]["config_sha256"],
                    "urdf_sha256": bundle["urdf_sha256"],
                    "target_sha256": hashlib.sha256(targets.numpy().tobytes()).hexdigest(),
                    "seed": seed,
                    "backend": backend,
                    "device": device,
                    "thresholds": {
                        "min_success_rate": args.min_success_rate,
                        "max_mean_distance_m": args.max_mean_distance_m,
                    },
                    "passed": passed,
                    "summary": summary,
                    "episodes": reports,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


def main(argv: list[str] | None = None) -> None:
    _parser, args = _parse_args(argv)
    seeds = [int(seed) for seed in args.seed]
    backend, bundles = _load_checkpoint_bundles(args, seeds)
    base_env_cfg = bundles[0]["env_cfg"]
    performance_mode = bool(base_env_cfg.get("genesis_performance_mode", False))
    targets_by_seed = {
        seed: sample_reach_targets(
            base_env_cfg["target_pos_lower"], base_env_cfg["target_pos_upper"], args.episodes, seed
        )
        for seed in dict.fromkeys(seeds)
    }

    require_genesis_runtime(gs)
    gs.init(
        backend=reach_backend_constant(gs, backend),
        precision="32",
        logging_level="warning",
        seed=seeds[0],
        performance_mode=performance_mode,
    )
    results: list[tuple[dict, int, torch.Tensor, list[dict]]] = []
    try:
        require_backend(gs, backend)
        device = str(gs.device)
        env = ReachEnv(
            env_cfg=base_env_cfg,
            reward_cfg=bundles[0]["reward_cfg"],
            robot_cfg=bundles[0]["robot_cfg"],
            show_viewer=False,
        )
        for bundle in bundles:
            if bundle["framework"] == "rsl_rl":
                policy = _build_rsl_policy(env, bundle["train_cfg"], bundle["loaded"], device=gs.device)
            else:
                policy = _build_sb3_policy(bundle, device=gs.device)
            with torch.inference_mode():
                for seed in seeds:
                    targets = targets_by_seed[seed]
                    reports = evaluate_fixed_targets(env, policy, targets)
                    results.append((bundle, seed, targets, reports))
    finally:
        gs.destroy()

    all_passed = True
    summary_paths = args.summary_json if args.summary_json is not None else [None] * len(results)
    for (bundle, seed, targets, reports), summary_path in zip(results, summary_paths, strict=True):
        summary = summarize_reach_reports(reports)
        passed = (args.min_success_rate is None or summary["success_rate"] >= args.min_success_rate) and (
            args.max_mean_distance_m is None or summary["mean_m"] <= args.max_mean_distance_m
        )
        all_passed &= passed
        if summary_path is not None:
            _write_summary_json(
                summary_path,
                bundle=bundle,
                targets=targets,
                seed=seed,
                backend=backend,
                device=device,
                args=args,
                passed=passed,
                summary=summary,
                reports=reports,
            )
        if not args.quiet_episodes:
            for report in reports:
                print(
                    f"target={report['index']:04d} success={int(report['success'])} "
                    f"distance={report['terminal_distance_m'] * 1000:.1f} mm time={report['elapsed_s']:.2f} s"
                )
        if len(results) > 1:
            print(f"checkpoint={bundle['checkpoint'].name} seed={seed}")
        print(
            f"episodes={int(summary['episodes'])} "
            f"success={summary['success_rate']:.3f} "
            f"mean={summary['mean_m'] * 1000:.1f} mm "
            f"median={summary['median_m'] * 1000:.1f} mm "
            f"p90={summary['p90_m'] * 1000:.1f} mm "
            f"p99={summary['p99_m'] * 1000:.1f} mm"
        )
    if not all_passed:
        print("Checkpoint failed the requested success rate or mean terminal distance threshold")
        sys.exit(1)


if __name__ == "__main__":
    main()
