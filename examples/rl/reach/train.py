"""Train the bare-arm UFACTORY reach task with PPO."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime import (
    DEFAULT_RECIPE,
    OUTPUT_ROOT,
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

from ufactory.config import load_runtime_config
from ufactory.simulation.compat import require_genesis_runtime
from ufactory.training import (
    REACH_RL_ROBOTS,
    build_reach_task_configs,
    build_sb3_train_config,
    build_train_config,
    detect_checkpoint_framework,
    load_training_config,
    load_training_recipe,
    validate_and_load_rsl_checkpoint,
    validate_checkpoint_artifacts,
    write_artifact_inventory,
    write_run_provenance,
    write_training_config,
)
from ufactory.training.runtime import prepare_log_dir

from .env import ReachEnv

EXECUTOR_ACTION_CONTRACT = "normalized_joint_position_delta"


def _checkpoint_iteration(path: Path) -> int:
    stem = path.stem
    if stem.startswith("model_") and stem[6:].isdigit():
        return int(stem[6:])
    return -1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the bare-arm UFACTORY reach task")
    parser.add_argument("--robot", default=None, choices=REACH_RL_ROBOTS)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("-e", "--exp-name", default=None)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("-B", "--num-envs", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--backend",
        choices=REACH_BACKENDS,
        default=None,
        help="Genesis backend: cpu, gpu, cuda, amdgpu, or metal (default: runtime config simulation.backend, normally gpu)",
    )
    parser.add_argument(
        "--framework",
        choices=REACH_FRAMEWORKS,
        default=None,
        help="RL framework: rsl_rl or sb3 (default: infer from --resume checkpoint, otherwise rsl_rl)",
    )
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.max_iterations is not None and args.max_iterations < 1:
        parser.error("--max-iterations must be positive")

    resume_path: Path | None = None
    if args.resume is not None:
        resume_path = require_checkpoint(args.resume)
        detected_framework = detect_checkpoint_framework(resume_path, resume_path.parent / "config.yaml")
        if args.framework is not None and args.framework != detected_framework:
            parser.error(
                f"--framework {args.framework} does not match resume checkpoint framework {detected_framework}"
            )
        framework = detected_framework
    else:
        framework = args.framework or "rsl_rl"

    if framework == "rsl_rl":
        require_rsl_runtime()
    else:
        require_sb3_runtime()

    robot = resolve_reach_robot(
        args.robot,
        None if resume_path is None else resume_path.parent / "config.yaml",
    )

    recipe = load_training_recipe(args.recipe)
    num_envs = int(args.num_envs if args.num_envs is not None else recipe["environment"]["num_envs"])
    max_iterations = int(
        args.max_iterations if args.max_iterations is not None else recipe["train"]["runner"]["max_iterations"]
    )
    runtime_config = load_runtime_config(robot, task="reach", config_path=args.runtime_config)
    backend = resolve_reach_backend(args.backend, runtime_config)
    exp_name = args.exp_name or f"{runtime_config.robot.robot_name}-reach"
    env_cfg, reward_cfg, robot_cfg = build_reach_task_configs(
        robot,
        recipe_path=args.recipe,
        runtime_config_path=args.runtime_config,
    )
    env_cfg["num_envs"] = num_envs
    performance_mode = bool(recipe["environment"].get("genesis_performance_mode", False))
    randomize_initial_episode_length = bool(recipe["environment"].get("randomize_initial_episode_length", False))
    env_cfg["genesis_performance_mode"] = performance_mode
    env_cfg["randomize_initial_episode_length"] = randomize_initial_episode_length
    if framework == "rsl_rl":
        train_cfg = build_train_config(
            args.recipe,
            experiment_name=exp_name,
            max_iterations=max_iterations,
        )
        if args.seed is not None:
            train_cfg["seed"] = int(args.seed)
        train_cfg["runner"]["resume"] = resume_path is not None
        train_cfg["runner"]["resume_path"] = None if resume_path is None else str(resume_path)
    else:
        train_cfg = build_sb3_train_config(
            args.recipe,
            experiment_name=exp_name,
            max_iterations=max_iterations,
            num_envs=num_envs,
            seed=args.seed,
        )
        train_cfg["resume"] = resume_path is not None
        train_cfg["resume_path"] = None if resume_path is None else str(resume_path)

    resume_state = None
    if resume_path is not None:
        args.resume = resume_path
        if framework == "rsl_rl":
            resume_state, resume_config, _resume_manifest = validate_and_load_rsl_checkpoint(
                args.resume,
                args.resume.parent / "config.yaml",
                map_location="cpu",
                expected_task="reach",
                expected_robot_key=runtime_config.robot.key,
                expected_runtime_env=env_cfg,
            )
        else:
            resume_config, resume_manifest = validate_checkpoint_artifacts(
                args.resume,
                args.resume.parent / "config.yaml",
                expected_task="reach",
                expected_robot_key=runtime_config.robot.key,
                expected_runtime_env=env_cfg,
                expected_framework="sb3",
            )
            resume_algo = (
                (resume_manifest.algorithm or str(resume_config["train"].get("algorithm", "PPO"))).strip().upper()
            )
            if resume_algo != str(train_cfg["algorithm"]).strip().upper():
                parser.error(
                    f"--resume checkpoint algorithm {resume_algo!r} does not match configured SB3 algorithm "
                    f"{train_cfg['algorithm']!r}; pass the matching --recipe"
                )
            if (resume_manifest.vec_normalize_file is not None) != bool(
                train_cfg["vec_normalize"].get("norm_obs", False)
            ):
                parser.error(
                    "--resume checkpoint VecNormalize setting does not match configured train.sb3.vec_normalize.norm_obs"
                )

        if int(resume_config["env"]["num_envs"]) != num_envs:
            parser.error("resume requires the original --num-envs; the checkpoint restores every environment state")

    log_dir = args.log_dir or OUTPUT_ROOT / exp_name
    prepare_log_dir(log_dir, overwrite=args.overwrite)
    write_training_config(
        log_dir / "config.yaml",
        task="reach",
        robot_key=runtime_config.robot.key,
        env=env_cfg,
        reward=reward_cfg,
        robot=robot_cfg,
        train=train_cfg,
    )
    artifact = load_training_config(log_dir / "config.yaml")
    repo_root = Path(__file__).resolve().parents[3]
    provenance_sources = [
        Path(__file__),
        Path(__file__).with_name("env.py"),
        Path(__file__).with_name("runtime.py"),
        repo_root / "pyproject.toml",
        repo_root / "uv.lock",
        args.recipe,
        repo_root / "ufactory/training/logic/__init__.py",
        repo_root / "ufactory/training/logic/common.py",
        repo_root / "ufactory/training/logic/reach.py",
        repo_root / "ufactory/training/tasks.py",
        repo_root / "ufactory/training/artifacts.py",
        repo_root / "ufactory/training/env_protocol.py",
        repo_root / "ufactory/training/wrappers.py",
        repo_root / "ufactory/training/rsl_rl.py",
        repo_root / "ufactory/training/sb3.py",
        repo_root / "ufactory/training/runner.py",
        repo_root / "ufactory/training/runtime.py",
        repo_root / "ufactory/training/reach_evaluation.py",
        repo_root / "ufactory/training/reach_config.py",
        repo_root / "ufactory/config/loader.py",
        Path(__file__).with_name("evaluate.py"),
        Path(robot_cfg["urdf_path"]),
        repo_root / "ufactory/simulation/__init__.py",
        repo_root / "ufactory/simulation/compat.py",
        repo_root / "ufactory/simulation/joint_servo.py",
        repo_root / "ufactory/simulation/physics.py",
        repo_root / "ufactory/control/dynamics_chain.py",
    ]
    provenance_sources.extend(repo_root / source for source in runtime_config.sources)
    for source in set(path.resolve() for path in provenance_sources):
        relative = source.relative_to(repo_root) if source.is_relative_to(repo_root) else Path("recipe.yaml")
        target = log_dir / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    write_run_provenance(
        log_dir / "run_provenance.json",
        training_config=artifact,
        source_paths=provenance_sources,
    )

    require_genesis_runtime(gs)
    gs.init(
        backend=reach_backend_constant(gs, backend),
        precision="32",
        logging_level="warning",
        seed=int(train_cfg["seed"]),
        performance_mode=performance_mode,
    )
    try:
        require_backend(gs, backend)
        env = ReachEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, robot_cfg=robot_cfg, show_viewer=args.vis)
        status = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": "running",
            "framework": framework,
            "algorithm": (
                str(train_cfg["algorithm"]) if framework == "sb3" else str(train_cfg["algorithm"]["class_name"])
            ),
            "backend": backend,
            "device": str(gs.device),
        }
        status_path = log_dir / "training_status.json"
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        last_iteration = 0
        try:
            if framework == "rsl_rl":
                from ufactory.training.rsl_rl import RslRlVecEnvWrapper
                from ufactory.training.runner import ArtifactOnPolicyRunner

                rsl_env = RslRlVecEnvWrapper(env)
                runner = ArtifactOnPolicyRunner(
                    rsl_env,
                    train_cfg,
                    log_dir=str(log_dir),
                    device=gs.device,
                    executor_action_contract=EXECUTOR_ACTION_CONTRACT,
                )
                runner.checkpoint_training_config = artifact
                runner.checkpoint_env = env
                if resume_state is not None:
                    print(f"Resuming full training state from {args.resume}")
                    load_iteration = runner.alg.load(resume_state, None, strict=True)
                    if load_iteration:
                        runner.current_learning_iteration = int(resume_state["iter"])
                    resume_infos = resume_state.get("infos")
                    if isinstance(resume_infos, dict) and "ufactory_env_state" in resume_infos:
                        env.load_training_state_dict(resume_infos["ufactory_env_state"])
                    runner.current_learning_iteration = int(runner.current_learning_iteration) + 1
                try:
                    runner.learn(
                        num_learning_iterations=max_iterations,
                        init_at_random_ep_len=randomize_initial_episode_length and resume_state is None,
                    )
                finally:
                    last_iteration = int(runner.current_learning_iteration)
            else:
                from stable_baselines3.common.vec_env import VecNormalize

                from ufactory.training.sb3 import (
                    ArtifactCheckpointCallback,
                    Sb3VecEnvWrapper,
                    apply_vec_normalize_stats,
                    build_sb3_model,
                    save_sb3_checkpoint,
                    sb3_train_gamma,
                    validate_and_load_sb3_checkpoint,
                )

                sb3_env = Sb3VecEnvWrapper(
                    env,
                    randomize_initial_episode_length=(randomize_initial_episode_length and resume_path is None),
                )
                vec_norm_cfg = train_cfg["vec_normalize"]
                vec_norm: VecNormalize | None = None
                if bool(vec_norm_cfg.get("norm_obs", False)):
                    vec_norm = VecNormalize(
                        sb3_env,
                        norm_obs=True,
                        norm_reward=bool(vec_norm_cfg.get("norm_reward", False)),
                        clip_obs=float(vec_norm_cfg.get("clip_obs", 10.0)),
                        gamma=sb3_train_gamma(train_cfg),
                    )
                    vec_env: Any = vec_norm
                else:
                    vec_env = sb3_env

                if resume_path is not None:
                    print(f"Resuming SB3 training state from {resume_path}")
                    model, vec_stats, _resume_cfg, _manifest = validate_and_load_sb3_checkpoint(
                        resume_path,
                        resume_path.parent / "config.yaml",
                        env=vec_env,
                        device=gs.device,
                        expected_task="reach",
                        expected_robot_key=runtime_config.robot.key,
                        expected_runtime_env=env_cfg,
                    )
                    if vec_norm is not None and vec_stats is not None:
                        apply_vec_normalize_stats(vec_norm, vec_stats)
                    model.tensorboard_log = str(log_dir)
                    prev_iter = _checkpoint_iteration(resume_path)
                    start_iteration = prev_iter + 1 if prev_iter >= 0 else 0
                else:
                    model = build_sb3_model(
                        train_cfg,
                        env=vec_env,
                        num_envs=num_envs,
                        device=gs.device,
                        tensorboard_log=str(log_dir),
                    )
                    start_iteration = 0

                callback = ArtifactCheckpointCallback(
                    log_dir=log_dir,
                    training_config=artifact,
                    executor_action_contract=EXECUTOR_ACTION_CONTRACT,
                    save_interval=int(train_cfg["save_interval"]),
                    start_iteration=start_iteration,
                    iteration_timesteps=int(num_envs) * int(train_cfg["n_steps"]),
                    vec_normalize=vec_norm,
                    algorithm=str(train_cfg["algorithm"]),
                )
                try:
                    model.learn(
                        total_timesteps=int(train_cfg["total_timesteps"]),
                        reset_num_timesteps=(resume_path is None),
                        callback=callback,
                    )
                finally:
                    last_iteration = max(start_iteration, callback.current_iteration - 1)
                save_sb3_checkpoint(
                    model,
                    log_dir / f"model_{last_iteration}.zip",
                    training_config=artifact,
                    executor_action_contract=EXECUTOR_ACTION_CONTRACT,
                    vec_normalize=vec_norm,
                    algorithm=str(train_cfg["algorithm"]),
                )
            status["stop_reason"] = "completed_iterations"
        except BaseException as exc:
            status["stop_reason"] = type(exc).__name__
            status["error"] = str(exc)
            raise
        finally:
            status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            status["last_iteration"] = last_iteration
            status_path.write_text(json.dumps(status, indent=2) + "\n")
    finally:
        gs.destroy()
    ckpt_pattern = "model_*.zip" if framework == "sb3" else "model_*.pt"
    write_artifact_inventory(
        log_dir / "artifacts.yaml",
        training_config=artifact,
        checkpoints=sorted(log_dir.glob(ckpt_pattern), key=_checkpoint_iteration),
    )
    print(f"Training artifacts written to {log_dir}")


if __name__ == "__main__":
    main()
