"""Real-time paced viewer for the 5 mm reach policy.

Steps the simulation at wall-clock 1:1 with the control rate (20 ms per step),
so the interactive viewer shows continuous servo motion instead of fast-forward
hops. Closes cleanly when the viewer window is closed.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from .runtime import (
    DEFAULT_RECIPE,
    REACH_BACKENDS,
    REACH_FRAMEWORKS,
    configure_runtime,
    patch_pyglet_screen,
    reach_backend_constant,
    require_backend,
    require_checkpoint,
    require_rsl_runtime,
    require_sb3_runtime,
    resolve_reach_backend,
    resolve_reach_robot,
)

# GLX is only for the interactive command. Importing this module from tests must
# leave the headless platform alone, or later Genesis teardowns lose the context.
if __name__ == "__main__":
    configure_runtime(viewer=True)
else:
    configure_runtime()
    patch_pyglet_screen()

import genesis as gs
import torch

from ufactory.config import load_runtime_config
from ufactory.robots.paths import robot_visual_glb_urdf
from ufactory.simulation.compat import require_genesis_runtime
from ufactory.training import (
    REACH_RL_ROBOTS,
    build_reach_task_configs,
    detect_checkpoint_framework,
    validate_and_load_rsl_checkpoint,
    validate_checkpoint_artifacts,
)
from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface

from .realtime_env import RealtimeReachEnv
from .realtime_viewer import RealtimeClock, shutdown, start_viewer, warmup

OnPolicyRunner: Any = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time viewer for the 5 mm reach policy")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--robot", default=None, choices=REACH_RL_ROBOTS)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("-b", "--num-envs", type=int, default=1, help="parallel environments shown in the viewer")
    parser.add_argument("--seed", type=int, default=17002)
    parser.add_argument(
        "--framework",
        choices=REACH_FRAMEWORKS,
        default=None,
        help="RL framework: rsl_rl or sb3 (default: auto-detect from checkpoint)",
    )
    parser.add_argument(
        "--backend",
        choices=REACH_BACKENDS,
        default=None,
        help="Genesis backend: cpu, gpu, cuda, amdgpu, or metal (default: runtime config simulation.backend, normally gpu)",
    )
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")

    checkpoint = require_checkpoint(args.checkpoint)
    config_path = checkpoint.parent / "config.yaml"
    framework = detect_checkpoint_framework(checkpoint, config_path)
    if args.framework is not None and args.framework != framework:
        parser.error(f"--framework {args.framework} does not match checkpoint framework {framework}")
    if framework == "rsl_rl":
        require_rsl_runtime()
    else:
        require_sb3_runtime()
    robot = resolve_reach_robot(args.robot, config_path)
    runtime_config = load_runtime_config(robot, task="reach", config_path=args.runtime_config)
    backend = resolve_reach_backend(args.backend, runtime_config)
    expected_env, _reward, robot_cfg = build_reach_task_configs(
        robot, recipe_path=args.recipe, runtime_config_path=args.runtime_config
    )
    if framework == "rsl_rl":
        _loaded, artifact, _manifest = validate_and_load_rsl_checkpoint(
            checkpoint,
            config_path,
            map_location="cpu",
            expected_task="reach",
            expected_robot_key=runtime_config.robot.key,
            expected_runtime_env=expected_env,
        )
    else:
        _loaded = None
        artifact, _manifest = validate_checkpoint_artifacts(
            checkpoint,
            config_path,
            expected_task="reach",
            expected_robot_key=runtime_config.robot.key,
            expected_runtime_env=expected_env,
            expected_framework="sb3",
        )
    env_cfg = dict(artifact["env"])
    env_cfg["num_envs"] = args.num_envs
    robot_cfg["urdf_path"] = robot_visual_glb_urdf(runtime_config.robot.key, ft_sensor=runtime_config.robot.ft_sensor)

    require_genesis_runtime(gs)
    completed = 0
    successes = 0
    env = None
    try:
        with glb_pbr_surfaces():
            print("Preparing GLB simulation and policy; the window opens when the scene is ready.", flush=True)
            gs.init(
                backend=reach_backend_constant(gs, backend),
                precision="32",
                logging_level="warning",
                seed=args.seed,
                performance_mode=bool(env_cfg.get("genesis_performance_mode", False)),
            )
            require_backend(gs, backend)
            env = RealtimeReachEnv(
                env_cfg=env_cfg,
                reward_cfg=dict(artifact["reward"]),
                robot_cfg=robot_cfg,
                robot_surface=glb_view_surface(),
            )
            if framework == "rsl_rl":
                train_cfg = copy.deepcopy(artifact["train"])
                train_cfg["runner"]["max_iterations"] = 0
                train_cfg["runner"]["resume"] = False
                if OnPolicyRunner is not None:
                    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=gs.device)
                    runner.alg.load(_loaded, None, strict=True)
                    policy = runner.get_inference_policy(device=gs.device)
                else:
                    from rsl_rl.runners import OnPolicyRunner as _Runner

                    from ufactory.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy

                    runner = _Runner(RslRlVecEnvWrapper(env), train_cfg, log_dir=None, device=gs.device)
                    runner.alg.load(_loaded, None, strict=True)
                    policy = rsl_rl_inference_policy(runner.get_inference_policy(device=gs.device))
            else:
                from ufactory.training.sb3 import sb3_inference_policy, validate_and_load_sb3_checkpoint

                model, vec_stats, _cfg, _manifest = validate_and_load_sb3_checkpoint(
                    checkpoint,
                    config_path,
                    env=None,
                    device=gs.device,
                    expected_task="reach",
                    expected_robot_key=runtime_config.robot.key,
                    expected_runtime_env=expected_env,
                )
                policy = sb3_inference_policy(model, device=gs.device, vec_normalize=vec_stats, deterministic=True)

            env.reset()
            warmup(env, policy)
            observation = env.get_observations()
            viewer = start_viewer(env)
            clock = RealtimeClock(env.ctrl_dt)
            print(
                f"real-time GLB viewer: environments={args.num_envs}; close the window (or Ctrl+C) to stop", flush=True
            )
            with torch.inference_mode():
                while viewer.is_alive():
                    observation, _reward, terminated, truncated, infos = env.step(policy(observation))
                    dones = terminated | truncated
                    viewer.update(auto_refresh=True)
                    if bool(dones.any()):
                        successes += int(infos["reach_done_success"].sum())
                        for env_idx, distance, ok in zip(
                            infos["reach_done_envs_idx"].tolist(),
                            infos["reach_done_distance_m"].tolist(),
                            infos["reach_done_success"].tolist(),
                            strict=True,
                        ):
                            completed += 1
                            print(
                                f"episode {completed:4d} env={env_idx} success={int(ok)} distance={distance * 1000:.2f} mm",
                                flush=True,
                            )
                    clock.wait()
    except KeyboardInterrupt:
        pass
    finally:
        shutdown(env)
        print(f"total episodes={completed} success_rate={successes / max(1, completed):.3f}", flush=True)


if __name__ == "__main__":
    main()
