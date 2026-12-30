# ufactory_genesis

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![PyPI](https://img.shields.io/pypi/v/ufactory-genesis.svg)](https://pypi.org/project/ufactory-genesis/) ![Genesis](https://img.shields.io/badge/genesis-%3E%3D1.5.1%20(1.7.0)-lightgrey) ![CI](https://github.com/xArm-Developer/ufactory_genesis/actions/workflows/ci.yml/badge.svg)

UFACTORY robot models, Genesis physics simulation, and task-agnostic reinforcement learning utilities.

[中文](https://github.com/xArm-Developer/ufactory_genesis/blob/main/README_zh.md) | [Installation](#installation) | [Simulation](#simulation) | [Reinforcement learning](#reinforcement-learning)

## Installation

Install directly from [PyPI](https://pypi.org/project/ufactory-genesis/):

```bash
# 1. Pre-install PyTorch >= 2.8 matching your platform (Python 3.14 >= 2.9; Apple Metal >= 2.12)
pip install "torch>=2.8"

# 2. Pure simulation (default: includes Genesis simulation, MuJoCo trajectory collision checks/dynamics reference, and assets; Linux / macOS / Windows)
pip install ufactory-genesis

# Optional: simulation + real-robot control / sdk-sim
pip install "ufactory-genesis[real]"

# Optional: task-agnostic RL framework & adapters (ufactory.training; rsl-rl-lib>=5.5.0,<7, SB3)
pip install "ufactory-genesis[rl]"
```

For `examples/` scripts, source-only assets, or contributor development, clone the repo and run `pip install -e .` (contributor test tools are in `[dev]`). See the [examples guide](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md) for CUDA/CPU PyTorch indices and [pyproject.toml](https://github.com/xArm-Developer/ufactory_genesis/blob/main/pyproject.toml) for full dependency and extra details.

## Simulation

[![Packaging simulation demo](https://i.ytimg.com/vi/Dib244y-zUY/maxresdefault.jpg)](https://youtu.be/Dib244y-zUY)

Supports xArm5, xArm6, xArm7, UF850 and Lite6. See the [robot and gripper combinations](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#supported-robots-and-end-effectors).

- [Robot and gripper visualization](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#visualization): GLB models, movable fingers and gripper opening/closing demos.
- [Kinematics and contact simulation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#kinematics--dynamics-simulation): URDF, FK and physics checks; [FK/IK verification](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot) against a controller.
- [Wrist cameras and optical alignment](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#supported-robots-and-end-effectors): sensor-origin URDF frames, pure-CPU distortion/rectification (`ufactory.cameras`), Genesis wrist-camera adapters (`ufactory.simulation.cameras`), and real camera adapters (`ufactory.hardware.cameras`) for D435 (hardware-validated), D405, Gemini 305, and ZED X Nano.
- [Trajectory-controlled pick & place](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/pick_place/README.md): pick up, transfer and place objects.
- [Box packing simulation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/packaging/README.md): YAML-configured trajectories and contact simulation.

## Reinforcement learning

The `ufactory-genesis[rl]` extra provides the task-agnostic RL framework (`ufactory.training`): `BatchedEnvProtocol`, thin RSL-RL (`>=5.5.0,<7`) and Stable-Baselines3 (`PPO`/`SAC`) adapters, checkpoint manifest and provenance verification, Asymmetric PPO zero-privileged-leakage guards, and shared Sim2Real primitives (`ufactory.grippers.g2`, `ufactory.safety.cartesian`).

Task-level RL and Sim2Real training/inference examples live in [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples) (validated on Linux/NVIDIA GPUs; simulation RL examples also support `--backend cpu`):

1. **[Reach](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/reach/README.md)** — Bare-arm target reaching (`xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`, `< 5 mm`), with [pretrained checkpoints on Hugging Face](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl).
2. **[Pick & Place](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/pick_place/README.md)** — xArm6 + Gripper G2 tabletop cube grasping and placement from scratch, with a [pretrained checkpoint on Hugging Face](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl).
3. **[Sim2Real Pick & Place](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/sim2real_pick_place/README.md)** — xArm6 + Gripper G2 + RealSense D435 force-free Asymmetric PPO box packing with deterministic baseline and staged hardware runner.

## Documentation

- [Hardware and real-robot operation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot)
- [Dynamics checks](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ufactory/dynamics/README.md)
- [Contributing and project checks](https://github.com/xArm-Developer/ufactory_genesis/blob/main/CONTRIBUTING.md)
- [Current entry points](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ROADMAP.md#current-entry-points) · [Roadmap](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ROADMAP.md) · [Changelog](https://github.com/xArm-Developer/ufactory_genesis/blob/main/CHANGELOG.md)

Real-robot motion requires per-unit calibration, trajectory safety checks, and explicit `--confirm-real` (task-specific safety gates and limits are detailed in [SECURITY.md](https://github.com/xArm-Developer/ufactory_genesis/blob/main/SECURITY.md) and the [hardware guide](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot)).

## License and citation

Code is MIT licensed; robot URDF and mesh assets include upstream material with separate attribution in [NOTICE](https://github.com/xArm-Developer/ufactory_genesis/blob/main/NOTICE).

For research use, cite “ufactory-genesis: UFACTORY Robot Models for Genesis Simulation,” UFACTORY, 2026, `https://github.com/xArm-Developer/ufactory_genesis`.
