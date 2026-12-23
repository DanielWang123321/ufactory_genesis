# ufactory_genesis

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![PyPI](https://img.shields.io/pypi/v/ufactory-genesis.svg)](https://pypi.org/project/ufactory-genesis/) ![Genesis](https://img.shields.io/badge/genesis-%3E%3D1.4.2%20(1.7.0)-lightgrey) ![CI](https://github.com/xArm-Developer/ufactory_genesis/actions/workflows/ci.yml/badge.svg)

UFACTORY robot simulation and reinforcement learning examples built on Genesis.

[中文](https://github.com/xArm-Developer/ufactory_genesis/blob/main/README_zh.md) | [Installation](#installation) | [Simulation](#simulation) | [Reinforcement learning](#reinforcement-learning)

## Installation

Install directly from [PyPI](https://pypi.org/project/ufactory-genesis/):

```bash
# 1. Pre-install PyTorch >= 2.8 matching your platform (Python 3.14 >= 2.9; Apple Metal >= 2.12)
pip install "torch>=2.8"

# 2. Pure simulation (default: includes Genesis simulation, MuJoCo collision preflight/dynamics reference, and assets; Linux / macOS / Windows)
pip install ufactory-genesis

# Optional: simulation + real-robot control / sdk-sim
pip install "ufactory-genesis[real]"

# Optional: RL training and evaluation
pip install "ufactory-genesis[rl]"
```

For `examples/` scripts, source-only assets, or contributor development, clone the repo and run `pip install -e .` (contributor test tools are in `[dev]`). See the [examples guide](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md) and [pyproject.toml](https://github.com/xArm-Developer/ufactory_genesis/blob/main/pyproject.toml) for CUDA/CPU PyTorch indices and full extra details.

## Simulation

[![Packaging simulation demo](https://i.ytimg.com/vi/Dib244y-zUY/maxresdefault.jpg)](https://youtu.be/Dib244y-zUY)

Supports xArm5, xArm6, xArm7, UF850 and Lite6. See the [robot and gripper combinations](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#supported-robots-and-end-effectors).

- [Robot and gripper visualization](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#visualization): GLB models, movable fingers and gripper opening/closing demos.
- [Kinematics and contact simulation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#kinematics--dynamics-simulation): URDF, FK and physics checks; [FK/IK verification](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot) against a controller.
- [Trajectory-controlled pick & place](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/pick_place/README.md): pick up, transfer and place objects.
- [Box packing simulation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/packaging/README.md): YAML-configured trajectories and contact simulation.

## Reinforcement learning

[![Reach evaluation demo](https://i.ytimg.com/vi/FRZopwFl-aM/maxresdefault.jpg)](https://youtu.be/FRZopwFl-aM)

Simulation-only training and inference examples now live in [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples) (validated on Linux/NVIDIA GPUs; `--backend cpu` is also supported).

1. **[Reach: target reaching](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/reach/README.md)** — Move the end effector of a bare-arm robot (`xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`) to a target with a success distance strictly below **5 mm**. Supports single-arm and four-arm real-time GLB inference, with [pretrained checkpoints on Hugging Face](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl).
2. **[Pick & Place: tabletop](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/pick_place/README.md)** — xArm6 + Gripper G2 grasps and transfers a cube sampled uniformly in `x ∈ [300, 500] mm`, `y ∈ [-200, 200] mm` to a fixed target at `(300, 300) mm`, trained from scratch with pure PPO, with a [pretrained checkpoint on Hugging Face](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl).
3. **[Sim2Real Pick & Place: box packing](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/sim2real_pick_place/README.md)** — xArm6 + Gripper G2 + RealSense D435 force-free Asymmetric PPO (`obs["policy"]` 33D / `obs["critic"]` 52D) with Stage A deterministic baseline and staged hardware runner.

## Documentation

- [Hardware and real-robot operation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot)
- [Dynamics checks](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ufactory/dynamics/README.md)
- [Contributing and project checks](https://github.com/xArm-Developer/ufactory_genesis/blob/main/CONTRIBUTING.md)
- [Current entry points](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ROADMAP.md#current-entry-points) · [Roadmap](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ROADMAP.md) · [Changelog](https://github.com/xArm-Developer/ufactory_genesis/blob/main/CHANGELOG.md)

Real-robot motion requires per-unit calibration, safety preflight checks, and explicit `--confirm-real` (task-specific safety gates and limits are detailed in [SECURITY.md](https://github.com/xArm-Developer/ufactory_genesis/blob/main/SECURITY.md) and the [hardware guide](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot)).

## License and citation

Code is MIT licensed; robot URDF and mesh assets include upstream material with separate attribution in [NOTICE](https://github.com/xArm-Developer/ufactory_genesis/blob/main/NOTICE).

For research use, cite “ufactory-genesis: UFACTORY Robot Models for Genesis Simulation,” UFACTORY, 2026, `https://github.com/xArm-Developer/ufactory_genesis`.
