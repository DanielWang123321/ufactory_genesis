# ufactory_genesis

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) ![Version](https://img.shields.io/badge/version-0.3.14-orange) ![Genesis](https://img.shields.io/badge/genesis-%3E%3D1.4.2%20(1.5.0)-lightgrey) ![CI](https://github.com/xArm-Developer/ufactory_genesis/actions/workflows/ci.yml/badge.svg)

UFACTORY robot simulation and reinforcement learning examples built on Genesis.

[中文](https://github.com/xArm-Developer/ufactory_genesis/blob/main/README_zh.md) | [Installation](#installation) | [Simulation](#simulation) | [Reinforcement learning](#reinforcement-learning)

## Installation

Before the first public PyPI release, install from a source checkout; once published to PyPI, `pip install "ufactory-genesis[sim]"` applies (verify in a clean environment after release):

```bash
git clone https://github.com/xArm-Developer/ufactory_genesis.git
cd ufactory_genesis

# Pre-install PyTorch >= 2.8 matching your platform (Python 3.14 >= 2.9; Apple Metal >= 2.12)
pip install "torch>=2.8"

# Install the library, bundled URDF/mesh assets, and Genesis simulation support
pip install -e ".[sim]"
```

Select the base package or optional extras by capability (see [pyproject.toml](https://github.com/xArm-Developer/ufactory_genesis/blob/main/pyproject.toml) and the [examples guide](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md)):

- **Base package (no extra)**: depends only on `numpy`, `packaging`, and `pyyaml`; provides bundled URDF/mesh assets, pure-NumPy kinematics and inverse dynamics (`ArmController`, `ArmDynamicsChain`), runtime configuration, and `SafetyGate` policy core (no collision geometry backend).
- **`[sim]`**: `genesis-world>=1.4.2` and `trimesh>=4.8.2` (pre-install `torch>=2.8` first) for Genesis physics simulation and visualization.
- **`[real]`**: `xarm-python-sdk`, `pin==4.0.0`, and `coal==3.0.3`; provides standard collision preflight and `sdk-sim` / `real` controller execution (pick-place and packaging need Pinocchio/Coal in every mode — typically `[sim,real]`).
- **`[dynamics]`**: `matplotlib>=3.8`, `pin==4.0.0`, and `coal==3.0.3`; provides Pinocchio dynamics references, torque plots, and offline collision preflight without the xArm SDK (typically `[sim,dynamics]`).
- **`[rl]`**: `rsl-rl-lib`, `stable-baselines3`, `gymnasium`, `tensordict`, and `tensorboard`; pair with `[sim]` as `[sim,rl]`.
- **`[dev]`**: contributor test and lint/type tools (`pytest`, `ruff`, `mypy`, `pip-audit`).
- **Source-checkout scope**: vendor CAD camera meshes without open-source redistribution terms (`gemini_305`, `zed_x_nano`), standalone `examples/` scripts, and `project-check` modes other than `evidence-summary` require a source checkout.

## Simulation

[![Packaging simulation demo](https://i.ytimg.com/vi/Dib244y-zUY/maxresdefault.jpg)](https://youtu.be/Dib244y-zUY)

Supports xArm5, xArm6, xArm7, UF850 and Lite6. See the [robot and gripper combinations](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#supported-robots-and-end-effectors).

- [Robot and gripper visualization](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#visualization): GLB models, movable fingers and gripper opening/closing demos.
- [Kinematics and contact simulation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#kinematics--dynamics-simulation): URDF, FK and physics checks; [FK/IK verification](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot) against a controller.
- [Trajectory-controlled pick & place](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/pick_place/README.md): pick up, transfer and place objects.
- [Box packing simulation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/packaging/README.md): YAML-configured trajectories and contact simulation.

Installation and complete commands are in the [examples guide](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md).

## Reinforcement learning

[![Reach evaluation demo](https://i.ytimg.com/vi/FRZopwFl-aM/maxresdefault.jpg)](https://youtu.be/FRZopwFl-aM)

Simulation-only training and inference, validated on Linux/NVIDIA GPUs (`--backend cpu` is also supported). See the [RL index](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/rl/README.md) for the task progression and guides.

1. **[Reach: target reaching](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/rl/reach/README.md)** — Move the end effector of a bare-arm robot (`xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`) to a target with a success distance strictly below **5 mm**. Supports single-arm and four-arm real-time GLB inference, with [pretrained checkpoints on Hugging Face](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl).
2. **[Pick & Place: tabletop](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/rl/pick_place/README.md)** — xArm6 + Gripper G2 grasps and transfers a cube sampled uniformly in `x ∈ [300, 500] mm`, `y ∈ [-200, 200] mm` to a fixed target at `(300, 300) mm`, trained from scratch with pure PPO, with a [pretrained checkpoint on Hugging Face](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl).



## Documentation

- [Hardware and real-robot operation](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md#hardware--real-robot)
- [Dynamics checks](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ufactory/dynamics/README.md)
- [Contributing and project checks](https://github.com/xArm-Developer/ufactory_genesis/blob/main/CONTRIBUTING.md)
- [Current entry points](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ROADMAP.md#current-entry-points) · [Roadmap](https://github.com/xArm-Developer/ufactory_genesis/blob/main/ROADMAP.md) · [Changelog](https://github.com/xArm-Developer/ufactory_genesis/blob/main/CHANGELOG.md)

Real pick-place and packaging motion require per-unit calibration (also required for `sdk-sim`), predictive `SafetyGate` preflight, explicit `--confirm-real`, and are capped at 1 cycle; dynamics verification (`dynamics-hardware-check`) and `observe-hold-current` require a bare flange and explicit `--confirm-real` (supporting multiple poses and repeats without the pick-place `SafetyGate`). See the [safety requirements](https://github.com/xArm-Developer/ufactory_genesis/blob/main/SECURITY.md).

## License and citation

Code is MIT licensed; robot URDF and mesh assets include upstream material with separate attribution in [NOTICE](https://github.com/xArm-Developer/ufactory_genesis/blob/main/NOTICE).

For research use, cite “ufactory-genesis: UFACTORY Robot Models for Genesis Simulation,” UFACTORY, 2026, `https://github.com/xArm-Developer/ufactory_genesis`.
