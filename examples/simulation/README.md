# Trajectory-controlled simulation examples

[中文](README_zh.md) · [Examples guide](../README.md)

Multi-robot Genesis physics simulation, offline trajectory/collision check (`dry-run`), controller simulation (`sdk-sim`), and guarded hardware execution (`real`). Install the package and run commands from the repository root as described in [Prerequisites](../README.md#prerequisites).

1. **[Pick-place](pick_place/README.md)**: grasp, lift, transfer, and place objects across `xarm5`, `xarm6`, `xarm7`, `uf850`, and `lite6` (Gripper G2, Bio Gripper G2 microplate, Robotiq 2F-85 / 2F-140, Vacuum Gripper, and Lite6 Gripper).
2. **[Packaging simulation](packaging/README.md)**: YAML-configured multi-robot box packing with natural-drop contact simulation and trajectory safety checks.

For policy-trained reinforcement learning tasks, see [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/README.md).
