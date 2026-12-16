# ufactory_genesis

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![PyPI](https://img.shields.io/pypi/v/ufactory-genesis.svg)](https://pypi.org/project/ufactory-genesis/) ![Genesis](https://img.shields.io/badge/genesis-%3E%3D1.4.2%20(1.6.0)-lightgrey) ![CI](https://github.com/xArm-Developer/ufactory_genesis/actions/workflows/ci.yml/badge.svg)

基于 Genesis 的 UFACTORY 机械臂仿真与强化学习示例。

[English](README.md) | [安装](#安装) | [仿真](#仿真) | [强化学习](#强化学习)

## 安装

直接从 [PyPI](https://pypi.org/project/ufactory-genesis/) 安装：

```bash
# 先按平台预装 PyTorch >= 2.8（Python 3.14 需 >= 2.9；Apple Metal 需 >= 2.12）
pip install "torch>=2.8"

# 安装库、内置 URDF/网格资产与 Genesis 仿真支持
pip install "ufactory-genesis[sim]"
```

按功能按需选择基础包与可选扩展（详见 [pyproject.toml](pyproject.toml) 与[示例指南](examples/README_zh.md)）：

- **基础包（无 extra）**：仅依赖 `numpy`、`packaging`、`pyyaml`，提供内置 URDF/网格资产、纯 NumPy 运动学与逆动力学（`ArmController`、`ArmDynamicsChain`）、配置加载及 `SafetyGate` 策略核心（不含碰撞几何后端）。
- **`[sim]`**：`genesis-world>=1.4.2` 与 `trimesh>=4.8.2`（需先预装 `torch>=2.8`），提供 Genesis 物理仿真与可视化。
- **`[real]`**：`xarm-python-sdk` 与 `pin==4.0.0`、`coal==3.0.3`；提供标准碰撞预检与 `sdk-sim` / `real` 真机控制（抓放与装箱所有模式均需 Pinocchio/Coal，常装 `[sim,real]`）。
- **`[dynamics]`**：`matplotlib>=3.8` 与 `pin==4.0.0`、`coal==3.0.3`；提供动力学参考校验、力矩绘图及无 xArm SDK 的离线碰撞预检（常装 `[sim,dynamics]`）。
- **`[rl]`**：`rsl-rl-lib`、`stable-baselines3`、`gymnasium`、`tensordict`、`tensorboard`；配合仿真使用 `[sim,rl]`。
- **`[dev]`**：贡献者测试与静态检查工具（`pytest`、`ruff`、`mypy`、`pip-audit` 等）。
- **源码限制**：未带开源再分发许可的相机 CAD 网格（`gemini_305`、`zed_x_nano`）、`examples/` 示例脚本及除 `evidence-summary` 外的 `project-check` 均需源码仓库 editable 安装（`git clone https://github.com/xArm-Developer/ufactory_genesis.git && cd ufactory_genesis && pip install -e ".[sim]"`）。

## 仿真

[![装箱仿真演示](https://i0.hdslb.com/bfs/archive/d23d45c6454ae51a396a056312fd101f2b7b8380.jpg@672w_378h_1c.webp)](https://www.bilibili.com/video/BV1NqWc6gEWB/)

支持 xArm5、xArm6、xArm7、UF850 和 Lite6。[机械臂与夹爪组合](examples/README_zh.md#支持机型与末端)见示例指南。

- [机械臂与夹爪可视化](examples/README_zh.md#可视化)：GLB 模型、可动手指与夹爪开合演示。
- [运动学与接触仿真](examples/README_zh.md#运动学与动力学仿真)：URDF、FK 与物理仿真检查；对照控制器的 [FK/IK 校验](examples/README_zh.md#真机操作与硬件校验)。
- [轨迹控制抓放](examples/simulation/pick_place/README_zh.md)：抓取、搬运并放置物体。
- [装箱仿真](examples/simulation/packaging/README_zh.md)：通过 YAML 配置轨迹，模拟装箱与接触过程。

安装方式与完整运行指令见[示例指南](examples/README_zh.md)。

## 强化学习

[![Reach 评估演示](https://i.ytimg.com/vi/FRZopwFl-aM/maxresdefault.jpg)](https://www.bilibili.com/video/BV12rpk69ENc/)

推荐在 Linux/NVIDIA GPU 上进行仿真训练与推理（亦支持 `--backend cpu`）。学习顺序及各任务指南见 [RL 索引](examples/rl/README_zh.md)。

1. **[Reach：目标到达](examples/rl/reach/README_zh.md)**：让未安装夹爪的机械臂（`xarm5`、`xarm6`、`xarm7`、`uf850`、`lite6`）末端到达目标点，成功距离严格小于 **5 mm**。支持单臂、四臂 GLB 实时推理，提供 [Hugging Face 预训练检查点](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)。
2. **[Pick & Place：桌面抓放](examples/rl/pick_place/README_zh.md)**：xArm6 + Gripper G2 抓取在 `x ∈ [300, 500] mm`、`y ∈ [-200, 200] mm` 内均匀随机采样的方块并搬运到桌面固定目标位置 `(300, 300) mm`，以纯 PPO 从零训练策略，提供 [Hugging Face 预训练检查点](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)。



## 文档

- [真机操作与硬件校验](examples/README_zh.md#真机操作与硬件校验)
- [动力学校验](ufactory/dynamics/README_zh.md)
- [贡献与项目检查](CONTRIBUTING.md)
- [当前入口](ROADMAP.md#current-entry-points) · [路线图](ROADMAP.md) · [变更记录](CHANGELOG.md)

真机抓放与装箱运动需要逐台标定（`sdk-sim` 亦需）、预测安全预检、显式确认（`--confirm-real`）且单次限 1 轮；动力学校验（`dynamics-hardware-check`）及静持观测要求裸法兰与显式 `--confirm-real`（支持多姿态与重复采样，不走抓放 `SafetyGate`），详见[安全说明](SECURITY.md)。

## 许可与引用

代码采用 MIT 许可；机器人 URDF 和网格资产包含上游材料，其独立归属说明见 [NOTICE](NOTICE)。

研究使用时请引用：“ufactory-genesis: UFACTORY Robot Models for Genesis Simulation”，UFACTORY，2026，`https://github.com/xArm-Developer/ufactory_genesis`。
