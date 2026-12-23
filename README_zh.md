# ufactory_genesis

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![PyPI](https://img.shields.io/pypi/v/ufactory-genesis.svg)](https://pypi.org/project/ufactory-genesis/) ![Genesis](https://img.shields.io/badge/genesis-%3E%3D1.4.2%20(1.7.0)-lightgrey) ![CI](https://github.com/xArm-Developer/ufactory_genesis/actions/workflows/ci.yml/badge.svg)

基于 Genesis 的 UFACTORY 机械臂仿真与强化学习示例。

[English](README.md) | [安装](#安装) | [仿真](#仿真) | [强化学习](#强化学习)

## 安装

直接从 [PyPI](https://pypi.org/project/ufactory-genesis/) 安装：

```bash
# 1. 先按平台预装 PyTorch >= 2.8（Python 3.14 需 >= 2.9；Apple Metal 需 >= 2.12）
pip install "torch>=2.8"

# 2. 纯仿真（推荐默认，含 Genesis 仿真、MuJoCo 碰撞预检/动力学参考与内置资产，支持 Linux / macOS / Windows）
pip install ufactory-genesis

# 可选：仿真 + 真机控制 / sdk-sim
pip install "ufactory-genesis[real]"

# 可选：强化学习训练与评估
pip install "ufactory-genesis[rl]"
```

运行 `examples/` 脚本、使用完整源码资产或参与开发，请克隆仓库执行 `pip install -e .`（开发者测试工具见 `[dev]`）。PyTorch CUDA/CPU 索引与完整依赖说明见[示例指南](examples/README_zh.md)和 [pyproject.toml](pyproject.toml)。

## 仿真

[![装箱仿真演示](https://i0.hdslb.com/bfs/archive/d23d45c6454ae51a396a056312fd101f2b7b8380.jpg@672w_378h_1c.webp)](https://www.bilibili.com/video/BV1NqWc6gEWB/)

支持 xArm5、xArm6、xArm7、UF850 和 Lite6。[机械臂与夹爪组合](examples/README_zh.md#支持机型与末端)见示例指南。

- [机械臂与夹爪可视化](examples/README_zh.md#可视化)：GLB 模型、可动手指与夹爪开合演示。
- [运动学与接触仿真](examples/README_zh.md#运动学与动力学仿真)：URDF、FK 与物理仿真检查；对照控制器的 [FK/IK 校验](examples/README_zh.md#真机操作与硬件校验)。
- [轨迹控制抓放](examples/simulation/pick_place/README_zh.md)：抓取、搬运并放置物体。
- [装箱仿真](examples/simulation/packaging/README_zh.md)：通过 YAML 配置轨迹，模拟装箱与接触过程。

## 强化学习

[![Reach 评估演示](https://i.ytimg.com/vi/FRZopwFl-aM/maxresdefault.jpg)](https://www.bilibili.com/video/BV12rpk69ENc/)

强化学习训练与推理示例已迁至独立仓库 [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples)（推荐 Linux/NVIDIA GPU，亦支持 `--backend cpu`）。

1. **[Reach：目标到达](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/reach/README_zh.md)**：让未安装夹爪的机械臂（`xarm5`、`xarm6`、`xarm7`、`uf850`、`lite6`）末端到达目标点，成功距离严格小于 **5 mm**。支持单臂、四臂 GLB 实时推理，提供 [Hugging Face 预训练检查点](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)。
2. **[Pick & Place：桌面抓放](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/pick_place/README_zh.md)**：xArm6 + Gripper G2 抓取在 `x ∈ [300, 500] mm`、`y ∈ [-200, 200] mm` 内均匀随机采样的方块并搬运到桌面固定目标位置 `(300, 300) mm`，以纯 PPO 从零训练策略，提供 [Hugging Face 预训练检查点](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)。
3. **[Sim2Real Pick & Place：抓方块装箱](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/sim2real_pick_place/README.md)**：xArm6 + Gripper G2 + RealSense D435 无力觉 Asymmetric PPO（`obs["policy"]` 33D / `obs["critic"]` 52D），含 Stage A 确定性基线与分级真机执行器。

## 文档

- [真机操作与硬件校验](examples/README_zh.md#真机操作与硬件校验)
- [动力学校验](ufactory/dynamics/README_zh.md)
- [贡献与项目检查](CONTRIBUTING.md)
- [当前入口](ROADMAP.md#current-entry-points) · [路线图](ROADMAP.md) · [变更记录](CHANGELOG.md)

真机运动需逐台标定、安全预检与显式 `--confirm-real`（不同任务的安全边界见 [SECURITY.md](SECURITY.md) 与[真机操作指南](examples/README_zh.md#真机操作与硬件校验)）。

## 许可与引用

代码采用 MIT 许可；机器人 URDF 和网格资产包含上游材料，其独立归属说明见 [NOTICE](NOTICE)。

研究使用时请引用：“ufactory-genesis: UFACTORY Robot Models for Genesis Simulation”，UFACTORY，2026，`https://github.com/xArm-Developer/ufactory_genesis`。
