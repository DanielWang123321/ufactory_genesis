# 按任务组织的示例

[English](README.md)

## 前置条件

已验证 Python 3.12/3.13/3.14、Genesis World 1.7.0（参考基线），Genesis 最低版本为 1.4.2。除 1.7.0 外的 `>=1.4.2` 版本会告警一次并按运行时能力校验放行。详见[版本策略](../ROADMAP.md)。

`ufactory` 库、内置 URDF/网格资产与非仓库运维类命令行入口可直接从 [PyPI](https://pypi.org/project/ufactory-genesis/) 安装（先预装 `torch>=2.8`，再执行 `pip install ufactory-genesis`；运行时缓存自动写入 `~/.cache/ufactory_genesis`）。使用 wheel 安装时存在以下限制：

- `project-check` 除 `evidence-summary` 外，其余全部模式（`fast`、`sim`、`sdk-sim`、`hardware`、`packaging`、`release`、`deep`）均需要完整源码仓库。
- `ufactory-gen-kinematics-params` 在 wheel 安装下应传入 `--output-dir <可写目录>`，避免尝试写入只读的 `site-packages` 内置资产目录。
- 运行 `examples/` 脚本或使用未打包进轮子的第三方相机 CAD 网格（`gemini_305`、`zed_x_nano`）同样需要克隆源码仓库安装：

1. 克隆本仓库，并在**仓库根目录**运行命令。
2. 先按平台预装 `torch>=2.8`（Python 3.14 需 `>=2.9`，Apple Metal 需 `>=2.12`；已验证基线 `torch==2.15.0`），再执行 editable install：

```bash
git clone https://github.com/xArm-Developer/ufactory_genesis.git
cd ufactory_genesis

# 先按硬件平台安装 PyTorch（见 https://pytorch.org/get-started/locally/）：
#   pip install "torch>=2.8"                                                    # 默认 PyPI CUDA 轮子（cu132 需驱动 >= 580）
#   pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128  # 较老 CUDA 12.x 驱动（< 580）
#   pip install "torch>=2.8" --index-url https://download.pytorch.org/whl/cpu     # 纯 CPU / 无支持显卡
pip install -e .

# 可选：
#   pip install -e ".[rl]"    # 通用 RL 适配层与运行器（已验证 Linux/NVIDIA，亦支持 --backend cpu；含 rsl-rl-lib>=5.5.0,<7、stable-baselines3>=2.4,<3）
#   pip install -e ".[real]"  # xArm SDK + matplotlib，用于真机控制、sdk-sim 与硬件力矩绘图
```

默认安装即包含 `genesis-world>=1.4.2`、`mujoco>=4.0.0` 与 `trimesh>=4.8.2`，并与 `genesis-world` 官方一致不声明 `torch`；请先在目标环境预装匹配的 `torch>=2.8`，再执行 `pip install -e .`。`torch==2.10.0`（cu128）是本项目验证过的 CUDA 12 构建，但有已知安全公告（PYSEC-2025-194、PYSEC-2026-139，2.13.0 修复），2.15.0 没有 CUDA 12 构建；`cu129` 索引的 `torch==2.13.0` 无已知公告，但本项目未验证。

抓放与装箱在所有模式（包含 `sim` 与 Bio G2 `sim`）均使用默认内置的 MuJoCo `SafetyGate` 碰撞预检，`mujoco` 提供全平台（Linux / macOS / Windows）PyPI 轮子。

3. 缓存目录规则区分普通仿真与 RL 示例：
   - **普通仿真与查看器（`ufactory.simulation`）**：默认将未设置的 6 个缓存变量（`NUMBA_CACHE_DIR`、`GS_CACHE_FILE_PATH`、`QD_OFFLINE_CACHE_FILE_PATH`、`CUDA_CACHE_PATH`、`__GL_SHADER_DISK_CACHE_PATH`、`MPLCONFIGDIR`）引导至 `~/.cache/ufactory_genesis`（依次支持 `UFACTORY_CACHE_DIR`、`XDG_CACHE_HOME` 与 Windows `LOCALAPPDATA`），采用不覆盖已有非空环境变量的语义。
   - **强化学习示例（已迁至 [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples)）**：`ufactory.training.runtime.configure_runtime` 默认使用项目内 `.cache/rl/reach` 与 `.cache/rl/pick_place`（可通过 `REACH_CACHE_DIR` / `PICK_PLACE_CACHE_DIR` 指定项目根目录内路径），并在启动时以 `override=True` 强制覆盖 8 个缓存变量（除上述 6 项外还含 `XDG_CACHE_HOME` 与 `TORCH_HOME`）且设置 `PYTHONDONTWRITEBYTECODE=1`，因此外部手动 `export` 的缓存环境变量对 RL 入口不生效。

   普通仿真如需显式指定缓存目录：

```bash
# Linux / macOS
export NUMBA_CACHE_DIR=~/.cache/numba

# Windows PowerShell
# $env:NUMBA_CACHE_DIR="$env:USERPROFILE\.cache\numba"
```

4. 支持的 `--robot`：`xarm5`、`xarm6`、`xarm7`、`uf850`、`lite6`。
5. **Windows / 无可用 GPU：** 先从 CPU 索引（`--index-url https://download.pytorch.org/whl/cpu`）安装 `torch>=2.8`（Python 3.14 需 `>=2.9`），再 `pip install -e .`。可视化、抓放、装箱、`verify_robot.py` 与 `dynamics-sim-check` / `dynamics-hardware-check` 命令均支持加 `--backend cpu`（有显卡但不被 Genesis 支持时，不要依赖 GPU 自动回退）。以上均默认 `gpu`，FK/IK 校验默认 `cpu`。已迁出的 RL 示例（[`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples) 中的 `reach` 与 `pick_place`）同样支持显式传入 `--backend cpu`，但完整规模强化学习训练仍推荐 Linux/NVIDIA GPU。
6. **Windows 下查看器无报错退出：** 若 `view_robot.py` 在 `Building visualizer...` 之后无窗口直接回到提示符：

```powershell
$env:MKL_THREADING_LAYER = "SEQUENTIAL"
python examples/visualization/view_robot.py --robot xarm6
```

长期生效：`conda env config vars set MKL_THREADING_LAYER=SEQUENTIAL -n <env>`。`--headless` 不受影响。

本版公开目录：


| 目录 | 用途 |
|---|---|
| `visualization/` | GLB 机型与末端工具查看器，见[可视化](#可视化) |
| `kinematics/` | FK/IK / 机型校验包装，见[运动学与动力学仿真](#运动学与动力学仿真) |
| `simulation/` | 轨迹控制任务仿真（[抓放](simulation/pick_place/README_zh.md)、[装箱](simulation/packaging/README_zh.md)），见[仿真索引](simulation/README_zh.md) |

RL 与 Sim2Real 示例已迁至独立仓库 [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples)。

## 支持机型与末端

| 机械臂 | 可用末端 | 相机支架适配 | 仿真与预检 | 真机装箱 |
|---|---|---|---|---|
| `xarm5` | Gripper G2、Bio Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper | 裸臂、Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper（不适配 Bio Gripper G2） | 支持 | — |
| `xarm6` | Gripper G2、Bio Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper | 裸臂、Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper（不适配 Bio Gripper G2） | 支持 | Gripper G2 |
| `xarm7` | Gripper G2、Bio Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper | 裸臂、Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper（不适配 Bio Gripper G2） | 支持 | — |
| `uf850` | Gripper G2、Bio Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper | 裸臂、Gripper G2、Robotiq 2F-85、Robotiq 2F-140、Vacuum Gripper（不适配 Bio Gripper G2） | 支持 | — |
| `lite6` | Lite6 Gripper、Lite6 Vacuum Gripper | 裸臂、Lite6 Gripper、Lite6 Vacuum Gripper | 支持 | Lite6 Gripper |

所有机械臂均支持加装[相机支架](../assets/urdf/mounts/camera_stand/README.md)（可单独安装或搭载一台视野沿工具轴方向的深度相机）；装上支架后，末端及其 TCP 沿工具轴前移 3 mm：

| 配件 key | 名称 | 说明 |
|---|---|---|
| `camera_stand` | [相机支架](../assets/urdf/mounts/camera_stand/README.md) | 3 mm 铝合金支架（48 g） |
| `d405` | [Intel RealSense D405](../assets/urdf/cameras/d405/README.md) | 支架 + D405 短距双目深度相机（58 g） |
| `d435` | [Intel RealSense D435](../assets/urdf/cameras/d435/README.md) | 支架 + D435 双目深度相机（75 g） |
| `gemini_305` | [奥比中光 Gemini 305](../assets/urdf/cameras/gemini_305/README.md) | 支架 + Gemini 305 双目深度相机（68 g；仅源码仓库可用，PyPI 轮子不含） |
| `zed_x_nano` | [Stereolabs ZED X Nano](../assets/urdf/cameras/zed_x_nano/README.md) | 支架 + ZED X Nano 双目相机（75 g；仅源码仓库可用，PyPI 轮子不含） |

- 配置中的 URDF 引用示例：`assembly:gripper_g2+d435`、`assembly:gripper_g2+ft_sensor_ai1500+d435`、`assembly:lite6_gripper+d435`、`assembly:bare+ft_sensor_ai1500`、`assembly:bare+camera_stand`、`assembly:bare+mounting_plate` 或 `assembly:gripper_g2+d435+mounting_plate`。
- 真机说明与安全约束见[真机操作与硬件校验](#真机操作与硬件校验)；G2 仿真使用 `g2_calibrated_v1`，策略训练与当前 v5 检查点契约（`cartesian_and_g2_gap_delta_v5`；Reach 保持 v3）见[抓放 RL 指南](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/pick_place/README_zh.md)。

`xarm5`、`xarm6`、`xarm7` 与 `uf850` 均支持在末端法兰上加装 [AI1500 六维力矩传感器](../assets/urdf/accessories/ft_sensor_ai1500/README_zh.md)（沿法兰 `+Z` 抬升 `58.6 mm`、`0.6 kg`，位于相机支架、转接板及末端执行器之前）。

全部 5 款机械臂均支持加装对应铝合金安装底板（安装在 `link_base` 下方，上安装面 `z = 0`，不改变机械臂运动学坐标）：

| 安装底板 | 适配机型 | 外形包络（mm） | 独立查看 `--tool` |
|---|---|---|---|
| [xArm 安装底板](../assets/urdf/mounts/xarm_mounting_plate/README.md) | `xarm5`、`xarm6`、`xarm7` | `136 × 185 × 8` | `xarm_mounting_plate` |
| [UF850 安装底板](../assets/urdf/mounts/uf850_mounting_plate/README.md) | `uf850` | `190 × 260 × 10` | `uf850_mounting_plate` |
| [Lite 6 安装底板](../assets/urdf/mounts/lite6_mounting_plate/README.md) | `lite6` | `130 × 190 × 5` | `lite6_mounting_plate` |

## 可视化

```bash
# xArm6 裸臂静态查看
python examples/visualization/view_robot.py --robot xarm6

# xArm6 + Gripper G2 静态查看（固定张开位姿）
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2

# xArm6 + Gripper G2 开合演示
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --gripper-demo

# xArm6 + Robotiq 2F-85 / 2F-140 开合演示（自动装入 11 mm robotiq_mounting 转接件）
python examples/visualization/view_robot.py --robot xarm6 --gripper robotiq_2f_85 --gripper-demo
python examples/visualization/view_robot.py --robot xarm6 --gripper robotiq_2f_140 --camera d435 --gripper-demo

# UF850 + Bio Gripper G2 静态查看（固定张开位姿）
python examples/visualization/view_robot.py --robot uf850 --gripper bio_gripper_g2

# xArm6 + Bio Gripper G2 开合演示
python examples/visualization/view_robot.py --robot xarm6 --gripper bio_gripper_g2 --gripper-demo

# xArm6 + Vacuum Gripper 静态查看
python examples/visualization/view_robot.py --robot xarm6 --gripper vacuum_gripper

# xArm6 + 相机支架 + ZED X Nano + Gripper G2 开合演示
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --gripper-demo --camera zed_x_nano

# UF850 + 相机支架 + D435 + Vacuum Gripper 静态查看
python examples/visualization/view_robot.py --robot uf850 --gripper vacuum_gripper --camera d435

# Lite6 + Lite6 Gripper 开合演示
python examples/visualization/view_robot.py --robot lite6 --gripper lite6_gripper --gripper-demo

# Lite6 + 相机支架 + D435 + Lite6 Gripper 开合演示
python examples/visualization/view_robot.py --robot lite6 --gripper lite6_gripper --gripper-demo --camera d435

# Lite6 + Lite6 Vacuum Gripper 静态查看
python examples/visualization/view_robot.py --robot lite6 --gripper lite6_vacuum_gripper

# xArm6 + Gripper G2 + D435 + 安装底板
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --camera d435 --mounting-plate

# xArm6 + AI1500 六维力矩传感器 + D435 + Gripper G2
python examples/visualization/view_robot.py --robot xarm6 --ft-sensor --gripper gripper_g2 --camera d435 --gripper-demo

# 末端工具、转接件、力矩传感器与安装底板独立查看
python examples/visualization/view_tool.py --tool gripper_g2
python examples/visualization/view_tool.py --tool robotiq_2f_85
python examples/visualization/view_tool.py --tool robotiq_2f_140
python examples/visualization/view_tool.py --tool robotiq_mounting
python examples/visualization/view_tool.py --tool ft_sensor_ai1500
python examples/visualization/view_tool.py --tool bio_gripper_g2
python examples/visualization/view_tool.py --tool lite6_gripper
python examples/visualization/view_tool.py --tool vacuum_gripper
python examples/visualization/view_tool.py --tool lite6_vacuum_gripper
python examples/visualization/view_tool.py --tool xarm_mounting_plate
python examples/visualization/view_tool.py --tool uf850_mounting_plate
python examples/visualization/view_tool.py --tool lite6_mounting_plate
```

`view_robot.py` 参数：

| 参数                                                                                 | 说明                                    |
| ---------------------------------------------------------------------------------- | ------------------------------------- |
| `--robot`                                                                          | 机型 key 或别名（默认 `xarm6`）                 |
| `--gripper`                                                                        | 可选末端组合：`gripper_g2` / `bio_gripper_g2` / `robotiq_2f_85` / `robotiq_2f_140` / `vacuum_gripper` / `lite6_gripper` / `lite6_vacuum_gripper`（省略为裸臂） |
| `--camera`                                                                         | `camera_stand`、`d405`、`d435`、`gemini_305` 或 `zed_x_nano`：加装相机支架，可单独装支架，也可再装对应相机（`gemini_305` / `zed_x_nano` 仅源码仓库可用；适配所有机型，支持裸臂及除 `--gripper bio_gripper_g2` 外的末端） |
| `--ft-sensor`                                                                      | 在末端法兰加装六维力矩传感器（适配 `xarm5`/`xarm6`/`xarm7`/`uf850`；不填值时默认 `ft_sensor_ai1500`） |
| `--mounting-plate`                                                                 | 在 `link_base` 下方加装对应铝合金安装底板             |
| `--gripper-demo` | 循环开合，到位后保持 0.5 s 切换（需配合 `--gripper {gripper_g2,robotiq_2f_85,robotiq_2f_140,lite6_gripper,bio_gripper_g2}`） |
| `--position-mm` / `--speed-percent` / `--force-percent` | `--gripper-demo` 参数，适用 Gripper G2、Robotiq、Bio Gripper G2：闭合目标 mm（Gripper G2 0–84，Robotiq 2F-85 / 2F-140 为 0–85 / 0–140，Bio Gripper G2 71–150；默认最小开口），速度 0–100 %、力 1–100 %（默认 50） |
| `--speed-mm-s` | Bio Gripper G2 的 `--gripper-demo` 速度（41.67–333.33 mm/s，覆盖 `--speed-percent`） |
| `--pd`                                                                             | 平滑关节运动演示（约 0.873 rad/s），仅视觉           |
| `--show-tcp`                                                                       | 法兰 TCP 红色标记（默认隐藏）                     |
| `--show-base-axes` | 在原点显示临时基座 RGB 坐标轴（X 红、Y 绿、Z 蓝） |
| `--diagnose` | 无窗口 STL/GLB 臂连杆位姿诊断；接受 `--gripper`、`--camera`、`--ft-sensor`、`--mounting-plate` |
| `--headless` | 不打开查看器窗口（`--pd`、`--show-tcp`、`--show-base-axes` 需要窗口） |
| `--backend`                                                                        | `cpu` / `gpu`（默认 `gpu`；无支持显卡时用 `cpu`） |

`view_tool.py` 支持 `--tool {gripper_g2,robotiq_2f_85,robotiq_2f_140,robotiq_mounting,ft_sensor_ai1500,bio_gripper_g2,lite6_gripper,vacuum_gripper,lite6_vacuum_gripper,xarm_mounting_plate,uf850_mounting_plate,lite6_mounting_plate}`、`--headless`、`--backend`，以及标定夹爪调参选项（`--position-mm`、`--speed-percent`、`--force-percent`，其中 `bio_gripper_g2` 另支持 `--speed-mm-s`）。




## 运动学与动力学仿真

```bash
# xArm6 离线 URDF 模型、FK 与 PD 控制自检（不连控制器）
python examples/kinematics/verify_robot.py --robot xarm6

# xArm6 动力学仿真校验（默认姿态 + 5 组随机姿态）
dynamics-sim-check --robot xarm6 --random-count 5
```

> 如需与真实控制器的 FK/IK 对比或硬件动力学检查，请参见 [真机操作与硬件校验](#真机操作与硬件校验)。



## 抓放仿真

多机型抓放的 Genesis 物理仿真与离线预检。参数、更多指令及覆盖配置见[抓放指南](simulation/pick_place/README_zh.md)。

```bash
# xArm6 + Gripper G2：抓放离线轨迹与碰撞预检（servo_j）
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j

# Lite6 + Lite6 Gripper：抓放物理仿真并打开查看器（servo_cartesian）
python examples/simulation/pick_place/run.py \
  --robot lite6 --mode sim --executor servo_cartesian --visual
```

## 装箱展示仿真

多机型轨迹控制装箱。参数及更多指令见[装箱指南](simulation/packaging/README_zh.md)。

```bash
# xArm6 + Gripper G2：单轮装箱物理仿真并打开查看器（servo_j）
python examples/simulation/packaging/run.py \
  --robot xarm6 --mode sim --executor servo_j --visual
```

## 强化学习

仿真 RL 与 Sim2Real 示例已迁至独立仓库 [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples)（推荐 Linux/NVIDIA GPU，亦支持 `--backend cpu`）：

1. [Reach](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/reach/README_zh.md)：多机型（`xarm5`、`xarm6`、`xarm7`、`uf850`、`lite6`）裸臂到达，成功阈值为 5 mm。
2. [Pick & Place](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/pick_place/README_zh.md)：xArm6 + Gripper G2 将方块搬运到桌面目标位置。
3. [Sim2Real Pick & Place](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/sim2real_pick_place/README.md)：xArm6 + Gripper G2 + RealSense D435 无力觉 Asymmetric PPO 抓方块装箱。

训练、推理指令见 [RL 索引](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/README_zh.md)。上面的装箱展示采用轨迹控制。

## 真机操作与硬件校验

> [!CAUTION]
> **真机安全规范**：
>
> 1. 执行前需安装真机扩展依赖：`pip install -e ".[real]"`（包含 `xarm-python-sdk` 与 `matplotlib`）。
> 2. 真实机械臂物理运动具有碰撞与损坏风险。所有真机物理运动命令以及 `dynamics-hardware-check`（含只读 `--hold-current-only`）都必须显式传入 `--confirm-real`。
> 3. **抓放与装箱**：`sdk-sim` 与 `real` 模式均须提供实机逐台标定文件（`--calibration`）并经过 MuJoCo `SafetyGate` 碰撞预检；缺少 `--calibration` 或 `real` 下缺少 `--confirm-real` 均会在连接前直接拒绝执行。真机抓放与装箱单次运行强制限制为 **1 轮（cycle）**。
> 4. **动力学校验（`dynamics-hardware-check`）**：不接受 `--calibration`（可按控制器序列号自动解析用户运动学 YAML，或显式传 `--nominal-urdf`），使用 URDF/路径/工具 Z 轴检查替代抓放 `SafetyGate`；支持通过 `--poses` / `--include-stress` 运行多姿态，并通过 `--repeats` 多次重复采样。



逐台标定文件（`--calibration`）：`ufactory-gen-kinematics-params --ip <ip>` 通过控制器 FK 辨识该台运动学（只读查询），默认写入 `assets/urdf/robots/<robot>/kinematics/user/<robot>_kinematics_<后缀>.yaml`（后缀默认取 SN 末 6 位；已被 git 忽略）；在 wheel 安装或只读环境中可传 `--output-dir <可写目录>`（后续配合 `--calibration <路径>` 使用）。留出位姿校验超过 1 mm / 0.5° 时不写文件。详见 [ROADMAP.md](../ROADMAP.md#current-entry-points)。

### 1. 检查类指令（真实关节不动作）

FK/IK 校验为只读：只查询控制器，不改变其状态、模式与设置。在 `xarm-python-sdk < 1.18.15` 下，控制器报错误码 1–17 时拒绝执行，因为旧版 SDK 此时不再更新 `tcp_offset`。

```bash
# xArm6：Genesis URDF 与真实控制器 SDK 正运动学（FK）对比
python examples/kinematics/verify_fk.py --robot xarm6 --ip <ip>

# Lite6：Genesis URDF 与真实控制器 SDK 逆运动学（IK）对比
python examples/kinematics/verify_ik.py --robot lite6 --ip <ip>
```

以下指令在控制器仿真模式下运行：要求控制器无活动错误（`error_code == 0`），按需使能电机、开启仿真模式，退出时关闭。不写入 TCP 偏移与负载。`dynamics-sim-collision-check` 退出时回读控制器设置，有变化即返回非零。

```bash
# xArm6：对预设测试点位进行自碰撞检查
dynamics-sim-collision-check --robot xarm6 --ip <ip>

# Lite6 + Lite6 Gripper：装箱控制器内部虚拟仿真（sdk-sim，真实关节不动作）
python examples/simulation/packaging/run.py \
  --robot lite6 --mode sdk-sim --executor servo_cartesian \
  --ip <ip> --calibration path/to/exact.yaml

# xArm6 + Bio Gripper G2：抓放控制器内部虚拟仿真（sdk-sim，支持 servo_j / servo_cartesian）
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode sdk-sim --executor servo_j \
  --ip <ip> --calibration path/to/exact.yaml
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode sdk-sim --executor servo_cartesian \
  --ip <ip> --calibration path/to/exact.yaml
```



### 2. 真机物理运动指令（实际驱动机械臂与夹爪）

实际下发目标位姿与轨迹控制指令至真实机械臂：

> [!WARNING]
> **动力学校验（`dynamics-hardware-check`）前置条件与控制器配置变更**：
>
> - 执行前必须拆除末端工具保持**裸法兰**，并清零控制器 `tcp_offset`（`observe-hold-current` 同理）。
> - `RealRobotSession.configure_for_dynamics()` 会切换到位置模式，并将控制器**重力方向**设为 `[0, 0, -1]`、**TCP 负载**设为 `0` kg、**力矩报告模式**设为 `0`（Nm）。
> - 退出或断开连接时**不会自动恢复**上述控制器设置；重装末端工具前，请人工恢复对应的负载、重心与偏移设置。

```bash
# xArm6：驱动真机运动至验证姿态并对比关节力矩（需 --confirm-real）
dynamics-hardware-check --robot xarm6 --ip <ip> --confirm-real

# xArm6 + Gripper G2：抓放真机物理运动（需实机标定文件与 --confirm-real）
XARM_IP=<ip> python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode real --executor servo_j \
  --calibration path/to/exact.yaml --confirm-real

# xArm6 + Bio Gripper G2：抓放真机物理运动（支持 servo_j / servo_cartesian，可选 --visual 镜像；需实机标定文件与 --confirm-real）
XARM_IP=<ip> python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode real --executor servo_j --visual \
  --calibration path/to/exact.yaml --confirm-real
XARM_IP=<ip> python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode real --executor servo_cartesian \
  --calibration path/to/exact.yaml --confirm-real

# Lite6 + Lite6 Gripper：装箱真机物理运动（当前仅支持 xArm6 + Gripper G2、Lite6 + Lite6 Gripper；需实机标定文件与 --confirm-real）
XARM_IP=<ip> python examples/simulation/packaging/run.py \
  --robot lite6 --mode real --executor servo_j \
  --calibration path/to/exact.yaml --confirm-real
```

> 注：xArm5、xArm7、UF850 的装箱 `--mode real` 会在连接控制器前自动拦截退出，直到对应机型启用真机夹爪支持。真机抓放与装箱不会循环执行。

