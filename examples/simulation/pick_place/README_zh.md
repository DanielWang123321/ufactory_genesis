# 抓放仿真

[English](README.md) · [仿真索引](../README_zh.md) · [示例指南](../../README_zh.md)

多机型抓放的 Genesis 物理仿真与离线轨迹、碰撞检查。安装方式及运行目录见[前置条件](../../README_zh.md#前置条件)。

`examples/simulation/pick_place/run.py` 委托给稳定的 `ufactory-pick-place` 控制台命令，两者接受相同参数。

## 参数

| 参数               | 取值 / 说明                                                          |
| ---------------- | ---------------------------------------------------------------- |
| `--robot`        | 默认 `xarm6`；接受 `robot_cli_choices()`（`xarm5` / `xarm6` / `xarm7` / `uf850` / `lite6` 及机型变体） |
| `--gripper`      | 可选：`default` / `gripper_g2` / `bio_gripper_g2` / `lite6_gripper` / `robotiq_2f_85` / `robotiq_2f_140` / `vacuum_gripper`（`bio_gripper_g2`、`robotiq_2f_*`、`vacuum_gripper` 支持 `xarm5`、`xarm6`、`xarm7`、`uf850`；`bio_gripper_g2` 在 `sim` 下运行微孔板任务，非 `sim` 模式（`dry-run` / `sdk-sim` / `real`）支持 `--executor servo_j` / `servo_cartesian`，其中 **`sdk-sim` 与 `real` 均仅放行 `xarm6`**（非 `xarm6` 连接前即拦截）；`vacuum_gripper` 支持 `dry-run` / `sdk-sim` / `real`（`servo_j` / `servo_cartesian`，可配 `--visual` 空吸镜像，不含物理负压 `sim`），已在 `xarm5`（1 代直插线）上完成真机验证；`robotiq_2f_*` 连接真实控制器（`sdk-sim` / `real`）目前只支持 `xarm6` + `robotiq_2f_85`，已在硬件上验证（含 11 mm 法兰转接件）；其他 Robotiq 组合只支持 `sim` / `dry-run`） |
| `--vacuum-hardware-version` | 可选：`1`（1 代插线 `TGPIO 0/1`，默认）或 `2`（2 代触点 `TGPIO 3/4`），配合 `--gripper vacuum_gripper` 使用 |
| `--mode`         | `sim`（默认，Genesis 物理仿真）、`dry-run`（离线轨迹与碰撞检查）、`sdk-sim` / `real`（见[真机](#真机)） |
| `--executor`     | `servo_j`（默认）或 `servo_cartesian`（Bio G2 在 `sim` 下默认 `servo_cartesian`，其余默认 `servo_j`） |
| `--backend`      | 可选：`cpu` / `gpu`；覆盖 `simulation.backend`（无 Genesis 支持显卡时用 `cpu`） |
| `--visual`       | 可选：`sim` 模式下强制打开 Genesis 查看器视窗；`real` 模式下打开异步运动学镜像视窗（Bio G2 为空夹，不搬运方块） |
| `--config`       | 可选：严格的局部覆盖 YAML 路径                                               |
| `--print-config` | 可选：打印解析后的运行时 YAML 后退出                                            |
| `--report`       | 可选：轨迹检查报告路径（JSON，包含 Bio G2 `sim`）。`sdk-sim` 与使用 `servo_cartesian` 的 `real` 模式另将 SDK 仿真证据写到同目录 `<name>_sdk_sim.json`（未传 `--report` 时默认 `reports/sdk_sim_<robot_key>.json`）；`--sim-report` 独立负责 `sim` 执行报告，两者互不回退 |
| `--csv` / `--sim-report` | 仅 `sim`：逐步执行采样（CSV）/ 执行报告（JSON） |
| `--position-mm` / `--speed-percent` / `--force-percent` | 仅 `sim`：Gripper G2 / Robotiq 指令（目标开口 mm，默认 0；速度与力 %，默认 50），覆盖 `simulation.g2.*` / `simulation.robotiq.*`；Bio G2 见下一行 |
| `--speed-mm-s` / `--transport-speed-mm-s` | 仅 Bio G2 `sim`：夹爪速度 mm/s（默认 200；或用 `--speed-percent`，二选一）、力用 `--force-percent`（默认 50）、机械臂搬运速度 mm/s（默认 250），物理子步默认随 `simulation.substeps`（`2`，可通过 `--config` 覆盖）。Bio G2 `sim` 拒绝 `--calibration`、`--position-mm`、`--allow-approx-motion`、`--arm-servo-delay`、`--arm-feedforward`。配置覆盖语义区分：`--print-config` 打印叠加 `--config` 与 `--backend` 后的基础配置（不含 Bio G2 轨迹检查派生）；物理仿真器本身仅从 `--config` 读取 `simulation.backend`、`simulation.substeps`、`simulation.show_viewer` 与通过 `robot.urdf` 指定的 F/T 传感器装配（如 `assembly:bio_gripper_g2+ft_sensor_ai1500`；因默认使用 `assembly:bio_gripper_g2`，单独覆盖 `robot.ft_sensor` 会触发配置冲突校验）；而轨迹安全检查会通过 `bio_g2_safety_config` 吸收 `--config` 的其他 `safety.*`、`motion.*` 与 `task.allowed_contacts` 覆盖，按 `scale = max(1.0, transport_speed_mm_s / 250.0)` 将 4 项关节/笛卡尔速度与加速度上限提升至不低于 Bio G2 下限（`joint_speed >= 2.0*scale`、`joint_acc >= 50.0*scale^2`、`cartesian_speed >= 0.35*scale`、`cartesian_acc >= 14.0*scale^2`），强制 `safety.min_collision_distance_m = 0.0005`（0.5 mm），并重算最终轨迹检查配置的 `sha256` |
| `--allow-approx-motion` | 启用与固件一致的 DLS 奇异点规避（对应 `set_allow_approx_motion(True)`）；Genesis 物理步频由 `robot.ft_sensor` / `assembly` 自动决定（无 F/T `250 Hz`，带 F/T `200 Hz`），统一 `substeps = 2` |
| `--arm-servo-delay` / `--arm-feedforward` | `sim`：在 `JointServoDrive` 上启用逐关节伺服滞后预设 / `ArmController` 重力前馈 |
| `--ip` / `--calibration` / `--confirm-real` | 控制器 IP（或 `XARM_IP`）、逐台运动学 YAML（`sdk-sim` / `real` 必选）与真机运动确认；见[真机](#真机) |
| `--visual-start-hold-s` | `real --visual`：开始下发前保持初始镜像位姿（秒，默认 0.5） |

## 运行指令

```bash
# xArm6 + Gripper G2：打印解析后的抓放运行时配置并退出
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j --print-config

# xArm6 + Gripper G2：抓放离线轨迹与碰撞检查（servo_j）
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j

# Lite6 + Lite6 Gripper：抓放物理仿真并打开查看器（servo_cartesian）
python examples/simulation/pick_place/run.py \
  --robot lite6 --mode sim --executor servo_cartesian --visual

# xArm6 + Bio Gripper G2：微孔板抓放物理仿真并打开查看器（默认 servo_cartesian）
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode sim --visual

# xArm6 + Bio Gripper G2：抓放离线轨迹与碰撞检查（支持 servo_j / servo_cartesian）
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode dry-run --executor servo_j
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode dry-run --executor servo_cartesian

# xArm6 + Robotiq 2F-85 / 2F-140：抓放物理仿真
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper robotiq_2f_85 --mode sim --executor servo_j
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper robotiq_2f_140 --mode sim --executor servo_cartesian

# Lite6 + Lite6 Gripper：使用 CPU 后端运行抓放物理仿真（无支持 GPU 时）
python examples/simulation/pick_place/run.py \
  --robot lite6 --mode sim --executor servo_cartesian --backend cpu

# xArm6 + Gripper G2：使用局部配置覆盖文件运行抓放离线轨迹检查
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j \
  --config examples/simulation/pick_place/runtime.example.yaml
```

## 覆盖配置

`runtime.example.yaml` 是严格的局部覆盖文件；未写出的机器人、几何、运动、安全和仿真值仍由 `assets/configs/runtime` 解析。示例将笛卡尔速度和加速度降为 0.10 m/s、0.5 m/s²。`--config` 对所有机型最后合并，其中的值也会覆盖机型自身调参（Lite6 抓放默认 0.12 m/s）。

## 真机

真实机械臂抓放部署请参见[真机操作与硬件校验](../../README_zh.md#真机操作与硬件校验)。
