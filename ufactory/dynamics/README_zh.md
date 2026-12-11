# `ufactory.dynamics` — xArm 动力学验证子包

[English](README.md)

动力学仿真校验、硬件力矩对比与报告的实现。命令用法见 [examples/README_zh.md](../../examples/README_zh.md#运动学与动力学仿真)，测试分档见 [CONTRIBUTING.md](../../CONTRIBUTING.md)。

## 模块职责

| 模块 | 职责 |
| --- | --- |
| `probe` | Genesis 场景构建；PD 持位采样（为维持目标关节角由 PD 控制器算出的关节力矩，含 armature + frictionloss 回读）；EE z 表；plane morph；静态力矩与路径碰撞探针。 |
| `reference` | Pinocchio 独立 CRBA + 重力 oracle 后端；armature 对齐质量辅助函数。 |
| `analysis` | L2a/L2b/L3a/L3b 静态分层（L2b oracle = `pd_hold_tau vs pin_G(q_actual)`）；URDF 动力学验证；力矩对比 / 分类 / `build_dynamics_sample`。 |
| `calibration` | 按 SN 绑定的逐台关节动力学标定：加载 friction/damping（可选 armature）覆盖，叠加到 `assets/configs/runtime/robots/*.yaml` 名义参数后统一注入 Genesis。 |
| `report` | `DynamicsRunConfig` / `GenesisDynamicsSample` / `DynamicsSample` / `ValidationStatus`；JSONL/CSV 报告写入、读取、对比；仿真/运行时常量。 |
| `plot` | 硬件报告逐关节力矩图（Genesis 理论值 vs SDK 采样均值）。 |
| `poses` | 运行时验证姿态；默认姿态由 `assets/configs/dynamics_validation_pose.yaml` 加载并展开。 |
| `__init__` | 导出报告与验证状态数据模型（`__all__`）。 |

CLI 实现位于 `ufactory.cli.dynamics`：`dynamics-sim-check`、`dynamics-sim-collision-check`、`dynamics-hardware-check`、`dynamics-report-compare`。

## 报告 schema v4

`run_config.version = "4"`。CSV/JSONL 主判定字段使用显式单位命名：

- `torque_l2_err_nm = sqrt(sum((genesis_tau_nm - sdk_tau_mean_nm)^2))`。
- 每关节字段：`genesis_tau_J{i}_nm`、`sdk_tau_mean_J{i}_nm`、`abs_err_J{i}_nm`、`rel_err_J{i}`。
- `status_reason`、`worst_joint`、`worst_abs_err_nm` 用于快速定位失败关节。
- L2/L3 静态层作为诊断字段保留；默认不影响 Overall，除非启用 `--strict-static`。

默认输出按机械臂身份归档：
`reports/dyn_ver_<SN或robot_key>/<YYYYMMDD_HHMM>/dyn_ver_<SN或robot_key>_<YYYYMMDD_HHMMSS>.*`。
硬件报告额外生成同名 `_torque.png`。

`read_report_records` 版本感知：CSV 读 `schema_version` 列，JSONL 读 `run_config.version`；v1–v3 旧报告仍可解析并用于 `compare_report_records`。新写入始终为 v4。
