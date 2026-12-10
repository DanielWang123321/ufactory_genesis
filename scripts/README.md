# scripts/

仅包含维护者发版与 CI 辅助工具；面向用户的校准、诊断与抓放命令行工具已统一收口为可安装的 console scripts（见 [ROADMAP.md](../ROADMAP.md#current-entry-points)）。资产 vendor / relocalize 流水线属于内部维护材料，不随公开面发布；机械臂与末端组合 URDF 由 `ufactory.robots.assembly` 运行时生成，不再提供生成脚本。

## 用户 console scripts（原 `scripts/` 脚本已迁入 `ufactory.cli`）

| 命令 | 入口函数 | 用途 |
|------|----------|------|
| `ufactory-gen-kinematics-params --ip <ip>` | `ufactory.cli.kinematics_export:main` | 从控制器 FK 辨识逐台运动学 YAML（严格 schema v1；支持 `XARM_IP`、`--kinematics-suffix`、`--output-dir`、`--force`）；只读查询，用 100 组未参与辨识的位姿校验，超过 1 mm / 0.5° 不写文件；`xarm-python-sdk < 1.18.15` 下控制器报错误码 1–17 时拒绝（旧版 SDK 不更新 `tcp_offset`） |
| `ufactory-ft-sensor-check <subcmd> --robot xarm6 --ip <ip>` | `ufactory.cli.ft_sensor:main` | 六维力矩传感器真机诊断与验证（`enable` / `disable` 开关采样，`status` 只读查配置/实时力，`zero` 静止置零，`identify-load` / `admittance-test` / `force-test` 需 `--confirm-real`；支持 `XARM_IP`） |
| `observe-hold-current --confirm-real --robot xarm6 --ip <ip>` | `ufactory.cli.observe:main` | 维护者真机 hold 电流/力矩时间序列观察；驱动真机，必须传 `--confirm-real`；连接后先用控制器 FK 检查目标位姿 TCP 在安装面以上（z > 0；控制器未设 TCP 偏移时跳过），未通过即退出 |

## 维护者脚本

| 脚本 | 模块 | 用途 |
|------|------|------|
| `export_release_evidence_summary.py` | `ufactory.quality.evidence_summary` | 从本地 `project-check` JSON 报告生成脱敏 Release 附件摘要 |
