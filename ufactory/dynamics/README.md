# `ufactory.dynamics` — xArm dynamics validation

[中文](README_zh.md)

Implementation of dynamics simulation checks, hardware torque comparison and reports. For command usage see [examples/README.md](../../examples/README.md#kinematics--dynamics-simulation); for test tiers see [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Modules

| Module | Responsibility |
| --- | --- |
| `probe` | Genesis scene construction; PD hold sampling (joint torques computed by the PD controller to hold target joint angles, with armature + frictionloss readback); EE z table; plane morph; static torque and path collision probes. |
| `reference` | Independent Pinocchio CRBA + gravity oracle backend; armature-aligned mass helpers. |
| `analysis` | L2a/L2b/L3a/L3b static layers (L2b oracle = `pd_hold_tau vs pin_G(q_actual)`); URDF dynamics validation; torque comparison / classification / `build_dynamics_sample`. |
| `calibration` | Serial-bound per-unit joint dynamics calibration: loads friction/damping (optional armature) overrides, layers them on the nominal parameters in `assets/configs/runtime/robots/*.yaml`, and injects the result into Genesis. |
| `report` | `DynamicsRunConfig` / `GenesisDynamicsSample` / `DynamicsSample` / `ValidationStatus`; JSONL/CSV report writing, reading and comparison; simulation/runtime constants. |
| `plot` | Per-joint torque plot for hardware reports (Genesis theory vs SDK sample mean). |
| `poses` | Runtime validation poses; defaults are loaded and expanded from `assets/configs/dynamics_validation_pose.yaml`. |
| `__init__` | Exports report and validation-status data models (`__all__`). |

CLI implementations live in `ufactory.cli.dynamics`: `dynamics-sim-check`, `dynamics-sim-collision-check`, `dynamics-hardware-check`, `dynamics-report-compare`.

## Report schema v4

`run_config.version = "4"`. Primary CSV/JSONL verdict fields carry explicit units:

- `torque_l2_err_nm = sqrt(sum((genesis_tau_nm - sdk_tau_mean_nm)^2))`.
- Per-joint fields: `genesis_tau_J{i}_nm`, `sdk_tau_mean_J{i}_nm`, `abs_err_J{i}_nm`, `rel_err_J{i}`.
- `status_reason`, `worst_joint` and `worst_abs_err_nm` locate the failing joint quickly.
- L2/L3 static layers are kept as diagnostic fields; they do not affect Overall unless `--strict-static` is set.

Default output is archived per robot identity:
`reports/dyn_ver_<SN or robot_key>/<YYYYMMDD_HHMM>/dyn_ver_<SN or robot_key>_<YYYYMMDD_HHMMSS>.*`.
Hardware reports also write a same-named `_torque.png`.

`read_report_records` is version-aware: CSV reads the `schema_version` column, JSONL reads `run_config.version`; v1–v3 reports still parse and work with `compare_report_records`. New reports are always written as v4.
