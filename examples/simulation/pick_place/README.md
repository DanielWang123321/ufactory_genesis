# Pick-place

[中文](README_zh.md) · [Simulation index](../README.md) · [Examples guide](../../README.md)

Multi-robot pick-place in Genesis physics simulation or offline trajectory and collision check. Install the package and run commands from the repository root as described in [Prerequisites](../../README.md#prerequisites).

`examples/simulation/pick_place/run.py` delegates to the stable `ufactory-pick-place` console command. Both forms accept the same flags.

## Flags

| Flag | Values / notes |
|------|----------------|
| `--robot` | Default `xarm6`; accepts `robot_cli_choices()` (five families: `xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`, plus variants) |
| `--gripper` | Optional: `default` / `gripper_g2` / `bio_gripper_g2` / `lite6_gripper` / `robotiq_2f_85` / `robotiq_2f_140` / `vacuum_gripper` (`bio_gripper_g2`, `robotiq_2f_*`, and `vacuum_gripper` support `xarm5`, `xarm6`, `xarm7`, `uf850`; `bio_gripper_g2` runs the microplate task in `sim`, and `dry-run` / `sdk-sim` / `real` with `--executor servo_j` or `servo_cartesian`, where **both `sdk-sim` and `real` allow `xarm6` only** and reject other models before connecting; `vacuum_gripper` supports `dry-run` / `sdk-sim` / `real` with `--executor servo_j` or `servo_cartesian` (optional `--visual` empty-grasp mirror; no suction physics `sim`), hardware-validated on `xarm5` (plug-in hardware version 1); `robotiq_2f_*` runs on a real controller (`sdk-sim` / `real`) only as `robotiq_2f_85` on `xarm6`, validated on hardware with the 11 mm flange adapter; every other Robotiq combination is `sim` / `dry-run` only) |
| `--vacuum-hardware-version` | Optional: `1` (plug-in `TGPIO 0/1`, default) or `2` (contact `TGPIO 3/4`) for `--gripper vacuum_gripper` |
| `--mode` | `sim` (default, Genesis physics), `dry-run` (offline trajectory and collision check), `sdk-sim` / `real` (see [Real robot](#real-robot)) |
| `--executor` | `servo_j` (default) or `servo_cartesian` (Bio G2 defaults to `servo_cartesian` in `sim`, `servo_j` in other modes) |
| `--backend` | Optional: `cpu` / `gpu`; overrides `simulation.backend` (use `cpu` without a Genesis-supported GPU) |
| `--visual` | Optional: open the Genesis viewer in `sim` mode, or an async kinematic mirror viewer in `real` mode (Bio G2 runs as empty grasp without carrying the cube) |
| `--config` | Optional strict partial override YAML |
| `--print-config` | Print resolved runtime YAML and exit |
| `--report` | Optional trajectory check report path (JSON, including Bio G2 `sim`). In `sdk-sim`, or `real` with `servo_cartesian`, SDK simulation evidence is written beside it as `<name>_sdk_sim.json` (default `reports/sdk_sim_<robot_key>.json` when `--report` is omitted); `--sim-report` writes the `sim` execution report separately with no fallback to `--report` |
| `--csv` / `--sim-report` | `sim` only: per-step execution samples (CSV) / execution report (JSON) |
| `--position-mm` / `--speed-percent` / `--force-percent` | `sim` only: Gripper G2 / Robotiq command (target gap in mm, default 0; speed and force in %, default 50), overriding `simulation.g2.*` / `simulation.robotiq.*`; Bio G2: see the next row |
| `--speed-mm-s` / `--transport-speed-mm-s` | Bio G2 `sim` only: gripper speed in mm/s (default 200; or `--speed-percent`, not both), force via `--force-percent` (default 50), arm transport speed in mm/s (default 250), physics substeps from `simulation.substeps` (default `2`, overridable via `--config`). Bio G2 `sim` rejects `--calibration`, `--position-mm`, `--allow-approx-motion`, `--arm-servo-delay` and `--arm-feedforward`. Configuration override behavior: `--print-config` outputs the base resolved YAML (after `--config` and `--backend`) without Bio G2 trajectory-check derivation; the physics simulator reads `simulation.backend`, `simulation.substeps`, `simulation.show_viewer`, and F/T sensor assembly via `robot.urdf` (for example `assembly:bio_gripper_g2+ft_sensor_ai1500`; overriding `robot.ft_sensor` alone conflicts with the default `assembly:bio_gripper_g2` URDF) from `--config`; meanwhile, `bio_g2_safety_config` feeds remaining `safety.*`, `motion.*`, and `task.allowed_contacts` overrides from `--config` into trajectory checks, floors the four joint/Cartesian speed and acceleration limits using `scale = max(1.0, transport_speed_mm_s / 250.0)` (`joint_speed >= 2.0*scale`, `joint_acc >= 50.0*scale^2`, `cartesian_speed >= 0.35*scale`, `cartesian_acc >= 14.0*scale^2`), enforces `safety.min_collision_distance_m = 0.0005` (0.5 mm), and recomputes the final trajectory-check config `sha256` |
| `--allow-approx-motion` | Firmware-aligned DLS singularity avoidance (mirrors `set_allow_approx_motion(True)`); Genesis physics rate is derived automatically from F/T sensor presence (`250 Hz` without F/T, `200 Hz` with F/T) with unified `substeps = 2` |
| `--arm-servo-delay` / `--arm-feedforward` | `sim`: per-joint servo lag presets / `ArmController` gravity feedforward on `JointServoDrive` |
| `--ip` / `--calibration` / `--confirm-real` | Controller IP (or `XARM_IP`), per-unit kinematics YAML (required for `sdk-sim` / `real`) and real-motion confirmation; see [Real robot](#real-robot) |
| `--visual-start-hold-s` | `real --visual`: hold the initial mirror pose before streaming (s, default 0.5) |

## Commands

```bash
# xArm6 + Gripper G2: print resolved pick-place runtime YAML and exit
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j --print-config

# xArm6 + Gripper G2: offline trajectory and collision check (servo_j)
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j

# Lite6 + Lite6 Gripper: pick-place physics simulation with viewer (servo_cartesian)
python examples/simulation/pick_place/run.py \
  --robot lite6 --mode sim --executor servo_cartesian --visual

# xArm6 + Bio Gripper G2: microplate pick-place physics simulation with viewer (servo_cartesian by default)
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode sim --visual

# xArm6 + Bio Gripper G2: offline trajectory check (servo_j or servo_cartesian)
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode dry-run --executor servo_j
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode dry-run --executor servo_cartesian

# xArm6 + Robotiq 2F-85 / 2F-140: pick-place physics simulation
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper robotiq_2f_85 --mode sim --executor servo_j
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper robotiq_2f_140 --mode sim --executor servo_cartesian

# Lite6 + Lite6 Gripper: pick-place physics simulation on CPU backend (without a supported GPU)
python examples/simulation/pick_place/run.py \
  --robot lite6 --mode sim --executor servo_cartesian --backend cpu

# xArm6 + Gripper G2: offline trajectory check with partial configuration override
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j \
  --config examples/simulation/pick_place/runtime.example.yaml
```

## Configuration override

`runtime.example.yaml` is a strict partial override file. Omitted robot, geometry, motion, safety, and simulation values continue to resolve from `assets/configs/runtime`. The example lowers Cartesian speed and acceleration to 0.10 m/s and 0.5 m/s². `--config` is merged last for every robot, so its values also replace per-robot tuning (Lite6 pick-place defaults to 0.12 m/s).

## Real robot

For physical robot pick-place, see [Hardware & Real Robot](../../README.md#hardware--real-robot).
