# Packaging Showcase Simulation

[中文](README_zh.md) · [Simulation index](../README.md) · [Examples guide](../../README.md)

Multi-robot box packing with trajectory control, in Genesis physics simulation or offline trajectory check. Install the package and run commands from the repository root as described in [Prerequisites](../../README.md#prerequisites).

`examples/simulation/packaging/run.py` delegates to `ufactory-packaging-showcase`.

The cube is released 50 mm above the box rim and falls naturally. GPU regressions
allow rebound and require its final collision bounds to remain inside the box
(1 mm contact tolerance), rather than within 25 mm of the target center.
Grasp, transport, release and return-home checks remain in place.

## Flags

| Flag | Values / notes |
|------|----------------|
| `--robot` | Default `xarm6`; all five families supported in sim / dry-run |
| `--gripper` | Optional: `default` / `gripper_g2` / `lite6_gripper` / `robotiq_2f_85` / `robotiq_2f_140` (`robotiq_2f_*`: `sim` / `dry-run` only; Robotiq on a real controller is validated only for pick-place with `robotiq_2f_85` on `xarm6`) |
| `--mode` | `sim` (default, Genesis physics), `dry-run` (offline trajectory check), `sdk-sim` / `real` (see [Real robot](#real-robot)) |
| `--executor` | Default `servo_j`; also `servo_cartesian` |
| `--backend` | Optional: `cpu` / `gpu`; same meaning as [pick-place](../pick_place/README.md#flags) |
| `--cycles N` | Exact simulation cycle count (default 1) |
| `--playback-speed` | Simulation playback multiplier (`>1` is faster) |
| `--table-height` | Simulation display height only; base-frame geometry unchanged |
| `--visual` | Optional: hold the final viewer frame |
| `--config` / `--print-config` / `--report` | Same roles as [pick-place](../pick_place/README.md#flags); SDK evidence defaults to `reports/sdk_sim_<robot>_packaging.json` |
| `--csv` / `--sim-report` | `sim` only: per-step execution samples (CSV) / execution report (JSON) |
| `--position-mm` / `--speed-percent` / `--force-percent` | `sim` only: Gripper G2 / Robotiq command (target gap in mm, default 0; speed and force in %, default 50), overriding `simulation.g2.*` / `simulation.robotiq.*` |
| `--allow-approx-motion` / `--arm-servo-delay` / `--arm-feedforward` | Same as [pick-place](../pick_place/README.md#flags) |
| `--calibration` | Optional (`sim` / `dry-run`) / required (`sdk-sim` / `real`): per-unit kinematics calibration YAML |
| `--ip` / `--confirm-real` | `sdk-sim` / `real`; see [Real robot](#real-robot) |

## Commands

```bash
# xArm6 + Gripper G2: 1-cycle packaging physics simulation with viewer (servo_j)
python examples/simulation/packaging/run.py \
  --robot xarm6 --mode sim --executor servo_j --visual

# xArm6 + Gripper G2: 1-cycle packaging physics simulation on CPU backend
python examples/simulation/packaging/run.py \
  --robot xarm6 --mode sim --executor servo_j --backend cpu

# xArm6 + Robotiq 2F-85 / 2F-140: 1-cycle packaging physics simulation
python examples/simulation/packaging/run.py \
  --robot xarm6 --gripper robotiq_2f_85 --mode sim --executor servo_j
python examples/simulation/packaging/run.py \
  --robot xarm6 --gripper robotiq_2f_140 --mode sim --executor servo_j

# Lite6 + Lite6 Gripper: 3-cycle packaging physics simulation regression
python examples/simulation/packaging/run.py \
  --robot lite6 --mode sim --executor servo_j --cycles 3

# xArm7 + Gripper G2: packaging offline trajectory and collision check
python examples/simulation/packaging/run.py \
  --robot xarm7 --mode dry-run --executor servo_j

# xArm6 + Gripper G2: packaging physics simulation with partial configuration override
python examples/simulation/packaging/run.py \
  --robot xarm6 --mode sim --executor servo_j \
  --config examples/simulation/packaging/runtime.example.yaml
```

## Real robot

`sdk-sim` and `real` modes are covered in [Hardware & Real Robot](../../README.md#hardware--real-robot). Real packaging is enabled for xArm6 + Gripper G2 and Lite6 + Lite6 Gripper.
