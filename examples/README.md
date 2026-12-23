# Task-oriented examples

[中文](README_zh.md)

## Prerequisites

Validated with Python 3.12/3.13/3.14 and Genesis World 1.7.0, the minimum Genesis version is 1.4.2. Versions >= 1.4.2 other than 1.7.0 warn once and run against runtime hook checks. See the [version policy](../ROADMAP.md).

The `ufactory` library, bundled URDF/mesh assets, and non-repo console scripts can be installed directly from [PyPI](https://pypi.org/project/ufactory-genesis/) (`pip install ufactory-genesis` after pre-installing `torch>=2.8`; runtime caches write to `~/.cache/ufactory_genesis`). Note the following wheel limitations:

- `project-check` requires a full source checkout for every mode except `evidence-summary`.
- When running `ufactory-gen-kinematics-params` from a wheel install, pass `--output-dir <writable-dir>` so exported calibration YAML does not attempt to write inside `site-packages`.
- Running the `examples/` scripts below or using excluded vendor CAD camera meshes (`gemini_305`, `zed_x_nano`) also requires a source checkout:

1. Clone this repository and run commands from the repository root.
2. Pre-install `torch>=2.8` matching your platform (Python 3.14 requires `>=2.9`; Apple Metal requires `>=2.12`; validated baseline `torch==2.15.0`), then install in editable mode:

```bash
git clone https://github.com/xArm-Developer/ufactory_genesis.git
cd ufactory_genesis

# Pre-install PyTorch for your platform (see https://pytorch.org/get-started/locally/):
#   pip install "torch>=2.8"                                                    # default PyPI CUDA build (driver >= 580 for cu132)
#   pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128  # CUDA 12.x drivers (< 580)
#   pip install "torch>=2.8" --index-url https://download.pytorch.org/whl/cpu     # CPU-only / no supported GPU
pip install -e .

# Optional:
#   pip install -e ".[rl]"    # Task-agnostic RL adapters and runners (validated on Linux/NVIDIA; --backend cpu supported; rsl-rl-lib>=5.5.0,<6, stable-baselines3>=2.4,<3)
#   pip install -e ".[real]"  # xArm SDK + matplotlib for physical robot, sdk-sim, and hardware torque plots
```

The base installation includes `genesis-world>=1.4.2`, `mujoco>=4.0.0`, and `trimesh>=4.8.2`, and does not declare `torch` (matching `genesis-world` upstream); pre-install a compatible `torch>=2.8` build in the target environment before running `pip install -e .`. `torch==2.10.0` (cu128) is the CUDA 12 build validated here but has known advisories (PYSEC-2025-194, PYSEC-2026-139; fixed in 2.13.0), and 2.15.0 has no CUDA 12 build; `torch==2.13.0` from the `cu129` index has no known advisories but is not validated here.

Pick-place and packaging run the MuJoCo `SafetyGate` collision preflight in every mode (including `sim` and Bio G2 `sim`), and `mujoco` is installed by default with native wheels across Linux, macOS, and Windows.

3. Cache directory rules differ between standard simulation and RL examples:
   - **Standard simulation & viewers (`ufactory.simulation`)**: automatically initialize the 6 unset cache variables (`NUMBA_CACHE_DIR`, `GS_CACHE_FILE_PATH`, `QD_OFFLINE_CACHE_FILE_PATH`, `CUDA_CACHE_PATH`, `__GL_SHADER_DISK_CACHE_PATH`, `MPLCONFIGDIR`) under `~/.cache/ufactory_genesis` (honoring `UFACTORY_CACHE_DIR`, `XDG_CACHE_HOME`, and Windows `LOCALAPPDATA`), preserving any pre-set non-empty environment variables.
   - **RL examples (moved to [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples))**: `ufactory.training.runtime.configure_runtime` defaults to project-local `.cache/rl/reach` and `.cache/rl/pick_place` (overridable via `REACH_CACHE_DIR` / `PICK_PLACE_CACHE_DIR` inside the repository root) and **overwrites (`override=True`) 8 cache variables** (the 6 above plus `XDG_CACHE_HOME` and `TORCH_HOME`), while setting `PYTHONDONTWRITEBYTECODE=1`. Pre-set shell cache variables do not override RL entries.

   To override `NUMBA_CACHE_DIR` explicitly for standard simulation:

```bash
# Linux / macOS
export NUMBA_CACHE_DIR=~/.cache/numba

# Windows PowerShell
# $env:NUMBA_CACHE_DIR="$env:USERPROFILE\.cache\numba"
```

4. Supported `--robot` keys: `xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`.

5. **Windows / no supported GPU:** install `torch>=2.8` (Python 3.14 requires `>=2.9`) from the CPU index (`--index-url https://download.pytorch.org/whl/cpu`) first, then `pip install -e .`. Pass `--backend cpu` on visualization, pick-place, packaging, `verify_robot.py`, and `dynamics-sim-check` / `dynamics-hardware-check` commands (do not rely on GPU auto-fallback when an unsupported card still enumerates under CUDA). All of them default to `gpu` while FK/IK verification defaults to `cpu`. The migrated RL examples (`reach` and `pick_place` in [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples)) also support explicit `--backend cpu`, though full-scale RL training still recommends Linux/NVIDIA GPUs.

6. **Windows, viewer exits with no error:** if `view_robot.py` returns to the prompt with no window after `Building visualizer...`:

```powershell
$env:MKL_THREADING_LAYER = "SEQUENTIAL"
python examples/visualization/view_robot.py --robot xarm6
```

Permanent: `conda env config vars set MKL_THREADING_LAYER=SEQUENTIAL -n <env>`. `--headless` is unaffected.

Public directories in this release:

| Directory | Purpose |
|---|---|
| `visualization/` | GLB robot and tool viewers; see [Visualization](#visualization) |
| `kinematics/` | FK/IK / robot verification wrappers; see [Kinematics & Dynamics Simulation](#kinematics--dynamics-simulation) |
| `simulation/` | Trajectory-controlled task simulations ([pick-place](simulation/pick_place/README.md), [packaging](simulation/packaging/README.md)); see [simulation index](simulation/README.md) |

RL and Sim2Real examples moved to [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples).

## Supported robots and end effectors

| Robot | End effectors | Camera stand compatibility | Sim & preflight | Real packaging |
|---|---|---|---|---|
| `xarm5` | Gripper G2, Bio Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper | Bare arm, Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper (not Bio Gripper G2) | Yes | — |
| `xarm6` | Gripper G2, Bio Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper | Bare arm, Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper (not Bio Gripper G2) | Yes | Gripper G2 |
| `xarm7` | Gripper G2, Bio Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper | Bare arm, Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper (not Bio Gripper G2) | Yes | — |
| `uf850` | Gripper G2, Bio Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper | Bare arm, Gripper G2, Robotiq 2F-85, Robotiq 2F-140, Vacuum Gripper (not Bio Gripper G2) | Yes | — |
| `lite6` | Lite6 Gripper, Lite6 Vacuum Gripper | Bare arm, Lite6 Gripper, Lite6 Vacuum Gripper | Yes | Lite6 Gripper |

All robots accept the [camera stand](../assets/urdf/mounts/camera_stand/README.md) (alone or with one depth camera looking along the tool axis), which moves the end effector and its TCP 3 mm along the tool axis:

| Accessory key | Name | Notes |
|---|---|---|
| `camera_stand` | [Camera Stand](../assets/urdf/mounts/camera_stand/README.md) | 3 mm aluminium stand (48 g) |
| `d405` | [Intel RealSense D405](../assets/urdf/cameras/d405/README.md) | Stand + D405 short-range stereo depth camera (58 g) |
| `d435` | [Intel RealSense D435](../assets/urdf/cameras/d435/README.md) | Stand + D435 stereo depth camera (75 g) |
| `gemini_305` | [Orbbec Gemini 305](../assets/urdf/cameras/gemini_305/README.md) | Stand + Gemini 305 stereo depth camera (68 g; source checkout only, excluded from PyPI wheels) |
| `zed_x_nano` | [Stereolabs ZED X Nano](../assets/urdf/cameras/zed_x_nano/README.md) | Stand + ZED X Nano stereo camera (75 g; source checkout only, excluded from PyPI wheels) |

- Configuration URDF references: `assembly:gripper_g2+d435`, `assembly:gripper_g2+ft_sensor_ai1500+d435`, `assembly:lite6_gripper+d435`, `assembly:bare+ft_sensor_ai1500`, `assembly:bare+camera_stand`, `assembly:bare+mounting_plate`, or `assembly:gripper_g2+d435+mounting_plate`.
- Real packaging details: [Hardware & Real Robot](#hardware--real-robot). G2 simulations use `g2_calibrated_v1`; see the [pick-place RL guide](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/pick_place/README.md) for training and the current v5 checkpoint contract (`cartesian_and_g2_gap_delta_v5`; Reach remains v3).

`xarm5`, `xarm6`, `xarm7`, and `uf850` also accept the [AI1500 six-axis force/torque sensor](../assets/urdf/accessories/ft_sensor_ai1500/README.md) directly on the tool flange (`+58.6 mm` along flange `+Z`, `0.6 kg`), below any camera stand, adapter, or end effector.

All robots also accept their official aluminium mounting plate (mounted below `link_base`, top face at `z = 0`, keeping kinematics unchanged):

| Mounting plate | Robots | Envelope (mm) | Standalone `--tool` |
|---|---|---|---|
| [xArm Mounting Plate](../assets/urdf/mounts/xarm_mounting_plate/README.md) | `xarm5`, `xarm6`, `xarm7` | `136 × 185 × 8` | `xarm_mounting_plate` |
| [UF850 Mounting Plate](../assets/urdf/mounts/uf850_mounting_plate/README.md) | `uf850` | `190 × 260 × 10` | `uf850_mounting_plate` |
| [Lite 6 Mounting Plate](../assets/urdf/mounts/lite6_mounting_plate/README.md) | `lite6` | `130 × 190 × 5` | `lite6_mounting_plate` |

## Visualization

```bash
# xArm6 bare arm static view
python examples/visualization/view_robot.py --robot xarm6

# xArm6 + Gripper G2 static view (fixed open pose)
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2

# xArm6 + Gripper G2 open/close demo
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --gripper-demo

# xArm6 + Robotiq 2F-85 / 2F-140 open/close demo (automatically mounts the 11 mm robotiq_mounting adapter)
python examples/visualization/view_robot.py --robot xarm6 --gripper robotiq_2f_85 --gripper-demo
python examples/visualization/view_robot.py --robot xarm6 --gripper robotiq_2f_140 --camera d435 --gripper-demo

# UF850 + Bio Gripper G2 static view (fixed open pose)
python examples/visualization/view_robot.py --robot uf850 --gripper bio_gripper_g2

# xArm6 + Bio Gripper G2 open/close demo
python examples/visualization/view_robot.py --robot xarm6 --gripper bio_gripper_g2 --gripper-demo

# xArm6 + Vacuum Gripper static view
python examples/visualization/view_robot.py --robot xarm6 --gripper vacuum_gripper

# xArm6 + camera stand + ZED X Nano + Gripper G2 open/close demo
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --gripper-demo --camera zed_x_nano

# UF850 + camera stand + D435 + Vacuum Gripper static view
python examples/visualization/view_robot.py --robot uf850 --gripper vacuum_gripper --camera d435

# Lite6 + Lite6 Gripper open/close demo
python examples/visualization/view_robot.py --robot lite6 --gripper lite6_gripper --gripper-demo

# Lite6 + camera stand + D435 + Lite6 Gripper open/close demo
python examples/visualization/view_robot.py --robot lite6 --gripper lite6_gripper --gripper-demo --camera d435

# Lite6 + Lite6 Vacuum Gripper static view
python examples/visualization/view_robot.py --robot lite6 --gripper lite6_vacuum_gripper

# xArm6 + Gripper G2 + D435 + mounting plate
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --camera d435 --mounting-plate

# xArm6 + AI1500 F/T sensor + D435 + Gripper G2
python examples/visualization/view_robot.py --robot xarm6 --ft-sensor --gripper gripper_g2 --camera d435 --gripper-demo

# Standalone tool, adapter, F/T sensor, and mounting-plate preview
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

`view_robot.py` flags:

| Flag | Meaning |
|------|---------|
| `--robot` | Profile key or variant (`default: xarm6`) |
| `--gripper` | Optional end-effector combo: `gripper_g2` / `bio_gripper_g2` / `robotiq_2f_85` / `robotiq_2f_140` / `vacuum_gripper` / `lite6_gripper` / `lite6_vacuum_gripper` (bare arm when omitted) |
| `--camera` | `camera_stand`, `d405`, `d435`, `gemini_305` or `zed_x_nano`: the camera stand, alone or with that camera (`gemini_305` / `zed_x_nano` require a source checkout; all robots; bare arm or any end effector except `--gripper bio_gripper_g2`) |
| `--ft-sensor` | Mount `ft_sensor_ai1500` on the tool flange (`xarm5`, `xarm6`, `xarm7`, `uf850`; optional value defaults to `ft_sensor_ai1500`) |
| `--mounting-plate` | Mount the robot's official aluminium mounting plate below `link_base` |
| `--gripper-demo` | Cycle open/close with a 0.5 s hold after reaching each endpoint (requires `--gripper {gripper_g2,robotiq_2f_85,robotiq_2f_140,lite6_gripper,bio_gripper_g2}`) |
| `--position-mm` / `--speed-percent` / `--force-percent` | `--gripper-demo` settings for Gripper G2, Robotiq and Bio Gripper G2: closed target in mm (Gripper G2 0–84, Robotiq 2F-85 / 2F-140 0–85 / 0–140, Bio Gripper G2 71–150; default the smallest gap), speed 0–100 % and force 1–100 % (default 50) |
| `--speed-mm-s` | Bio Gripper G2 `--gripper-demo` speed (41.67–333.33 mm/s; overrides `--speed-percent`) |
| `--pd` | Smooth joint-motion demo (~0.873 rad/s), visual only |
| `--show-tcp` | Red flange TCP marker (hidden by default) |
| `--show-base-axes` | Temporary robot-base RGB axes at the origin (X red, Y green, Z blue) |
| `--diagnose` | Headless STL/GLB link-pose diagnostic of the arm; accepts `--gripper`, `--camera`, `--ft-sensor` and `--mounting-plate` |
| `--headless` | No viewer window (`--pd`, `--show-tcp` and `--show-base-axes` need the window) |
| `--backend` | `cpu` / `gpu` (default `gpu`; use `cpu` without a supported GPU) |

`view_tool.py` accepts `--tool {gripper_g2,robotiq_2f_85,robotiq_2f_140,robotiq_mounting,ft_sensor_ai1500,bio_gripper_g2,lite6_gripper,vacuum_gripper,lite6_vacuum_gripper,xarm_mounting_plate,uf850_mounting_plate,lite6_mounting_plate}`, `--headless`, `--backend`, and calibrated gripper tuning flags (`--position-mm`, `--speed-percent`, `--force-percent`, plus `--speed-mm-s` for `bio_gripper_g2`).

## Kinematics & Dynamics Simulation

```bash
# xArm6 offline URDF, FK, and PD control sanity check (no controller)
python examples/kinematics/verify_robot.py --robot xarm6

# xArm6 dynamics simulation check (default poses + 5 random poses)
dynamics-sim-check --robot xarm6 --random-count 5
```

> For FK/IK comparison against a physical controller or hardware dynamics verification, see [Hardware & Real Robot](#hardware--real-robot).

## Pick-place

Multi-robot pick-place in Genesis physics simulation or offline preflight. Flags, more commands, and the configuration overlay are in the [pick-place guide](simulation/pick_place/README.md).

```bash
# xArm6 + Gripper G2: offline trajectory and collision preflight (servo_j)
python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode dry-run --executor servo_j

# Lite6 + Lite6 Gripper: pick-place physics simulation with viewer (servo_cartesian)
python examples/simulation/pick_place/run.py \
  --robot lite6 --mode sim --executor servo_cartesian --visual
```

## Packaging Showcase Simulation

Multi-robot box packing with trajectory control. Flags and more commands are in the [packaging guide](simulation/packaging/README.md).

```bash
# xArm6 + Gripper G2: 1-cycle packaging physics simulation with viewer (servo_j)
python examples/simulation/packaging/run.py \
  --robot xarm6 --mode sim --executor servo_j --visual
```

## Reinforcement Learning

Simulation RL and Sim2Real examples now live in [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples) (validated on Linux/NVIDIA GPUs; `--backend cpu` also supported):

1. [Reach](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/reach/README.md): multi-robot (`xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`) bare-arm reaching, with a 5 mm success threshold.
2. [Pick & Place](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/pick_place/README.md): xArm6 + Gripper G2 transfers a cube to a tabletop target.
3. [Sim2Real Pick & Place](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/sim2real_pick_place/README.md): xArm6 + Gripper G2 + RealSense D435 force-free Asymmetric PPO box packing.

See the [RL index](https://github.com/DanielWang123321/ufactory_genesis_examples/blob/main/examples/rl/README.md) for training and inference. The packaging showcase above uses trajectory control.

## Hardware & Real Robot

> [!CAUTION]
> **Safety Requirements**:
> 1. Requires the real hardware extra: `pip install -e ".[real]"` (includes `xarm-python-sdk` and `matplotlib`).
> 2. Physical motion carries collision and equipment damage risks. Every physical motion command, as well as `dynamics-hardware-check` (including read-only `--hold-current-only`), requires `--confirm-real`.
> 3. **Pick-place and packaging**: both `sdk-sim` and `real` modes require exact per-unit kinematics calibration (`--calibration`) and run MuJoCo `SafetyGate` collision preflight; omitting `--calibration`, or omitting `--confirm-real` in `real`, rejects before connection. Real pick-place and packaging commands are strictly capped at **1 cycle**.
> 4. **Dynamics verification (`dynamics-hardware-check`)**: does not take `--calibration` (auto-resolves per-unit kinematics YAML from the controller serial number or accepts `--nominal-urdf`) and uses URDF/path/tool-z checks instead of `SafetyGate`; it supports multiple poses (`--poses`, `--include-stress`) and repetitions (`--repeats`).

Per-unit calibration (`--calibration`): `ufactory-gen-kinematics-params --ip <ip>` identifies the unit's kinematics from the controller FK (read-only queries) and writes `assets/urdf/robots/<robot>/kinematics/user/<robot>_kinematics_<suffix>.yaml` by default (suffix: last 6 SN characters by default; git-ignored). From a wheel install or read-only tree, pass `--output-dir <writable-dir>` (and pass the exported file to `--calibration`). It writes nothing when held-out validation exceeds 1 mm / 0.5°. See [ROADMAP.md](../ROADMAP.md#current-entry-points).

### 1. Inspection Commands (Joints Do Not Move)

FK/IK verification is read-only: it only queries the controller and leaves its state, mode, and settings unchanged. On `xarm-python-sdk < 1.18.15`, it refuses while the controller reports error 1–17 because older SDK versions stop updating `tcp_offset`.

```bash
# xArm6: compare Genesis URDF FK against physical controller SDK
python examples/kinematics/verify_fk.py --robot xarm6 --ip <ip>

# Lite6: compare Genesis URDF IK against physical controller SDK
python examples/kinematics/verify_ik.py --robot lite6 --ip <ip>
```

The commands below run in controller simulation mode. They need a controller with no active error (`error_code == 0`); they enable the motors if not already enabled, switch simulation mode on, and switch it off on exit. TCP offset and load are never written. `dynamics-sim-collision-check` reads the controller settings back on exit and returns non-zero if any changed.

```bash
# xArm6: self-collision check across preset test poses
dynamics-sim-collision-check --robot xarm6 --ip <ip>

# Lite6 + Lite6 Gripper: packaging controller-internal simulation (sdk-sim, joints do not move)
python examples/simulation/packaging/run.py \
  --robot lite6 --mode sdk-sim --executor servo_cartesian \
  --ip <ip> --calibration path/to/exact.yaml

# xArm6 + Bio Gripper G2: pick-place controller-internal simulation (sdk-sim, servo_j or servo_cartesian)
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode sdk-sim --executor servo_j \
  --ip <ip> --calibration path/to/exact.yaml
python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode sdk-sim --executor servo_cartesian \
  --ip <ip> --calibration path/to/exact.yaml
```

### 2. Physical Motion Commands (Drives Robot & Gripper)

Sends actual trajectory and servo setpoints to physical hardware:

> [!WARNING]
> **Dynamics verification (`dynamics-hardware-check`) prerequisites and controller changes**:
>
> - Remove any end effector / payload (**bare flange required**) and clear controller `tcp_offset` before running `dynamics-hardware-check` (and `observe-hold-current`).
> - `RealRobotSession.configure_for_dynamics()` switches to position mode and writes controller gravity direction `[0, 0, -1]`, `tcp_load` `0` kg, and torque reporting mode `0` (Nm).
> - Disconnecting does **not** automatically restore these controller settings; restore payload and TCP offset settings manually before remounting an end effector.

```bash
# xArm6: move physical robot to validation poses and compare joint torques (requires --confirm-real)
dynamics-hardware-check --robot xarm6 --ip <ip> --confirm-real

# xArm6 + Gripper G2: real pick-place motion (requires per-unit calibration + --confirm-real)
XARM_IP=<ip> python examples/simulation/pick_place/run.py \
  --robot xarm6 --mode real --executor servo_j \
  --calibration path/to/exact.yaml --confirm-real

# xArm6 + Bio Gripper G2: real empty pick-place motion (servo_j or servo_cartesian, optional --visual mirror; requires per-unit calibration + --confirm-real)
XARM_IP=<ip> python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode real --executor servo_j --visual \
  --calibration path/to/exact.yaml --confirm-real
XARM_IP=<ip> python examples/simulation/pick_place/run.py \
  --robot xarm6 --gripper bio_gripper_g2 --mode real --executor servo_cartesian \
  --calibration path/to/exact.yaml --confirm-real

# Lite6 + Lite6 Gripper: real packaging motion (enabled for xArm6 + Gripper G2 and Lite6 + Lite6 Gripper; requires per-unit calibration + --confirm-real)
XARM_IP=<ip> python examples/simulation/packaging/run.py \
  --robot lite6 --mode real --executor servo_j \
  --calibration path/to/exact.yaml --confirm-real
```

> Packaging `--mode real` on xArm5, xArm7, and UF850 aborts before connecting until real gripper support is enabled. Real pick-place and packaging never loop.
