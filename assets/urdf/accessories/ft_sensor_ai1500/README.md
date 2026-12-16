# UFACTORY 6-Axis Force/Torque Sensor (AI1500)

[中文](README_zh.md)

UFACTORY AI1500 six-axis force/torque sensor for the **xArm5 / xArm6 / xArm7 / UF850** tool flange (`flange: xarm`, ISO 9409-1-50-4-M6; **not compatible with Lite 6**).

## Mechanical & Inertial Parameters

Frame `ft_sensor_ai1500`, origin at the arm tool flange centre (`z = 0`, `+Z` outward).

- **Default TCP offset (official)**: `[0, 0, 58.6, 0, 0, 0]` (mm / deg; downstream parts mount on the `+58.6 mm` output face and add to this offset)
- **TCP payload & CoG (official)**: `0.6 kg`, CoG `[0, 0, 22]` mm (including mounting hardware)
- **Outer envelope (from STEP)**: `Ø77.6 mm`, `z ∈ [-5.0, +58.6] mm` (bottom locating spigot to `-5.0 mm`; mounting skirt `-3.0…0 mm`)
- **URDF approximate inertia** (uniform cylinder `R = 38.8 mm`, `H = 63.6 mm`, unmeasured): `ixx = iyy = 0.000428064`, `izz = 0.000451632 kg·m²`, off-diagonals `0`
- **URDF reference frames**: `ft_sensor_ai1500_flange_mount` (`z = 0`), `ft_sensor_ai1500_output` and `ft_sensor_ai1500_measurement` (`z = +58.6 mm`)

## Stacking Order

Because the AI1500 bottom skirt (`r ∈ [31.5, 38.8] mm`, `z ∈ [-3.0, 0.0] mm`) wraps around the arm flange, the camera stand cannot sit below the sensor. Downstream parts always stack onto `ft_sensor_ai1500_output` in this order:

`arm flange -> ft_sensor_ai1500 (+58.6 mm) -> [camera_stand (+3.0 mm) + camera] -> [robotiq_mounting (+11.0 mm)] -> end_effector`

> **Real-robot note**: When mounting a camera stand/camera downstream of the AI1500, its mass is supported by the sensor and included during `iden_ft_sensor_load_offset`; secure the camera cable to minimize tugging disturbances.

## Sensor Specifications (Reference)

- **Sampling rate**: `200 Hz`
- **Rated range**: `±400 N` (`Fx/Fy/Fz`), `±20 N·m` (`Tx/Ty/Tz`)
- **Overload limit**: `±600 N`, `±30 N·m`
- **Resolution**: `0.4 N` (force), `0.01 N·m` (torque)

## Hardware Verification & Stationary Observations

### Bare-Sensor Functional Verification (`xArm6`, controller `v2.8.2`, AI1500 `v1.1.1`)

- **Verified via `ufactory-ft-sensor-check` (formerly `scripts/ft_sensor_check.py`)**: bare-sensor communication, `enable`/`disable`, SN/firmware readback, stationary zeroing (before/after external-wrench check; not a timed noise-floor measurement), admittance hold (`ft_mode=1`), and constant-force mode (`ft_mode=2`, `coord=TOOL`, `f_ref=-2 N`).
- **Verified via additional real-robot SDK checks**: `±45°` `J5` tilt gravity sign convention (external force applied to distal flange in tool frame, `+Z` outward; bare distal cap equivalent mass `~154 g` estimated from gravity deltas) and constant-force closed-loop motion sign/gain (`f_ref=-2 N`, `kp=0.005` moved along tool `-Z` at `~2.0 mm/s`).
- **Pending**: mounted-tool payload identification (`identify-load`, which requires a non-trivial external payload downstream of the sensor) and dynamic inertia calibration.

### Stationary Hold Observations (`xArm7`, controller `v2.8.2`, bare AI1500)

- **Dataset**: [`datasets_ft_static/ai1500_xarm7/20261216_142506`](https://github.com/DanielWang123321/ufactory_dynamics_dataset/tree/main/datasets_ft_static/ai1500_xarm7/20261216_142506) (two ~30 s holds, `5,947` / `5,946` frames, mean report rate `~198.2 Hz` on TCP port 30000, both raw and controller-processed external streams, no extra filtering).
- **Channels**:
  - `raw` (`ft_raw_force` / `get_ft_sensor_data(is_raw=True)`): raw uncompensated wrench reported by the controller, retaining static zero bias and gravity components without controller load/offset compensation or external-channel filtering.
  - `external` (`ft_ext_force` / `get_ft_sensor_data(is_raw=False)`): controller-processed external wrench after internal filtering, zero-offset subtraction, and tool-load gravity compensation (used by admittance/force control and `ufactory-ft-sensor-check zero`).
- **`0 g` within-hold sample SD (`n - 1`)**:
  - `Fx`: `raw` `0.0652 N` / `external` `0.0308 N`
  - `Fy`: `raw` `0.0617 N` / `external` `0.0294 N`
  - `Fz`: `raw` `0.0487 N` / `external` `0.0233 N`
  - `Tx`: `raw` `0.00099 N·m` / `external` `0.00047 N·m`
  - `Ty`: `raw` `0.00107 N·m` / `external` `0.00050 N·m`
  - `Tz`: `raw` `0.00150 N·m` / `external` `0.00070 N·m`
- **Single `0 g → 50 g` pair** (`+Z` pointing up, `88.4 s` pause during placement, no return-to-zero hold): mean `Fz` changed by `−0.5073 N` on both `raw` and `external` channels (standard-gravity reference for `0.050 kg`: `−0.4903 N`).
- **Scope**: Within-hold SD reflects total fluctuations of the tested arm/sensor setup over 30 s, and a single pair without return-to-zero cannot separate drift from load response. These recordings do not supersede the manufacturer specifications or establish repeatability, accuracy, a noise specification, or a minimum detectable force.

## Files

```
ft_sensor_ai1500/
├── ft_sensor_ai1500.urdf
└── meshes/
    ├── collision/ft_sensor_ai1500_col_00.stl
    └── visual/
        ├── ft_sensor_ai1500.glb
        └── ft_sensor_ai1500.stl
```

- `ft_sensor_ai1500.urdf`: Part URDF (GLB visual + 1 convex collision hull + reference frames)
- `meshes/collision/ft_sensor_ai1500_col_00.stl`: Watertight convex hull (48 vertices, 92 faces)
- `meshes/visual/ft_sensor_ai1500.glb`: Multi-material Draco-compressed GLB
- `meshes/visual/ft_sensor_ai1500.stl`: Merged meter-scale visual STL (`visual="stl"`)

## Source

Exported via `dev/accessories/ai1500/export_ft_sensor_ai1500.py` (maintainer-local, not in the public repository) from the frozen source snapshots (`model.glb`, `collision.json`, derived from `6 Axis Force Torque Sensor(AI1500)_20260413.STEP`, SHA-256 verified) copied from `ufactory_mujoco`.
