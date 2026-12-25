# Stereolabs ZED X Nano

Stereo camera for the [camera stand](../../mounts/camera_stand/README.md). Static part, no joints.

## Parameters

Frame: `zed_x_nano_body`, the CAD frame. The lenses face −Y, +Z is the top, and the base is at z = 0. The rear mounting face is at y = 20.57 mm.

- Mass 75 g (vendor spec); centre of mass at the volume-weighted centre of the two collision boxes.
- Extents 42 × 44.54 × 30.5 mm, including the rear GMSL2 connector.
- Collision: two boxes, the body (42 × 33.81 × 30.5 mm) and the connector (7.4 × 10.73 × 10 mm).
- Inertia: two uniform boxes.
- Mount: rear 20 × 20 mm square of 4 × M3 (`zed_x_nano_hole_{0..3}`, centre `zed_x_nano_mount` at (0, 20.57, 15.263) mm), on `stand_hole_20x20_{0..3}`. The GMSL2 connector and the two locating bosses pass through the stand's centre opening. The closest is 0.17 mm from the opening edge.
- Optical frames (OpenCV: `+X` right, `+Y` down, `+Z` forward; exact frustum apex solved from official `zed_x_nano.step`, not per-unit hand-eye calibration):
  - `zed_x_nano_optical_frame` / `zed_x_nano_left_optical_frame` (primary = Left sensor, default RGB + Depth origin): `(+9.0, -7.482, 15.250) mm` in `zed_x_nano_body`, `(67.487, -9.0, 31.052) mm` in `link6` flange (`5.758 mm` behind front plane).
  - `zed_x_nano_right_optical_frame` (Right sensor): `(-9.0, -7.482, 15.250) mm` in `zed_x_nano_body`, `(67.487, +9.0, 31.052) mm` in `link6` flange (`18.0 mm` stereo baseline).
- On the stand the camera looks along flange `+Z` (down when the TCP points down) with its top towards flange `+X`.
- Nominal FOV: `92.6° × 65.8°` (16:10 `1920×1200` / `960×600`), `92.6° × 60.1°` (`1920×1080` crop); ideal working range `0.05–1.50 m` (operating `0.03–2.0 m`).
- With Gripper G2: ≥ 14.7 mm to the G2 base, ≥ 45 mm to the fingers over the full stroke, ≥ 12 mm from the connector to link 6.

## Files

```
zed_x_nano/
├── zed_x_nano.urdf                 # part URDF: GLB visual, 2 box collisions, mount/hole/optical frames
└── meshes/visual/zed_x_nano.glb    # Draco-compressed GLB, 272,418 triangles, housing + glass materials, 0.47 MB
```

## Usage

```python
from ufactory.robots.assembly import compose_robot_urdf

urdf = compose_robot_urdf("xarm6_1305", "gripper_g2", accessory="zed_x_nano")
```

```bash
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --gripper-demo --camera zed_x_nano
```

## Source

- Mesh: [Stereolabs ZED X Nano STEP](https://www.stereolabs.com/3dmodels), body and rear connector; the two field-of-view solids are left out.
- Mass and size: Stereolabs ZED X Nano datasheet.
