# Intel RealSense D435

Stereo depth camera for the [camera stand](../../mounts/camera_stand/README.md). Static part, no joints.

## Parameters

Frame: `d435_body`, from the realsense-ros mesh; the front glass faces +Z and the nominal rear face is at z = −25 mm.

- Mass 75 g (datasheet); centre of mass at the centre of the collision box.
- Extents 90 × 25 × 25 mm. Collision: one box, 90 × 25 × 25 mm.
- Inertia: uniform box.
- Mount: rear 2 × M3 at 45 mm (`d435_hole_{0,1}`), on `stand_hole_45_{0,1}`. The ROS mesh pokes 0.0547 mm past the nominal rear face, so the camera sits 0.055 mm off the stand.
- Optical frames (OpenCV: `+X` right, `+Y` down, `+Z` forward; nominal datasheet / `realsense-ros` sensor origins, not per-unit hand-eye calibration):
  - `d435_optical_frame` / `d435_color_optical_frame` (primary = Color RGB): `(+32.5, 0, -4.3) mm` in `d435_body`, `(67.5, -32.5, 23.755) mm` in `link6` flange.
  - `d435_depth_optical_frame` (Left IR / IR1): `(+17.5, 0, -4.3) mm` in `d435_body`, `(67.5, -17.5, 23.755) mm` in `link6` flange (`15.0 mm` baseline to Color).
  - `d435_infra2_optical_frame` (Right IR / IR2): `(-32.5, 0, -4.3) mm` in `d435_body`, `(67.5, +32.5, 23.755) mm` in `link6` flange (`50.0 mm` stereo baseline to IR1).
- On the stand the camera looks along flange `+Z` with its top towards flange `+X`. The 1/4-20 tripod hole faces the gripper (`-X_flange`), top vents face `-X` outward (`+X_flange`), and the USB-C port is on the flange `+Y` side (arm right `-Y_world` when looking forward in ready pose; note that rotating 180° flips the 32.5 mm lateral offset to 65 mm error).
- Typical Color FOV: `~70.1° × 43.1°` (16:9: `1280×720`, `848×480`, `424×240`) and `~55.5° × 43.1°` (4:3 crop `640×480`). Native Depth FOV: `~90.0° × 59.1°` (16:9) and `~79.7° × 64.1°` (`640×480`). Stereo baseline `50 mm`; `MinZ ≈ 0.28 m` at `848×480` (`~0.105 m` at `424×240`).

## Files

```
d435/
├── d435.urdf                  # part URDF: GLB visual, box collision, mount/hole/optical frames
├── LICENSE                    # realsense-ros (Apache-2.0)
└── meshes/visual/d435.glb     # Draco-compressed GLB, 231,127 triangles, housing + glass materials, 0.50 MB
```

## Usage

```python
from ufactory.robots.assembly import compose_robot_urdf

urdf = compose_robot_urdf("xarm6_1305", "gripper_g2", accessory="d435")  # visual="stl" draws the collision box
```

```bash
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --camera d435
```

## Source / License

- Mesh: [realsense-ros `d435.dae`](https://github.com/realsenseai/realsense-ros/tree/ros2-master/realsense2_description/meshes) (Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](../../../../NOTICE)).
- Mass and size: Intel RealSense D400 series datasheet.
