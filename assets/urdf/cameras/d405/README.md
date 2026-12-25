# Intel RealSense D405

Short-range stereo depth camera for the [camera stand](../../mounts/camera_stand/README.md). Static part, no joints.

## Parameters

Frame: `d405_body`, from the realsense-ros mesh; the front glass faces +Z and the rear mounting face is at z = −23 mm.

- Mass 58 g (datasheet); centre of mass at the centre of the collision box.
- Extents 42 × 42 × 23 mm. Collision: one box, 42.09 × 42 × 23 mm.
- Inertia: uniform box.
- Mount: rear 2 × M3 at 20 mm (`d405_hole_{0,1}`), on `stand_hole_20_{0,1}`. `d405_mount` is the rear-face centre with +Z out of the face.
- Optical frames (OpenCV: `+X` right, `+Y` down, `+Z` forward; nominal datasheet / `realsense-ros` sensor origins, not per-unit hand-eye calibration):
  - `d405_optical_frame` / `d405_left_optical_frame` (primary = Left sensor, native RGB + Depth): `(+9.0, 0, -3.8) mm` in `d405_body`, `(67.5, -9.0, 22.2) mm` in `link6` flange.
  - `d405_right_optical_frame` (Right IR): `(-9.0, 0, -3.8) mm` in `d405_body`, `(67.5, +9.0, 22.2) mm` in `link6` flange (`18.0 mm` stereo baseline).
- On the stand the camera looks along flange `+Z` with its top towards flange `+X`. The 1/4-20 bottom face points toward `-X_flange` (gripper side).
- Nominal FOV: `~87° × 58°` (16:9); ideal working range `0.07–0.50 m` (RGB derived from Left imager, zero RGB-to-Depth parallax).

## Files

```
d405/
├── d405.urdf                  # part URDF: GLB visual, box collision, mount/hole/optical frames
├── LICENSE                    # realsense-ros (Apache-2.0)
└── meshes/visual/d405.glb     # Draco-compressed GLB, 3,892 triangles, housing + glass materials, 14 KB
```

## Usage

```python
from ufactory.robots.assembly import compose_robot_urdf

urdf = compose_robot_urdf("xarm6_1305", "gripper_g2", accessory="d405")  # visual="stl" draws the collision box
```

```bash
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --camera d405
```

## Source / License

- Mesh: [realsense-ros `d405.stl`](https://github.com/realsenseai/realsense-ros/tree/ros2-master/realsense2_description/meshes) (Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](../../../../NOTICE)).
- Mass and size: Intel RealSense D400 series datasheet.
