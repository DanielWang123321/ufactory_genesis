# Orbbec Gemini 305

Stereo depth camera for the [camera stand](../../mounts/camera_stand/README.md). Static part, no joints.

## Parameters

Frame: `gemini_305_body`, the CAD frame. The camera faces −Y; the rear mounting face is at y = 23.08 mm.

- Mass 68 g (vendor spec); centre of mass at the centre of the collision box.
- Extents 42 × 23 × 42 mm. Collision: one box, 42.03 × 23 × 42.03 mm.
- Inertia: uniform box.
- Mount: rear 2 × M3 at 20 mm (`gemini_305_hole_{0,1}`), on `stand_hole_20_{0,1}`.
- Optical frames (OpenCV: `+X` right, `+Y` down, `+Z` forward; nominal 2D drawing V1.1 / STEP sensor origins, not per-unit hand-eye calibration):
  - `gemini_305_optical_frame` / `gemini_305_left_optical_frame` (primary = Left sensor, default 3D Depth + Left RGB origin): `(27.346, 4.057, -17.181) mm` in `gemini_305_body`, `(67.496, -8.997, 22.020) mm` in `link6` flange (`3.98 mm` nodal recess behind front glass plane).
  - `gemini_305_right_optical_frame` (Right sensor): `(9.346, 4.057, -17.181) mm` in `gemini_305_body`, `(67.496, +9.003, 22.020) mm` in `link6` flange (`18.0 mm` stereo baseline).
- On the stand the camera looks along flange `+Z` with its top towards flange `+X`.
- Nominal FOV: `94.1° × 68.2°` (Color 16:10), `88° × 65°` (D2C @ 20 cm); ideal working range `0.07–0.50 m` (operating `0.04–1.0 m+`). Real units carry noticeable 8-coefficient rational Brown-Conrady distortion; rectify to canonical pinhole before sim-to-real comparison.

## Files

```
gemini_305/
├── gemini_305.urdf                 # part URDF: GLB visual, box collision, mount/hole/optical frames
└── meshes/visual/gemini_305.glb    # Draco-compressed GLB, 192,620 triangles, housing + glass materials, 0.33 MB
```

## Usage

```python
from ufactory.robots.assembly import compose_robot_urdf

urdf = compose_robot_urdf("xarm6_1305", "gripper_g2", accessory="gemini_305")
```

```bash
python examples/visualization/view_robot.py --robot xarm6 --gripper gripper_g2 --camera gemini_305
```

## Source

- Mesh: the three body solids of the [Orbbec Gemini 305 CAD](https://doc.orbbec.com/attachments/18) (`3D__00_mb2502_asm(G305)_ V1.1.stp`).
- Mass and size: [Orbbec store page](https://store.orbbec.com/products/gemini-305) and the G305 2D drawing V1.1.
