# Lite6 Vacuum Gripper

Lite6 vacuum gripper for the `lite6` tool flange. Static part, no joints.

## Files

```
lite6_vacuum_gripper/
├── lite6_vacuum_gripper.urdf                  # part URDF: 0.14 kg, link_tcp at z = 61 mm, 2 convex collision hulls
└── meshes/
    ├── collision/
    │   ├── lite6_vacuum_col_00.stl            # lower flange disc (z <= 11 mm, 132 faces)
    │   └── lite6_vacuum_col_01.stl            # upper body + suction cup (z >= 11 mm, 132 faces)
    └── visual/
        ├── vacuum_gripper_lite.stl            # STL visual (when visual="stl")
        └── lite6_vacuum_gripper_visual_link6.glb  # Draco-compressed GLB visual, 0.16 MB (test budget < 1 MB)
```

## Usage

`compose_robot_urdf("lite6", "lite6_vacuum_gripper")` replaces the STL visual with the GLB (`glb_visuals` in [`assembly.yaml`](../../assembly.yaml)); `visual="stl"` keeps `vacuum_gripper_lite.stl`. Collision always uses the 2 convex hulls (`lite6_vacuum_col_00.stl` and `lite6_vacuum_col_01.stl`).

```bash
python examples/visualization/view_tool.py --tool lite6_vacuum_gripper    # standalone (GLB, flange up)
python examples/visualization/view_robot.py --robot lite6 --gripper lite6_vacuum_gripper
```

## Source / License

- URDF and STL come from upstream [xarm_ros2](https://github.com/xArm-Developer/xarm_ros2) (see [NOTICE](../../../../NOTICE)).
- This repository maintains the Draco-compressed GLB.
