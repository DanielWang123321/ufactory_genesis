"""Scene builders for the multi-robot packaging showcase."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ufactory.config import load_runtime_config
from ufactory.manipulation.packaging.core import packaging_layout
from ufactory.robots.assembly import compose_robot_urdf
from ufactory.simulation import (
    make_rigid_options,
    validate_g2_contact_substeps,
    validate_robotiq_contact_substeps,
)
from ufactory.simulation.collision import apply_collision_geometry_filters
from ufactory.trajectory.scene import FINGER_FRICTION, OBJ_FRICTION
from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface


def __getattr__(name: str) -> Any:
    if name == "gs":
        import genesis as gs_mod

        globals()["gs"] = gs_mod
        return gs_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _genesis() -> Any:
    existing = globals().get("gs")
    return existing if existing is not None else __getattr__("gs")


# Layout (meters, world frame). Table X=1.2 m (long), Y=0.8 m (short).
DEFAULT_TABLE_TOP_Z = 0.75
TABLE_TOP_SIZE = (1.2, 0.8, 0.04)
TABLE_ORIGIN_X = 0.05  # tabletop min corner offset
LEG_SIZE = (0.06, 0.06, None)

# link_base collision mesh max XY radius ≈ 63 mm (assets/.../collision/link_base.obj)
ROBOT_BASE_RADIUS = 0.063


def table_top_center() -> tuple[float, float, float]:
    sx, sy, sz = TABLE_TOP_SIZE
    return (TABLE_ORIGIN_X + sx / 2, 0.0, 0.0)


# Robot centered on negative-Y long edge; base circle tangent to table edge (center inset by radius).
def robot_xy_on_long_edge() -> tuple[float, float]:
    tcx, tcy, _ = table_top_center()
    _, top_sy, _ = TABLE_TOP_SIZE
    long_edge_y = tcy - top_sy / 2
    return (tcx, long_edge_y + ROBOT_BASE_RADIUS)


ROBOT_XY = robot_xy_on_long_edge()
# Base yaw (deg, extrinsic Z): rotate so robot +X faces the box (+Y in world).
ROBOT_BASE_YAW_DEG = 90.0
# TCP orientation in the robot-base frame.
HOME_RPY_DEG = (180.0, 0.0, 0.0)

OBJ_FRICTION_MU = OBJ_FRICTION
FINGER_FRICTION_MU = FINGER_FRICTION

CARDBOARD_COLOR = (0.652, 0.526, 0.318)
CARDBOARD_FRICTION = 0.8

TABLE_TOP_COLOR = (0.18, 0.38, 0.28)
TABLE_LEG_COLOR = (0.12, 0.28, 0.20)
BLOCK_COLOR = (0.86, 0.14, 0.12)


def packaging_camera(
    layout_or_table_top_z: PackagingSceneLayout | float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Viewer / headless camera aligned to long-edge robot workspace."""
    layout = (
        layout_or_table_top_z
        if isinstance(layout_or_table_top_z, PackagingSceneLayout)
        else make_layout(float(layout_or_table_top_z))
    )
    cx = (layout.robot_xy[0] + layout.obj_spawn_xy[0] + layout.box_center_xy[0]) / 3
    cy = (layout.robot_xy[1] + layout.obj_spawn_xy[1] + layout.box_center_xy[1]) / 3
    pos = (cx + 0.12, cy - 1.12, layout.table_top_z + 0.55)
    lookat = (cx, cy + 0.04, layout.table_top_z + 0.08)
    return pos, lookat


@dataclass(frozen=True)
class PackagingSceneLayout:
    table_top_z: float
    table_top_size: tuple[float, float, float]
    table_center_xy: tuple[float, float]
    robot_xy: tuple[float, float]
    obj_spawn_xy: tuple[float, float]
    obj_spawn_center_z: float
    obj_size: tuple[float, float, float]
    obj_mass_kg: float
    box_center_xy: tuple[float, float]
    box_outer: tuple[float, float, float]
    box_wall: float
    box_floor_thickness: float
    box_inner_floor_z: float
    place_xy: tuple[float, float]
    home_position_base: tuple[float, float, float]
    robot_key: str
    gripper_adapter: str


def color_rough(color: tuple[float, float, float]) -> Any:
    gs = _genesis()
    return gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=color))


def _base_xy_to_world(pos_xy: tuple[float, float]) -> tuple[float, float]:
    """Apply the showcase's fixed +90 degree base yaw and translation."""

    return ROBOT_XY[0] - float(pos_xy[1]), ROBOT_XY[1] + float(pos_xy[0])


def make_layout(table_top_z: float = DEFAULT_TABLE_TOP_Z, runtime_config=None) -> PackagingSceneLayout:
    config = runtime_config or load_runtime_config("xarm6", task="packaging_showcase")
    core = packaging_layout(config)
    obj_xy = _base_xy_to_world(core.object_position_m[:2])
    box_xy = _base_xy_to_world(core.box_center_xy_m)
    place_xy = _base_xy_to_world(core.target_position_m[:2])
    table_xy = _base_xy_to_world(core.table_center_m[:2])
    table_size = (core.table_size_m[1], core.table_size_m[0], core.table_size_m[2])
    box_outer = (core.box_outer_size_m[1], core.box_outer_size_m[0], core.box_outer_size_m[2])
    wall = core.box_wall_m
    inner_floor_z = table_top_z + core.box_floor_top_z_m
    return PackagingSceneLayout(
        table_top_z=table_top_z,
        table_top_size=table_size,
        table_center_xy=table_xy,
        robot_xy=ROBOT_XY,
        obj_spawn_xy=obj_xy,
        obj_spawn_center_z=core.object_position_m[2],
        obj_size=core.object_size_m,
        obj_mass_kg=core.object_mass_kg,
        box_center_xy=box_xy,
        box_outer=box_outer,
        box_wall=wall,
        box_floor_thickness=core.box_floor_top_z_m - core.table_top_z_m,
        box_inner_floor_z=inner_floor_z,
        place_xy=place_xy,
        home_position_base=core.home_position_m,
        robot_key=config.robot.key,
        gripper_adapter=config.gripper.adapter,
    )


def add_table(scene: Any, layout: PackagingSceneLayout) -> None:
    gs = _genesis()
    top_z = layout.table_top_z
    top_sx, top_sy, top_sz = layout.table_top_size
    leg_h = top_z - top_sz
    leg_sx, leg_sy, _ = LEG_SIZE
    tcx, tcy = layout.table_center_xy

    scene.add_entity(
        gs.morphs.Box(
            size=layout.table_top_size,
            pos=(tcx, tcy, top_z - top_sz / 2),
            fixed=True,
        ),
        surface=color_rough(TABLE_TOP_COLOR),
    )

    leg_z = leg_h / 2
    corners = (
        (tcx - top_sx / 2 + 0.03, tcy - top_sy / 2 + 0.06),
        (tcx - top_sx / 2 + 0.03, tcy + top_sy / 2 - 0.06),
        (tcx + top_sx / 2 - 0.03, tcy - top_sy / 2 + 0.06),
        (tcx + top_sx / 2 - 0.03, tcy + top_sy / 2 - 0.06),
    )
    for cx, cy in corners:
        scene.add_entity(
            gs.morphs.Box(size=(leg_sx, leg_sy, leg_h), pos=(cx, cy, leg_z), fixed=True),
            surface=color_rough(TABLE_LEG_COLOR),
        )


def add_cardboard_box(scene: Any, layout: PackagingSceneLayout) -> None:
    gs = _genesis()
    cx, cy = layout.box_center_xy
    ox, oy, oz = layout.box_outer
    t = layout.box_wall
    floor_z = layout.table_top_z
    floor_thickness = layout.box_floor_thickness
    inner_z0 = layout.box_inner_floor_z

    panels = (
        ((ox, oy, floor_thickness), (cx, cy, floor_z + floor_thickness / 2)),
        ((ox, t, oz), (cx, cy - oy / 2 + t / 2, inner_z0 + oz / 2)),
        ((ox, t, oz), (cx, cy + oy / 2 - t / 2, inner_z0 + oz / 2)),
        ((t, oy - 2 * t, oz), (cx - ox / 2 + t / 2, cy, inner_z0 + oz / 2)),
        ((t, oy - 2 * t, oz), (cx + ox / 2 - t / 2, cy, inner_z0 + oz / 2)),
    )
    for size, pos in panels:
        scene.add_entity(
            gs.morphs.Box(size=size, pos=pos, fixed=True),
            material=gs.materials.Rigid(friction=CARDBOARD_FRICTION),
            surface=color_rough(CARDBOARD_COLOR),
        )


def _add_packaging_robot(scene: Any, layout: PackagingSceneLayout, urdf_path: str):
    gs = _genesis()
    robot_morph = gs.morphs.URDF(
        file=urdf_path,
        pos=(layout.robot_xy[0], layout.robot_xy[1], layout.table_top_z),
        euler=(0.0, 0.0, ROBOT_BASE_YAW_DEG),
        fixed=True,
    )
    # Genesis 1.3.0 otherwise replaces every GLB material with the fallback
    # surface passed to add_entity. Keep this scope on the actual GLB import so
    # metallic/roughness factors survive in every caller, including the spawned
    # real-robot mirror process (which intentionally starts with clean globals).
    with glb_pbr_surfaces():
        return scene.add_entity(robot_morph, surface=glb_view_surface())


def resolve_packaging_base_urdf(config: Any) -> str:
    """Resolve the GLB-visual composed base URDF path for packaging showcase."""
    if config.gripper is None:
        raise ValueError(f"{config.robot.key} packaging showcase requires a configured gripper")
    adapter_name = config.gripper.adapter
    end_effector = (
        "lite6_gripper"
        if adapter_name == "lite6"
        else adapter_name
        if adapter_name in {"robotiq_2f_85", "robotiq_2f_140"}
        else "gripper_g2"
    )
    return compose_robot_urdf(config.robot.key, end_effector, ft_sensor=config.robot.ft_sensor)


def build_packaging_scene(
    table_top_z: float = DEFAULT_TABLE_TOP_Z,
    *,
    sim_dt: float | None = None,
    show_viewer: bool = True,
    build_scene: bool = True,
    renderer=None,
    add_capture_camera: bool = False,
    capture_res: tuple[int, int] = (1280, 720),
    robot_urdf_path: str | None = None,
    runtime_config=None,
):
    config = runtime_config or load_runtime_config("xarm6", task="packaging_showcase")
    resolved_sim_dt = 1.0 / float(config.simulation.rate_hz) if sim_dt is None else float(sim_dt)
    layout = make_layout(table_top_z, config)
    substeps = int(config.simulation.substeps)
    substep_dt = resolved_sim_dt / max(1, substeps)
    constraint_timeconst = max(float(config.simulation.constraint_time_constant_s), 2.0 * substep_dt)
    if config.gripper.adapter == "g2":
        validate_g2_contact_substeps(dt=resolved_sim_dt, substeps=substeps)
    elif config.gripper.adapter in {"robotiq_2f_85", "robotiq_2f_140"}:
        validate_robotiq_contact_substeps(dt=resolved_sim_dt, substeps=substeps, variant=config.gripper.adapter)
    cam_pos, cam_lookat = packaging_camera(layout)
    from ufactory.simulation import (
        add_contact_force_sensor,
        configure_g2_mimic_constraints,
        configure_robotiq_mimic_constraints,
    )

    gs = _genesis()
    scene_kwargs: dict = {}
    if renderer is not None:
        scene_kwargs["renderer"] = renderer
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=resolved_sim_dt, substeps=substeps),
        rigid_options=make_rigid_options(
            gs,
            constraint_solver=config.simulation.constraint_solver,
            friction_cone=config.simulation.friction_cone,
            contact_resolution=config.simulation.contact_resolution,
            enable_collision=True,
            enable_joint_limit=True,
            iterations=int(config.simulation.solver_iterations),
            noslip_iterations=int(config.simulation.noslip_iterations),
            constraint_timeconst=float(constraint_timeconst),
            use_gjk_collision=config.simulation.use_gjk_collision,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=cam_pos,
            camera_lookat=cam_lookat,
            camera_fov=35,
            refresh_rate=60,
        ),
        show_viewer=show_viewer,
        **scene_kwargs,
    )

    if add_capture_camera:
        scene.add_camera(pos=cam_pos, lookat=cam_lookat, res=capture_res, fov=35)

    scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))

    add_table(scene, layout)
    add_cardboard_box(scene, layout)

    urdf_path = resolve_packaging_base_urdf(config) if robot_urdf_path is None else robot_urdf_path
    robot = _add_packaging_robot(scene, layout, urdf_path)
    robot._ufactory_model_path = str(urdf_path)

    block = scene.add_entity(
        gs.morphs.Box(
            size=layout.obj_size,
            pos=(
                layout.obj_spawn_xy[0],
                layout.obj_spawn_xy[1],
                layout.table_top_z + layout.obj_spawn_center_z,
            ),
            fixed=False,
        ),
        surface=color_rough(BLOCK_COLOR),
    )

    apply_collision_geometry_filters(robot, config.gripper.excluded_geometry_pairs)
    if config.gripper is not None and len(getattr(config.gripper, "finger_link_names", ())) == 2:
        left_finger = robot.get_link(config.gripper.finger_link_names[0])
        right_finger = robot.get_link(config.gripper.finger_link_names[1])
        robot._ufactory_finger_contact_sensors = (
            add_contact_force_sensor(scene, left_finger, keep_entities=(block,), gs_module=gs),
            add_contact_force_sensor(scene, right_finger, keep_entities=(block,), gs_module=gs),
        )
    if build_scene:
        scene.build(n_envs=1)
        if config.gripper.adapter == "g2":
            configure_g2_mimic_constraints(robot)
        elif config.gripper.adapter in {"robotiq_2f_85", "robotiq_2f_140"}:
            configure_robotiq_mimic_constraints(robot, config.gripper.adapter)
        finalize_packaging_block(block, layout)
    return scene, robot, block, layout


def finalize_packaging_block(block, layout: PackagingSceneLayout) -> None:
    """Apply post-build contact and inertial values for deferred scene builds."""
    import torch

    gs = _genesis()
    block.set_friction(float(OBJ_FRICTION_MU))
    if hasattr(block, "set_links_mass"):
        block.set_links_mass(torch.tensor([layout.obj_mass_kg], device=gs.device, dtype=gs.tc_float))
    else:
        block.set_links_inertial_mass(torch.tensor([layout.obj_mass_kg], device=gs.device, dtype=gs.tc_float))
