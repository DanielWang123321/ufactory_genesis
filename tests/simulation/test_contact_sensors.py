"""Unit and GPU tests for Genesis native ContactForce / Contact sensor helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ufactory.simulation.compat import GenesisCompatibilityError
from ufactory.simulation.contact_sensors import (
    add_contact_force_sensor,
    add_contact_sensor,
    reset_scene_sensors,
)


class _FakeSelector:
    def __init__(self, kind: str, names: tuple[str, ...], child: _FakeSelector | None = None) -> None:
        self.kind = kind
        self.names = names
        self.child = child

    def select(self, selector: _FakeSelector) -> _FakeSelector:
        return _FakeSelector("select", self.names, selector)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _FakeSelector)
            and self.kind == other.kind
            and self.names == other.names
            and self.child == other.child
        )

    def __repr__(self) -> str:
        return f"_FakeSelector({self.kind!r}, {self.names!r}, {self.child!r})"


class _FakeEntitySelectorFactory:
    @staticmethod
    def named(*names: str) -> _FakeSelector:
        return _FakeSelector("entity", names)


class _FakeLinkSelectorFactory:
    @staticmethod
    def named(*names: str) -> _FakeSelector:
        return _FakeSelector("link", names)


def _make_fake_entities() -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    table_link = SimpleNamespace(idx=0, idx_local=0, name="table_link")
    table = SimpleNamespace(idx=0, name="table", links=[table_link])
    table_link.entity = table

    base_link = SimpleNamespace(idx=1, idx_local=0, name="link_base")
    left_link = SimpleNamespace(idx=2, idx_local=1, name="left_finger")
    right_link = SimpleNamespace(idx=3, idx_local=2, name="right_finger")
    robot = SimpleNamespace(idx=1, name="robot", links=[base_link, left_link, right_link])
    for link in robot.links:
        link.entity = robot

    obj_link = SimpleNamespace(idx=4, idx_local=0, name="cube_link")
    obj = SimpleNamespace(idx=2, name="cube", links=[obj_link])
    obj_link.entity = obj
    return table, robot, obj


def test_add_contact_sensors_prefers_link_selectors_when_available() -> None:
    table, robot, obj = _make_fake_entities()
    added: list[tuple[str, dict[str, object]]] = []
    table.links[0].add_sensor = lambda opts: added.append(("table", opts)) or ("sensor", opts)
    robot.links[1].add_sensor = lambda opts: added.append(("left", opts)) or ("sensor", opts)

    class _FakeOptions:
        def __init__(self, kind: str, **kwargs: object) -> None:
            self.kind = kind
            self.kwargs = kwargs

    fake_gs = SimpleNamespace(
        sensors=SimpleNamespace(
            ContactForce=lambda **kw: _FakeOptions("ContactForce", **kw),
            Contact=lambda **kw: _FakeOptions("Contact", **kw),
        ),
        indices=SimpleNamespace(Entity=_FakeEntitySelectorFactory, Link=_FakeLinkSelectorFactory),
    )
    scene = SimpleNamespace(
        entities=[table, robot, obj],
        add_sensor=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("unexpected legacy scene.add_sensor")
        ),
    )

    add_contact_force_sensor(
        scene,
        robot.links[1],
        keep_entities=(obj,),
        exclude_links=(obj.links[0], table.links[0]),
        gs_module=fake_gs,
        delay=0.02,
        noise=0.05,
    )
    add_contact_sensor(
        scene,
        table.links[0],
        keep_entities=(robot,),
        exclude_links=(robot.links[0], robot.links[0], obj.links[0]),
        gs_module=fake_gs,
    )

    assert len(added) == 2
    assert added[0][0] == "left"
    assert added[0][1].kind == "ContactForce"
    assert added[0][1].kwargs["delay"] == 0.02
    assert added[0][1].kwargs["noise"] == 0.05
    # table.links[0] is skipped from link selectors because table entity is already excluded.
    assert added[0][1].kwargs["filter_link_idx"] == (
        _FakeSelector("entity", ("table", "robot")),
        _FakeSelector("select", ("cube",), _FakeSelector("link", ("cube_link",))),
    )
    assert added[1][0] == "table"
    assert added[1][1].kind == "Contact"
    assert added[1][1].kwargs["filter_link_idx"] == (
        _FakeSelector("entity", ("table", "cube")),
        _FakeSelector("select", ("robot",), _FakeSelector("link", ("link_base",))),
    )


def test_add_contact_sensors_falls_back_to_scene_api_without_link_add_sensor() -> None:
    table, robot, obj = _make_fake_entities()
    recorded: list[tuple[str, dict[str, object]]] = []

    class _FakeOptions:
        def __init__(self, kind: str, **kwargs: object) -> None:
            self.kind = kind
            self.kwargs = kwargs

    fake_gs = SimpleNamespace(
        sensors=SimpleNamespace(
            ContactForce=lambda **kw: _FakeOptions("ContactForce", **kw),
            Contact=lambda **kw: _FakeOptions("Contact", **kw),
        ),
    )
    scene = SimpleNamespace(
        entities=[table, robot, obj],
        add_sensor=lambda opts: recorded.append((opts.kind, opts.kwargs)) or opts,
    )

    add_contact_force_sensor(
        scene,
        robot.links[1],
        keep_entities=(obj,),
        exclude_links=(table.links[0],),
        gs_module=fake_gs,
        delay=0.04,
    )
    add_contact_sensor(
        scene,
        table.links[0],
        keep_entities=(robot,),
        exclude_links=(robot.links[0],),
        gs_module=fake_gs,
    )

    assert recorded == [
        (
            "ContactForce",
            {
                "entity_idx": 1,
                "link_idx_local": 1,
                "filter_link_idx": (0, 1, 2, 3),
                "delay": 0.04,
            },
        ),
        (
            "Contact",
            {
                "entity_idx": 0,
                "link_idx_local": 0,
                "filter_link_idx": (0, 4, 1),
            },
        ),
    ]


def test_reset_scene_sensors_calls_manager_or_fails_fast() -> None:
    calls: list[object] = []
    scene = SimpleNamespace(
        _sim=SimpleNamespace(_sensor_manager=SimpleNamespace(reset=lambda *, envs_idx=None: calls.append(envs_idx)))
    )
    reset_scene_sensors(scene, [0, 2])
    assert calls == [[0, 2]]

    broken_scene = SimpleNamespace(_sim=SimpleNamespace())
    with pytest.raises(GenesisCompatibilityError, match="_sensor_manager.reset"):
        reset_scene_sensors(broken_scene, [0])


@pytest.mark.gpu
def test_contact_force_sensors_match_raw_contacts_and_filter_table_gpu() -> None:
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    from genesis.utils.geom import transform_by_quat

    from ufactory.config import load_runtime_config
    from ufactory.robots.paths import robot_urdf
    from ufactory.simulation import GenesisRuntimeManager, configure_g2_mimic_constraints, make_rigid_options
    from ufactory.simulation.g2_adapter import configure_g2_drive

    n_envs = 4
    with GenesisRuntimeManager(load_runtime_config("xarm6").simulation):
        assert str(gs.device).startswith("cuda")
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.02, substeps=32),
            rigid_options=make_rigid_options(
                gs,
                constraint_solver="newton",
                friction_cone="elliptic",
                contact_resolution="signorini",
                enable_collision=True,
                enable_joint_limit=True,
                batch_dofs_info=True,
                iterations=50,
                noslip_iterations=0,
                constraint_timeconst=0.00125,
            ),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane(collision=False))
        table = scene.add_entity(gs.morphs.Box(size=(0.6, 0.9, 0.04), pos=(0.35, 0.15, -0.02), fixed=True))
        robot = scene.add_entity(gs.morphs.URDF(file=robot_urdf("xarm6", "assembly:gripper_g2:stl"), fixed=True))
        obj = scene.add_entity(gs.morphs.Box(size=(0.03, 0.03, 0.03), pos=(0.3, 0.0, 0.015)))

        left = robot.get_link("left_finger")
        right = robot.get_link("right_finger")
        s_left = add_contact_force_sensor(scene, left, keep_entities=(obj,), gs_module=gs)
        s_right = add_contact_force_sensor(scene, right, keep_entities=(obj,), gs_module=gs)
        s_table_obj = add_contact_force_sensor(scene, table.links[0], keep_entities=(obj,), gs_module=gs)

        scene.build(n_envs=n_envs)
        configure_g2_mimic_constraints(robot)
        obj.set_mass(0.017)
        obj.set_friction(1.0)
        table.set_friction(1.0)
        left.set_friction(1.2)
        right.set_friction(1.2)
        drive_idx, all_grip = configure_g2_drive(robot)
        ee = robot.get_link("link6")
        arm_idx = [robot.get_joint(f"joint{i}").dofs_idx_local[0] for i in range(1, 7)]

        # Env 0..2 squeeze the cube cleanly; env 3 presses the gripper onto the table.
        pos = torch.tensor(
            [[0.30, 0.0, 0.183], [0.30, 0.0, 0.183], [0.30, 0.0, 0.183], [0.30, 0.0, 0.160]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=gs.device, dtype=gs.tc_float).expand(n_envs, 4)
        q = robot.inverse_kinematics(link=ee, pos=pos, quat=quat, dofs_idx_local=arm_idx)
        robot.set_dofs_position(q[:, arm_idx], arm_idx, zero_velocity=True)
        robot.control_dofs_position(q[:, arm_idx], arm_idx)
        robot.set_dofs_position(
            torch.full((n_envs, len(all_grip)), 0.35, device=gs.device, dtype=gs.tc_float),
            all_grip,
            zero_velocity=True,
        )
        robot.control_dofs_position(torch.full((n_envs, 1), 0.70, device=gs.device, dtype=gs.tc_float), drive_idx)

        max_norm_err = 0.0
        max_normal_err = 0.0
        max_support_err = 0.0
        max_grip = 0.0
        for _ in range(15):
            scene.step()
            contacts = obj.get_contacts(with_entity=robot, exclude_self_contact=True)
            link_a, link_b = contacts["link_a"], contacts["link_b"]
            force_a, force_b = contacts["force_a"], contacts["force_b"]
            valid = contacts["valid_mask"]
            for idx_link, sensor in ((left.idx, s_left), (right.idx, s_right)):
                net = torch.where((valid & (link_a == idx_link)).unsqueeze(-1), force_a, 0.0).sum(dim=1) + torch.where(
                    (valid & (link_b == idx_link)).unsqueeze(-1), force_b, 0.0
                ).sum(dim=1)
                ref_norm = torch.linalg.vector_norm(net, dim=-1)
                link_obj = left if idx_link == left.idx else right
                pad_n = transform_by_quat(net.new_tensor((0.0, 1.0, 0.0)), link_obj.get_quat())
                ref_pad = (net * pad_n).sum(dim=-1).abs()
                vec = sensor.read()
                max_norm_err = max(max_norm_err, float((torch.linalg.vector_norm(vec, dim=-1) - ref_norm).abs().max()))
                max_normal_err = max(max_normal_err, float((vec[..., 1].abs() - ref_pad).abs().max()))
                max_grip = max(max_grip, float(ref_norm[:3].max()))

            tc = table.get_contacts()
            ta, tb = tc["link_a"] == table.links[0].idx, tc["link_b"] == table.links[0].idx
            other = torch.where(ta, tc["link_b"], tc["link_a"])
            t_force = torch.where(ta[..., None], tc["force_b"], tc["force_a"])
            obj_mask = tc["valid_mask"] & (ta | tb) & (other == obj.links[0].idx)
            ref_support = torch.where(obj_mask, t_force[..., 2], 0.0).sum(-1).clamp(min=0.0)
            sens_support = (-s_table_obj.read()[..., 2]).clamp(min=0.0)
            max_support_err = max(max_support_err, float((sens_support - ref_support).abs().max()))

        assert max_grip > 15.0
        assert max_norm_err < 1e-4
        assert max_normal_err < 1e-4
        assert max_support_err < 1e-5
        # Table collision in env 3 must be filtered out on finger sensors.
        assert float(torch.linalg.vector_norm(s_left.read()[3]).item()) == 0.0


@pytest.mark.gpu
def test_contact_force_sensor_delay_partial_reset_prevents_leak_gpu() -> None:
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")

    from ufactory.config import load_runtime_config
    from ufactory.robots.paths import robot_urdf
    from ufactory.simulation import GenesisRuntimeManager, configure_g2_mimic_constraints, make_rigid_options
    from ufactory.simulation.g2_adapter import configure_g2_drive

    n_envs = 2
    with GenesisRuntimeManager(load_runtime_config("xarm6").simulation):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.02, substeps=32),
            rigid_options=make_rigid_options(
                gs,
                constraint_solver="newton",
                friction_cone="elliptic",
                contact_resolution="signorini",
                enable_collision=True,
                enable_joint_limit=True,
                batch_dofs_info=True,
                iterations=50,
                noslip_iterations=0,
                constraint_timeconst=0.00125,
            ),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane(collision=False))
        scene.add_entity(gs.morphs.Box(size=(0.6, 0.9, 0.04), pos=(0.35, 0.15, -0.02), fixed=True))
        robot = scene.add_entity(gs.morphs.URDF(file=robot_urdf("xarm6", "assembly:gripper_g2:stl"), fixed=True))
        obj = scene.add_entity(gs.morphs.Box(size=(0.03, 0.03, 0.03), pos=(0.3, 0.0, 0.015)))

        left = robot.get_link("left_finger")
        s_left = add_contact_force_sensor(scene, left, keep_entities=(obj,), gs_module=gs, delay=0.04, noise=0.05)
        scene.build(n_envs=n_envs)
        configure_g2_mimic_constraints(robot)
        obj.set_mass(0.017)
        drive_idx, all_grip = configure_g2_drive(robot)
        ee = robot.get_link("link6")
        arm_idx = [robot.get_joint(f"joint{i}").dofs_idx_local[0] for i in range(1, 7)]
        pos = torch.tensor([[0.30, 0.0, 0.183]], device=gs.device, dtype=gs.tc_float).expand(n_envs, 3)
        quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=gs.device, dtype=gs.tc_float).expand(n_envs, 4)
        q = robot.inverse_kinematics(link=ee, pos=pos, quat=quat, dofs_idx_local=arm_idx)
        robot.set_dofs_position(q[:, arm_idx], arm_idx, zero_velocity=True)
        robot.control_dofs_position(q[:, arm_idx], arm_idx)
        robot.set_dofs_position(
            torch.full((n_envs, len(all_grip)), 0.35, device=gs.device, dtype=gs.tc_float),
            all_grip,
            zero_velocity=True,
        )
        robot.control_dofs_position(torch.full((n_envs, 1), 0.70, device=gs.device, dtype=gs.tc_float), drive_idx)

        for _ in range(16):
            scene.step()
        assert float(torch.linalg.vector_norm(s_left.read()[0]).item()) > 10.0
        assert float(torch.linalg.vector_norm(s_left.read_ground_truth()[0]).item()) > 10.0

        # Move env 0 cube away and perform partial sensor reset on env 0 only.
        env0 = torch.tensor([0], device=gs.device, dtype=torch.long)
        obj.set_pos(
            torch.tensor([[2.0, 2.0, 0.5]], device=gs.device, dtype=gs.tc_float), envs_idx=env0, zero_velocity=True
        )
        reset_scene_sensors(scene, env0)
        assert float(torch.linalg.vector_norm(s_left.read()[0]).item()) == 0.0

        scene.step()
        # Env 0 should reflect clean contact state without stale delayed force; env 1 remains intact.
        assert float(torch.linalg.vector_norm(s_left.read_ground_truth()[0]).item()) == 0.0
        assert float(torch.linalg.vector_norm(s_left.read()[0]).item()) < 1.0
        assert float(torch.linalg.vector_norm(s_left.read()[1]).item()) > 10.0


@pytest.mark.gpu
def test_bio_g2_mixed_filter_excludes_link_base_only_gpu() -> None:
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")

    from ufactory.config import load_runtime_config
    from ufactory.robots.assembly import compose_robot_urdf
    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager(load_runtime_config("xarm6").simulation):
        scene = gs.Scene(show_viewer=False)
        scene.add_entity(gs.morphs.Plane())
        table = scene.add_entity(gs.morphs.Box(size=(0.65, 0.70, 0.75), pos=(0.25, 0.0, 0.375), fixed=True))
        nest = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.02), pos=(0.3, -0.1, 0.76), fixed=True))
        robot = scene.add_entity(
            gs.morphs.URDF(
                file=compose_robot_urdf("xarm6_1305", "bio_gripper_g2"),
                pos=(0.0, 0.0, 0.75),
                fixed=True,
                merge_fixed_links=False,
            )
        )
        base_link = robot.get_link("link_base")
        sensor = add_contact_sensor(
            scene, table.links[0], keep_entities=(robot,), exclude_links=(base_link,), gs_module=gs
        )
        scene.build()

        filtered = set(int(i) for i in sensor._shared_metadata.filter_links_idx[0].tolist() if i >= 0)
        unfiltered = [
            link.idx
            for entity in (scene.entities[0], table, nest, robot)
            for link in entity.links
            if link.idx not in filtered
        ]
        assert unfiltered == [link.idx for link in robot.links if link.idx != base_link.idx]

        base_q = robot.get_link("bio_gripper_g2_base_link").get_quat()
        left_q = robot.get_link("bio_gripper_g2_left_finger").get_quat()
        right_q = robot.get_link("bio_gripper_g2_right_finger").get_quat()
        torch.testing.assert_close(left_q, base_q)
        torch.testing.assert_close(right_q, base_q)
