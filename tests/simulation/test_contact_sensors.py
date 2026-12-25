"""Unit and GPU tests for Genesis native ContactForce / Contact sensor helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ufactory.simulation.compat import GenesisCompatibilityError
from ufactory.simulation.contact_sensors import (
    add_contact_force_sensor,
    add_contact_sensor,
    contact_sensor_filter_link_ids,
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


def test_contact_sensor_filter_link_ids_supports_v17_and_legacy() -> None:
    import numpy as np

    # Genesis >= 1.7.0 Quadrants-style table exposing to_numpy().
    class _FakeQdTable:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data

        def to_numpy(self) -> np.ndarray:
            return self._data

    table_v17 = _FakeQdTable(np.array([[0, 3, -1, 5], [-1, -1, -1, -1], [2, -1, 4, -1]], dtype=np.int32))
    sensor_v17_0 = SimpleNamespace(
        _array=SimpleNamespace(filter_info=SimpleNamespace(filter_links_idx=table_v17)), _idx_local=0
    )
    sensor_v17_1 = SimpleNamespace(
        _array=SimpleNamespace(filter_info=SimpleNamespace(filter_links_idx=table_v17)), _idx_local=1
    )
    assert contact_sensor_filter_link_ids(sensor_v17_0) == (0, 3, 5)
    assert contact_sensor_filter_link_ids(sensor_v17_1) == ()

    # Genesis >= 1.7.0 plain Python list/ndarray table.
    sensor_v17_list = SimpleNamespace(
        _array=SimpleNamespace(filter_info=SimpleNamespace(filter_links_idx=[[1, -1, 2]])),
        _idx_local=0,
    )
    assert contact_sensor_filter_link_ids(sensor_v17_list) == (1, 2)

    # Genesis >= 1.7.0 missing _idx_local fails fast.
    sensor_v17_missing_idx = SimpleNamespace(
        _array=SimpleNamespace(filter_info=SimpleNamespace(filter_links_idx=table_v17))
    )
    with pytest.raises(GenesisCompatibilityError, match="_idx_local"):
        contact_sensor_filter_link_ids(sensor_v17_missing_idx)

    # Legacy Genesis 1.4.2-1.6.0 _shared_metadata fallback.
    legacy_sensor = SimpleNamespace(
        _shared_metadata=SimpleNamespace(filter_links_idx=np.array([[9, -1], [4, 7]], dtype=np.int32)),
        _idx=1,
    )
    assert contact_sensor_filter_link_ids(legacy_sensor) == (4, 7)

    # Neither structure available fails fast.
    with pytest.raises(GenesisCompatibilityError, match="filter_links_idx"):
        contact_sensor_filter_link_ids(SimpleNamespace())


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


def test_reset_scene_sensors_clears_random_walk_in_place() -> None:
    torch = pytest.importorskip("torch")

    rw_buf = torch.tensor([[0.25, -0.1, 0.05], [-0.3, 0.4, -0.2]], dtype=torch.float32)
    empty_buf = torch.zeros((0, 0), dtype=torch.float32)
    metadata_map = {
        "ContactForceSensor": SimpleNamespace(_cur_random_walk=rw_buf),
        "EmptySensor": SimpleNamespace(_cur_random_walk=empty_buf),
        "CameraSensor": SimpleNamespace(),
    }
    calls: list[object] = []

    def sanitize(envs_idx: object) -> torch.Tensor:
        if envs_idx is None:
            return torch.tensor([0, 1], dtype=torch.int32)
        return torch.as_tensor(envs_idx, dtype=torch.int32).reshape(-1)

    def manager_reset(*, envs_idx: object = None) -> None:
        calls.append(envs_idx)
        # Replicate Genesis SimpleSensor.reset fancy-indexing copy bug: fill_ does not mutate rw_buf.
        idx = sanitize(envs_idx)
        rw_buf[idx, ...].fill_(0.0)

    scene = SimpleNamespace(
        _sim=SimpleNamespace(
            sanitize_envs_idx=sanitize,
            _sensor_manager=SimpleNamespace(reset=manager_reset, _sensors_metadata=metadata_map),
        )
    )

    reset_scene_sensors(scene, torch.tensor([0]))
    torch.testing.assert_close(rw_buf[0], torch.zeros(3))
    torch.testing.assert_close(rw_buf[1], torch.tensor([-0.3, 0.4, -0.2]))

    reset_scene_sensors(scene, None)
    torch.testing.assert_close(rw_buf, torch.zeros((2, 3)))
    assert len(calls) == 2

    # Fallback when sim lacks sanitize_envs_idx and envs_idx is None.
    rw_buf.copy_(torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))
    scene_no_sanitize = SimpleNamespace(
        _sim=SimpleNamespace(
            _sensor_manager=SimpleNamespace(reset=lambda *, envs_idx=None: None, _sensors_metadata=metadata_map),
        )
    )
    reset_scene_sensors(scene_no_sanitize, None)
    torch.testing.assert_close(rw_buf, torch.zeros((2, 3)))


def test_clear_sensor_random_walk_torch_int_and_bool_indices() -> None:
    torch = pytest.importorskip("torch")

    for dtype in (torch.int64, torch.int32):
        rw_buf = torch.tensor([[0.25, -0.1, 0.05], [-0.3, 0.4, -0.2], [0.1, 0.2, -0.3]], dtype=torch.float32)
        scene = SimpleNamespace(
            _sim=SimpleNamespace(
                sanitize_envs_idx=lambda envs_idx, _dtype=dtype: torch.as_tensor(envs_idx, dtype=_dtype).reshape(-1),
                _sensor_manager=SimpleNamespace(
                    reset=lambda *, envs_idx=None: None,
                    _sensors_metadata={"ContactForceSensor": SimpleNamespace(_cur_random_walk=rw_buf)},
                ),
            )
        )
        reset_scene_sensors(scene, [])
        torch.testing.assert_close(
            rw_buf,
            torch.tensor([[0.25, -0.1, 0.05], [-0.3, 0.4, -0.2], [0.1, 0.2, -0.3]], dtype=torch.float32),
        )
        reset_scene_sensors(scene, [0, 2])
        torch.testing.assert_close(rw_buf[0], torch.zeros(3))
        torch.testing.assert_close(rw_buf[1], torch.tensor([-0.3, 0.4, -0.2]))
        torch.testing.assert_close(rw_buf[2], torch.zeros(3))

    rw_bool = torch.tensor([[0.5, 0.6], [-0.4, 0.2], [0.7, -0.1]], dtype=torch.float32)
    scene_bool = SimpleNamespace(
        _sim=SimpleNamespace(
            sanitize_envs_idx=lambda envs_idx: envs_idx,
            _sensor_manager=SimpleNamespace(
                reset=lambda *, envs_idx=None: None,
                _sensors_metadata={"ContactForceSensor": SimpleNamespace(_cur_random_walk=rw_bool)},
            ),
        )
    )
    reset_scene_sensors(scene_bool, torch.tensor([True, False, True], dtype=torch.bool))
    torch.testing.assert_close(rw_bool[0], torch.zeros(2))
    torch.testing.assert_close(rw_bool[1], torch.tensor([-0.4, 0.2]))
    torch.testing.assert_close(rw_bool[2], torch.zeros(2))


def test_reset_scene_sensors_normalizes_python_bool_sequence_mask() -> None:
    torch = pytest.importorskip("torch")

    init_vals = torch.tensor([[0.2, -0.1], [-0.4, 0.3], [0.5, -0.6]], dtype=torch.float32)
    gt_buf = init_vals.clone()
    rw_buf = init_vals.clone()
    calls: list[object] = []

    def sanitize(envs_idx: object) -> torch.Tensor:
        if envs_idx is None:
            return torch.tensor([0, 1, 2], dtype=torch.int32)
        if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
            return torch.where(envs_idx)[0].to(dtype=torch.int32)
        # Replicate Genesis sanitize_index bug: Python bool lists/tuples are cast as integers.
        return torch.as_tensor(envs_idx, dtype=torch.int32).reshape(-1)

    def manager_reset(*, envs_idx: object = None) -> None:
        calls.append(envs_idx)
        gt_buf[sanitize(envs_idx)] = 0.0

    scene = SimpleNamespace(
        _sim=SimpleNamespace(
            sanitize_envs_idx=sanitize,
            _sensor_manager=SimpleNamespace(
                reset=manager_reset,
                _sensors_metadata={"ContactForceSensor": SimpleNamespace(_cur_random_walk=rw_buf)},
            ),
        )
    )

    reset_scene_sensors(scene, [True, False, True])
    assert isinstance(calls[-1], torch.Tensor) and calls[-1].dtype == torch.bool
    torch.testing.assert_close(gt_buf[0], torch.zeros(2))
    torch.testing.assert_close(gt_buf[1], init_vals[1])
    torch.testing.assert_close(gt_buf[2], torch.zeros(2))
    torch.testing.assert_close(rw_buf, gt_buf)

    gt_buf.copy_(init_vals)
    rw_buf.copy_(init_vals)
    reset_scene_sensors(scene, (False, True, False))
    assert isinstance(calls[-1], torch.Tensor) and calls[-1].dtype == torch.bool
    torch.testing.assert_close(gt_buf[0], init_vals[0])
    torch.testing.assert_close(gt_buf[1], torch.zeros(2))
    torch.testing.assert_close(gt_buf[2], init_vals[2])
    torch.testing.assert_close(rw_buf, gt_buf)

    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        gt_buf.copy_(init_vals)
        rw_buf.copy_(init_vals)
        reset_scene_sensors(scene, [np.bool_(True), np.bool_(False), np.bool_(True)])
        assert isinstance(calls[-1], torch.Tensor) and calls[-1].dtype == torch.bool
        torch.testing.assert_close(gt_buf[0], torch.zeros(2))
        torch.testing.assert_close(gt_buf[1], init_vals[1])
        torch.testing.assert_close(gt_buf[2], torch.zeros(2))
        torch.testing.assert_close(rw_buf, gt_buf)

    gt_buf.copy_(init_vals)
    rw_buf.copy_(init_vals)
    reset_scene_sensors(scene, [])
    assert isinstance(calls[-1], list) and calls[-1] == []
    torch.testing.assert_close(gt_buf, init_vals)
    torch.testing.assert_close(rw_buf, init_vals)

    reset_scene_sensors(scene, [0, 2])
    assert isinstance(calls[-1], list) and calls[-1] == [0, 2]
    torch.testing.assert_close(gt_buf[0], torch.zeros(2))
    torch.testing.assert_close(gt_buf[1], init_vals[1])
    torch.testing.assert_close(gt_buf[2], torch.zeros(2))
    torch.testing.assert_close(rw_buf, gt_buf)


def test_normalize_envs_idx_rejects_bool_scalars_and_mixed_sequences() -> None:
    import numpy as np

    from ufactory.simulation.compat import normalize_envs_idx

    for scalar in (True, False, np.bool_(True), np.bool_(False), np.array(True), np.array(False)):
        with pytest.raises(ValueError, match="boolean scalar"):
            normalize_envs_idx(scalar)
    for mixed in ([True, 0], (0, False), [np.bool_(True), 1], [np.array(True), 1]):
        with pytest.raises(ValueError, match="cannot mix"):
            normalize_envs_idx(mixed)

    np_mask = normalize_envs_idx([np.array(True), np.array(False), np.array(True)])
    assert np_mask.tolist() == [True, False, True]
    assert str(np_mask.dtype) in {"torch.bool", "bool"}
    assert normalize_envs_idx([np.array(0), np.array(2)]) == [0, 2]
    assert normalize_envs_idx((np.array(0), 2)) == (0, 2)
    plain = [0, 2]
    assert normalize_envs_idx(plain) is plain

    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        m = torch.tensor([True, False, True])
        for seq in (list(m), tuple(m)):
            norm = normalize_envs_idx(seq)
            assert isinstance(norm, torch.Tensor) and norm.dtype == torch.bool
            assert norm.tolist() == [True, False, True]
        with pytest.raises(ValueError, match="boolean scalar"):
            normalize_envs_idx(torch.tensor(True))
        for mixed_t in ([torch.tensor(True), 0], [torch.tensor(True), torch.tensor(0)]):
            with pytest.raises(ValueError, match="cannot mix"):
                normalize_envs_idx(mixed_t)
        assert normalize_envs_idx(list(torch.tensor([0, 2]))) == [0, 2]

        init_vals = torch.tensor([[0.2, -0.1], [-0.4, 0.3], [0.5, -0.6]], dtype=torch.float32)
        gt_buf = init_vals.clone()
        rw_buf = init_vals.clone()

        def sanitize(envs_idx: object) -> torch.Tensor:
            if isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool:
                return torch.where(envs_idx)[0].to(dtype=torch.int32)
            return torch.as_tensor(envs_idx, dtype=torch.int32).reshape(-1)

        def manager_reset(*, envs_idx: object = None) -> None:
            gt_buf[sanitize(envs_idx)] = 0.0

        scene = SimpleNamespace(
            _sim=SimpleNamespace(
                sanitize_envs_idx=sanitize,
                _sensor_manager=SimpleNamespace(
                    reset=manager_reset,
                    _sensors_metadata={"ContactForceSensor": SimpleNamespace(_cur_random_walk=rw_buf)},
                ),
            )
        )
        reset_scene_sensors(scene, list(torch.tensor([True, False, True])))
        torch.testing.assert_close(gt_buf[0], torch.zeros(2))
        torch.testing.assert_close(gt_buf[1], init_vals[1])
        torch.testing.assert_close(gt_buf[2], torch.zeros(2))
        torch.testing.assert_close(rw_buf, gt_buf)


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

        # Env 0..2 squeeze the cube cleanly; env 3 moves the cube away and presses the gripper onto the table.
        obj.set_pos(
            torch.tensor([[0.50, 0.40, 0.015]], device=gs.device, dtype=gs.tc_float),
            envs_idx=[3],
            zero_velocity=True,
        )
        pos_init = torch.tensor(
            [[0.30, 0.0, 0.183], [0.30, 0.0, 0.183], [0.30, 0.0, 0.183], [0.30, 0.0, 0.178]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        pos_cmd = torch.tensor(
            [[0.30, 0.0, 0.183], [0.30, 0.0, 0.183], [0.30, 0.0, 0.183], [0.30, 0.0, 0.168]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=gs.device, dtype=gs.tc_float).expand(n_envs, 4)
        q_init = robot.inverse_kinematics(link=ee, pos=pos_init, quat=quat, dofs_idx_local=arm_idx)
        q_cmd = robot.inverse_kinematics(link=ee, pos=pos_cmd, quat=quat, dofs_idx_local=arm_idx)
        robot.set_dofs_position(q_init[:, arm_idx], arm_idx, zero_velocity=True)
        robot.control_dofs_position(q_cmd[:, arm_idx], arm_idx)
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
        # Verify env 3 fingers actually contacted the table before asserting the filtered sensor reads zero.
        tc_final = table.get_contacts(with_entity=robot)
        ta_f, tb_f = tc_final["link_a"] == table.links[0].idx, tc_final["link_b"] == table.links[0].idx
        other_f = torch.where(ta_f, tc_final["link_b"], tc_final["link_a"])
        table_f = torch.where(ta_f[..., None], tc_final["force_b"], tc_final["force_a"])
        left_table_mask = tc_final["valid_mask"] & (ta_f | tb_f) & (other_f == left.idx)
        right_table_mask = tc_final["valid_mask"] & (ta_f | tb_f) & (other_f == right.idx)
        assert float(torch.linalg.vector_norm(table_f[3] * left_table_mask[3, ..., None], dim=-1).sum().item()) > 1.0
        assert float(torch.linalg.vector_norm(table_f[3] * right_table_mask[3, ..., None], dim=-1).sum().item()) > 1.0
        # Table collision in env 3 must be filtered out on both finger sensors.
        assert float(torch.linalg.vector_norm(s_left.read()[3]).item()) == 0.0
        assert float(torch.linalg.vector_norm(s_right.read()[3]).item()) == 0.0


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

        for _ in range(3):
            scene.step()
            # Env 0 should reflect clean contact state across the entire 2-step delay ring; env 1 remains intact.
            assert float(torch.linalg.vector_norm(s_left.read_ground_truth()[0]).item()) == 0.0
            assert float(torch.linalg.vector_norm(s_left.read()[0]).item()) < 0.5
            assert float(torch.linalg.vector_norm(s_left.read()[1]).item()) > 10.0


@pytest.mark.gpu
def test_contact_force_sensor_random_walk_partial_reset_gpu() -> None:
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")

    from ufactory.config import load_runtime_config
    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager(load_runtime_config("xarm6").simulation):
        scene = gs.Scene(
            show_viewer=False,
            sim_options=gs.options.SimOptions(dt=0.02, gravity=(0, 0, 0)),
        )
        a = scene.add_entity(gs.morphs.Box(size=(0.1,) * 3, fixed=True))
        b = scene.add_entity(gs.morphs.Box(size=(0.1,) * 3, pos=(0, 0, 0.5)))
        sensor = add_contact_force_sensor(scene, b.links[0], keep_entities=(a,), gs_module=gs, random_walk=0.05)
        sensor2 = add_contact_force_sensor(scene, b.links[0], keep_entities=(a,), gs_module=gs, random_walk=0.01)
        scene.build(n_envs=3)

        for _ in range(4):
            scene.step()
        before = sensor.read().clone()
        before2 = sensor2.read().clone()
        assert float(torch.linalg.vector_norm(before[0]).item()) > 0.0
        assert float(torch.linalg.vector_norm(before[1]).item()) > 0.0
        assert float(torch.linalg.vector_norm(before[2]).item()) > 0.0
        assert float(torch.linalg.vector_norm(before2[0]).item()) > 0.0
        assert float(torch.linalg.vector_norm(before2[1]).item()) > 0.0
        assert float(torch.linalg.vector_norm(before2[2]).item()) > 0.0

        reset_scene_sensors(scene, [True, False, True])
        torch.testing.assert_close(sensor.read()[0], torch.zeros(3, device=gs.device))
        torch.testing.assert_close(sensor.read()[1], before[1])
        torch.testing.assert_close(sensor.read()[2], torch.zeros(3, device=gs.device))
        torch.testing.assert_close(sensor2.read()[0], torch.zeros(3, device=gs.device))
        torch.testing.assert_close(sensor2.read()[1], before2[1])
        torch.testing.assert_close(sensor2.read()[2], torch.zeros(3, device=gs.device))

        # Keep the *other* sensor above gs.EPS so Genesis's shared has_any_random_walk stays True,
        # genuinely proving _clear_sensor_random_walk zeroed _cur_random_walk in memory.
        sensor.set_random_walk(0.0)
        scene.step()
        torch.testing.assert_close(sensor.read()[0], torch.zeros(3, device=gs.device))
        torch.testing.assert_close(sensor.read()[1], before[1])
        torch.testing.assert_close(sensor.read()[2], torch.zeros(3, device=gs.device))
        torch.testing.assert_close(sensor.read_ground_truth(), torch.zeros((3, 3), device=gs.device))
        torch.testing.assert_close(sensor2.read_ground_truth(), torch.zeros((3, 3), device=gs.device))

        # Swap roles: freeze sensor2 while sensor stays at 0.05 to verify partial reset on env 1.
        before2_step = sensor2.read().clone()
        sensor.set_random_walk(0.05)
        sensor2.set_random_walk(0.0)
        env1 = torch.tensor([1], device=gs.device, dtype=torch.long)
        reset_scene_sensors(scene, env1)
        scene.step()
        torch.testing.assert_close(sensor2.read()[0], before2_step[0])
        torch.testing.assert_close(sensor2.read()[1], torch.zeros(3, device=gs.device))
        torch.testing.assert_close(sensor2.read()[2], before2_step[2])

        sensor2.set_random_walk(0.01)
        for _ in range(4):
            scene.step()
        after = sensor.read()
        after2 = sensor2.read()
        assert float(torch.linalg.vector_norm(after[0]).item()) > 0.0
        assert float(torch.linalg.vector_norm(after[1]).item()) > 0.0
        assert float(torch.linalg.vector_norm(after[2]).item()) > 0.0
        assert float(torch.linalg.vector_norm(after2[0]).item()) > 0.0
        assert float(torch.linalg.vector_norm(after2[1]).item()) > 0.0
        assert float(torch.linalg.vector_norm(after2[2]).item()) > 0.0

        # Verify full reset clears _cur_random_walk for both sensors while has_any_random_walk stays True.
        reset_scene_sensors(scene, None)
        sensor.set_random_walk(0.0)
        scene.step()
        torch.testing.assert_close(sensor.read(), torch.zeros((3, 3), device=gs.device))

        reset_scene_sensors(scene, None)
        sensor.set_random_walk(0.05)
        sensor2.set_random_walk(0.0)
        scene.step()
        torch.testing.assert_close(sensor2.read(), torch.zeros((3, 3), device=gs.device))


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

        filtered = set(contact_sensor_filter_link_ids(sensor))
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


def test_robot_base_link_returns_root_and_rejects_empty() -> None:
    from ufactory.simulation import robot_base_link

    root = SimpleNamespace(name="world", idx=0)
    other = SimpleNamespace(name="link1", idx=1)
    assert robot_base_link(SimpleNamespace(links=[root, other])) is root
    with pytest.raises(ValueError, match="no links"):
        robot_base_link(SimpleNamespace(links=[]))
