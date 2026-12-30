from __future__ import annotations

import numpy as np
import pytest

from ufactory.config import RepositoryAssetLocator, load_runtime_config
from ufactory.robots.assembly import resolve_robot_urdf
from ufactory.safety.adapters import EnvironmentObstacle, MujocoCollisionBackend, StageAwareObjectCollisionBackend


@pytest.fixture()
def collision_backend() -> tuple[object, MujocoCollisionBackend]:
    pytest.importorskip("mujoco")
    config = load_runtime_config("xarm6", task="packaging_showcase")
    urdf = resolve_robot_urdf(
        config.robot.key,
        config.robot.urdf,
        assets_dir=config.robot.assets_dir,
        locator=RepositoryAssetLocator.discover(),
    )
    backend = MujocoCollisionBackend(
        urdf,
        joint_names=config.robot.joint_names,
        ee_link=config.robot.ee_link,
        passive_joint_positions={config.gripper.drive_joint: config.gripper.open_drive},
        tool_root_link=config.robot.ee_link,
        obstacles=(
            EnvironmentObstacle("table", (1.2, 1.2, 0.05), (0.3, 0.0, -0.025)),
            EnvironmentObstacle("object", (0.03, 0.03, 0.03), (0.30, 0.0, 0.015)),
        ),
    )
    return config, backend


def test_margin_query_matches_exact_unsafe_pairs_and_restores_pair_margins(collision_backend) -> None:
    config, backend = collision_backend
    q = np.asarray(config.arm.default_qpos_rad, dtype=np.float64)
    margin = float(config.safety.min_collision_distance_m)
    urdf = resolve_robot_urdf(
        config.robot.key,
        config.robot.urdf,
        assets_dir=config.robot.assets_dir,
        locator=RepositoryAssetLocator.discover(),
    )
    link6_pos, _ = backend.body_pose_in_base("link6", q, gripper_drive=config.gripper.open_drive)
    # Place three probes around link6: penetrating, within margin (0 < d < margin), and beyond margin + 1 mm.
    probe_size = (0.04, 0.04, 0.04)
    probe_backend = MujocoCollisionBackend(
        urdf,
        joint_names=config.robot.joint_names,
        ee_link=config.robot.ee_link,
        passive_joint_positions={config.gripper.drive_joint: config.gripper.open_drive},
        tool_root_link=config.robot.ee_link,
        obstacles=(
            EnvironmentObstacle("table", (1.2, 1.2, 0.05), (0.3, 0.0, -0.025)),
            EnvironmentObstacle(
                "probe_hit", probe_size, (float(link6_pos[0]), float(link6_pos[1]), float(link6_pos[2]))
            ),
            EnvironmentObstacle(
                "probe_near", probe_size, (float(link6_pos[0]), float(link6_pos[1]), float(link6_pos[2]))
            ),
            EnvironmentObstacle(
                "probe_far", probe_size, (float(link6_pos[0]), float(link6_pos[1]), float(link6_pos[2]))
            ),
        ),
    )
    # Place reference center along +Y (clear of the XZ arm plane) and shift along -Y so:
    # - probe_hit penetrates by ~2 mm (d < 0),
    # - probe_near sits strictly inside (0, margin),
    # - probe_far sits beyond margin + 1 mm.
    test_center_base = np.array([float(link6_pos[0]), float(link6_pos[1]) + 0.15, float(link6_pos[2])])
    probe_backend.set_obstacle_center("probe_hit", tuple(test_center_base))
    probe_backend.set_obstacle_center("probe_near", tuple(test_center_base))
    probe_backend.set_obstacle_center("probe_far", tuple(test_center_base))
    d_ref = min(
        r.min_distance_m
        for r in probe_backend.check_all(q, stage="start", gripper_drive=config.gripper.open_drive)
        if r.link_b == "probe_hit"
    )
    dx_hit = d_ref + 0.002
    dx_near = d_ref - 0.5 * margin
    dx_far = d_ref - margin - 0.003
    probe_backend.set_obstacle_center(
        "probe_hit",
        (float(test_center_base[0]), float(test_center_base[1] - dx_hit), float(test_center_base[2])),
    )
    probe_backend.set_obstacle_center(
        "probe_near",
        (float(test_center_base[0]), float(test_center_base[1] - dx_near), float(test_center_base[2])),
    )
    probe_backend.set_obstacle_center(
        "probe_far",
        (float(test_center_base[0]), float(test_center_base[1] - dx_far), float(test_center_base[2])),
    )

    initial_margins = probe_backend.model.pair_margin.copy()
    exact = probe_backend.check_all(q, stage="start", gripper_drive=config.gripper.open_drive)
    expected = tuple(result for result in exact if result.colliding or result.min_distance_m <= margin)
    assert len(expected) > 0
    hit_results = [r for r in exact if r.link_b == "probe_hit"]
    near_results = [r for r in exact if r.link_b == "probe_near"]
    far_results = [r for r in exact if r.link_b == "probe_far"]
    assert any(r.colliding and r.min_distance_m < 0.0 for r in hit_results)
    assert any((not r.colliding) and 0.0 < r.min_distance_m < margin for r in near_results)
    assert all((not r.colliding) and r.min_distance_m > margin + 0.001 for r in far_results)

    candidates = probe_backend.check_all_within_margin(
        q,
        stage="start",
        gripper_drive=config.gripper.open_drive,
        margin_m=margin,
    )

    assert [(item.link_a, item.link_b, item.environment) for item in candidates] == [
        (item.link_a, item.link_b, item.environment) for item in expected
    ]
    cand_obs = {item.link_b for item in candidates}
    assert "probe_hit" in cand_obs
    assert "probe_near" in cand_obs
    assert "probe_far" not in cand_obs
    for candidate, exact_result in zip(candidates, expected, strict=True):
        assert candidate.colliding is exact_result.colliding
        assert candidate.min_distance_m == pytest.approx(exact_result.min_distance_m, abs=1e-9)
    np.testing.assert_array_equal(probe_backend.model.pair_margin, initial_margins)

    exact_after = probe_backend.check_all(q, stage="start", gripper_drive=config.gripper.open_drive)
    assert [item.colliding for item in exact_after] == [item.colliding for item in exact]
    assert [item.min_distance_m for item in exact_after] == pytest.approx(
        [item.min_distance_m for item in exact],
        abs=1e-9,
    )


@pytest.mark.parametrize("margin", [-0.001, np.nan, np.inf])
def test_margin_query_rejects_invalid_margin(collision_backend, margin: float) -> None:
    config, backend = collision_backend
    with pytest.raises(ValueError, match="margin"):
        backend.check_all_within_margin(
            np.asarray(config.arm.default_qpos_rad, dtype=np.float64),
            stage="start",
            gripper_drive=config.gripper.open_drive,
            margin_m=margin,
        )


def test_margin_query_restores_pair_margins_when_collision_fails(collision_backend, monkeypatch) -> None:
    config, backend = collision_backend
    initial_margins = backend.model.pair_margin.copy()

    def fail_collision(*args, **kwargs):
        raise RuntimeError("synthetic collision failure")

    monkeypatch.setattr(backend.mujoco, "mj_collision", fail_collision)
    with pytest.raises(RuntimeError, match="synthetic"):
        backend.check_all_within_margin(
            np.asarray(config.arm.default_qpos_rad, dtype=np.float64),
            stage="start",
            gripper_drive=config.gripper.open_drive,
            margin_m=config.safety.min_collision_distance_m,
        )
    np.testing.assert_array_equal(backend.model.pair_margin, initial_margins)


def test_stage_aware_margin_query_relocates_object(collision_backend) -> None:
    config, backend = collision_backend
    q = np.asarray(config.arm.default_qpos_rad, dtype=np.float64)
    link6_pos, _ = backend.body_pose_in_base("link6", q, gripper_drive=config.gripper.open_drive)
    spawn = (0.60, 0.40, 0.015)
    place = (float(link6_pos[0]), float(link6_pos[1]), float(link6_pos[2]))
    wrapped = StageAwareObjectCollisionBackend(
        backend,
        spawn_center_m=spawn,
        place_center_m=place,
        relocated_stages=("release",),
    )

    release_hits = wrapped.check_all_within_margin(
        q,
        stage="release",
        gripper_drive=config.gripper.open_drive,
        margin_m=config.safety.min_collision_distance_m,
    )
    np.testing.assert_allclose(backend.obstacle_center("object"), place)
    assert any(item.link_b == "object" and item.colliding for item in release_hits)

    start_hits = wrapped.check_all_within_margin(
        q,
        stage="start",
        gripper_drive=config.gripper.open_drive,
        margin_m=config.safety.min_collision_distance_m,
    )
    np.testing.assert_allclose(backend.obstacle_center("object"), spawn)
    assert not any(item.link_b == "object" and item.colliding for item in start_hits)
