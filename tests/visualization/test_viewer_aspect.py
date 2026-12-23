"""Unit tests for deferred viewer aspect-ratio reset."""

from __future__ import annotations

from types import SimpleNamespace

from ufactory.visualization.viewer import reset_viewer_aspect_ratio


def test_reset_viewer_aspect_ratio_clears_both_cameras() -> None:
    cam = SimpleNamespace(aspect_ratio=1.333)
    default_cam = SimpleNamespace(aspect_ratio=1.777)
    viewer = SimpleNamespace(
        _pyrender_viewer=SimpleNamespace(
            _camera_node=SimpleNamespace(camera=cam),
            _default_persp_cam=default_cam,
        )
    )
    assert reset_viewer_aspect_ratio(viewer) is True
    assert cam.aspect_ratio is None
    assert default_cam.aspect_ratio is None


def test_reset_viewer_aspect_ratio_handles_missing_pyrender_viewer() -> None:
    assert reset_viewer_aspect_ratio(SimpleNamespace()) is False
    assert reset_viewer_aspect_ratio(SimpleNamespace(_pyrender_viewer=None)) is False
