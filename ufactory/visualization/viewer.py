"""Deferred Genesis interactive viewer startup."""

from __future__ import annotations

import inspect
import sys
from typing import Any, Callable

from ufactory.simulation.compat import load_deferred_viewer_api
from ufactory.visualization.render_patch import install_present_hold


def patch_pyglet_screen() -> None:
    """Pyglet's RandR fallback reads ``is_primary`` on the plain Xlib screen."""
    if sys.platform != "linux":
        return
    try:
        from pyglet.display.xlib import XlibScreen
    except ImportError:
        return

    if not hasattr(XlibScreen, "is_primary"):
        XlibScreen.is_primary = False


def resolve_default_viewer_res(gs: Any, viewer_api: Any) -> tuple[int, int]:
    """Resolve default viewer window size, falling back when RandR reports 0x0."""
    patch_pyglet_screen()
    try:
        screen_height, _screen_width, screen_scale = gs.utils.try_get_display_size()
    except Exception as exc:
        gs.raise_exception_from("No display detected. Use `show_viewer=False` for headless mode.", exc)
    # Xwayland/RandR sessions can return (0, 0) instead of raising; mirror Genesis' 960p fallback.
    if not screen_height or screen_height <= 0 or not screen_scale or screen_scale <= 0:
        screen_height, screen_scale = 960, 1.0
    viewer_height = (screen_height * screen_scale) * viewer_api.default_height_ratio
    viewer_width = viewer_height / viewer_api.default_aspect_ratio
    return (int(viewer_width), int(viewer_height))


def _accepts_keyword_arg(func: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    if param is not None and param.kind is not inspect.Parameter.POSITIONAL_ONLY:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def sync_rasterizer_context(context: Any) -> None:
    """Force-upload current scene poses to the rasterizer across Genesis 1.4.2–1.5.1+."""
    update = getattr(context, "update", None)
    if not callable(update):
        return
    if _accepts_keyword_arg(update, "force_render"):
        update(force_render=True)
        return
    reset = getattr(context, "reset", None)
    if callable(reset):
        reset()
    update()


def prime_visual_states(scene: Any) -> None:
    """Upload current physics poses into the rasterizer before any window exists.

    ``Visualizer.update`` is a no-op without a viewer, so ``set_qpos`` and
    settle steps do not reach the render graph. Priming here makes the first
    visible frame show the home pose instead of the URDF default.
    """

    visualizer = getattr(scene, "visualizer", None)
    if visualizer is None:
        return
    context = getattr(visualizer, "_context", None)
    if context is None:
        return
    sync_rasterizer_context(context)


def reset_viewer_aspect_ratio(viewer: Any) -> bool:
    """Clear fixed aspect ratios so interactive viewports track window resizing."""
    pv = getattr(viewer, "_pyrender_viewer", None)
    if pv is None:
        return False
    updated = False
    cam_node = getattr(pv, "_camera_node", None)
    cam = getattr(cam_node, "camera", None)
    if cam is not None and hasattr(cam, "aspect_ratio"):
        cam.aspect_ratio = None
        updated = True
    default_cam = getattr(pv, "_default_persp_cam", None)
    if default_cam is not None and hasattr(default_cam, "aspect_ratio"):
        default_cam.aspect_ratio = None
        updated = True
    return updated


def start_deferred_viewer(scene: Any, *, kinematic_mirror: bool = False) -> None:
    """Open the interactive viewer after the scene has been initialized and warmed up.

    ``kinematic_mirror`` disables Genesis' simulation-time pacer.  A real-robot
    mirror is already paced by the servo callback, so letting ``Viewer.update``
    sleep to the same scene rate creates a second, drifting 50 Hz clock beside
    the safety-critical sender.
    """
    visualizer = scene.visualizer
    if visualizer.viewer is not None:
        if kinematic_mirror:
            visualizer.viewer.realtime_factor = None
        return

    import genesis as gs

    viewer_api = load_deferred_viewer_api(gs)

    live_other_scenes = [
        scene_ref() for scene_ref in gs._scene_registry if scene_ref() is not None and scene_ref() is not scene
    ]
    if live_other_scenes:
        gs.raise_exception(
            "Interactive viewer not supported when managing multiple scenes. Please set `show_viewer=False` "
            "or call `del scene`."
        )

    viewer_options = getattr(scene, "viewer_options", None)
    if viewer_options is None and hasattr(scene, "options"):
        viewer_options = getattr(scene.options, "viewer", None)
    if viewer_options is None:
        gs.raise_exception("Scene has no viewer options configured.")
    if kinematic_mirror:
        viewer_options.realtime_factor = None
        # An in-process mirror uploads poses at up to 15 Hz. Repainting the unchanged frame at
        # the simulation default (50-60 Hz) only competes with the real sender.
        viewer_options.refresh_rate = min(int(viewer_options.refresh_rate), 15)
        if hasattr(viewer_options, "update_on_setters"):
            viewer_options.update_on_setters = False
    if viewer_options.res is None:
        viewer_options.res = resolve_default_viewer_res(gs, viewer_api)
    else:
        patch_pyglet_screen()
    if viewer_options.run_in_thread is None:
        if sys.platform == "linux":
            viewer_options.run_in_thread = True
        elif sys.platform == "darwin":
            viewer_options.run_in_thread = False
        elif sys.platform == "win32":
            viewer_options.run_in_thread = True
    if sys.platform == "darwin" and viewer_options.run_in_thread:
        gs.raise_exception("Running viewer in background thread is not supported on MacOS.")

    install_present_hold()
    prime_visual_states(scene)
    viewer = viewer_api.viewer_type(viewer_options, visualizer._context)
    visualizer._viewer = viewer
    if getattr(visualizer, "_rasterizer", None) is not None:
        visualizer._rasterizer._viewer = viewer
        visualizer._rasterizer._offscreen = False
    viewer.build(scene)
    reset_viewer_aspect_ratio(viewer)
    visualizer.viewer_lock = viewer.lock
    # viewer.build() already resets the visualizer; avoid a redundant reset
    # after the window becomes visible to prevent a black-frame flash.
