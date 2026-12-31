"""Environment setup and output directories shared by RL examples."""

from __future__ import annotations

import os
import shutil
import sys
from importlib import metadata
from pathlib import Path

from ufactory.simulation.runtime import configure_cache_environment
from ufactory.visualization.viewer import patch_pyglet_screen as patch_pyglet_screen

TRAINING_CACHE_ENV_VARS = (
    ("XDG_CACHE_HOME", "xdg"),
    ("NUMBA_CACHE_DIR", "numba"),
    ("GS_CACHE_FILE_PATH", "genesis"),
    ("QD_OFFLINE_CACHE_FILE_PATH", "quadrants"),
    ("CUDA_CACHE_PATH", "cuda"),
    ("__GL_SHADER_DISK_CACHE_PATH", "gl"),
    ("TORCH_HOME", "torch"),
    ("MPLCONFIGDIR", "matplotlib"),
)


def setup_training_env(
    cache_root: Path, *, project_root: Path, viewer: bool = False, viewer_platform: str | None = None
) -> None:
    """Keep generated caches in the checkout; configure GLX before its imports."""
    cache_root = Path(cache_root).expanduser().resolve()
    if not cache_root.is_relative_to(project_root.resolve()):
        raise ValueError("training caches must stay inside the project directory")
    configure_cache_environment(cache_root, override=True, variables=TRAINING_CACHE_ENV_VARS)
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if viewer and (viewer_platform == "glx" or os.environ.get("DISPLAY")):
        if viewer_platform is not None:
            os.environ["PYOPENGL_PLATFORM"] = viewer_platform
        else:
            os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
        import pyglet

        pyglet.options["shadow_window"] = False
        patch_pyglet_screen()
    elif viewer:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


RSL_RL_VERSION_SPEC = ">=5.5.0,<7"
SB3_VERSION_SPEC = ">=2.4,<3"
GYMNASIUM_VERSION_SPEC = ">=1.0,<2"


def check_rsl_rl_installed(policy: str) -> None:
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    spec = SpecifierSet(RSL_RL_VERSION_SPEC)
    try:
        try:
            metadata.version("rsl-rl")
        except metadata.PackageNotFoundError:
            rsl_ver = Version(metadata.version("rsl-rl-lib"))
            if rsl_ver in spec:
                return
    except metadata.PackageNotFoundError:
        pass
    raise ImportError(
        f"Please uninstall 'rsl_rl' and install 'rsl-rl-lib{RSL_RL_VERSION_SPEC}' for the {policy} policy."
    )


def check_sb3_installed(policy: str) -> None:
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    sb3_spec = SpecifierSet(SB3_VERSION_SPEC)
    gym_spec = SpecifierSet(GYMNASIUM_VERSION_SPEC)
    try:
        sb3_ver = Version(metadata.version("stable-baselines3"))
        gym_ver = Version(metadata.version("gymnasium"))
    except metadata.PackageNotFoundError as exc:
        raise ImportError(
            f"Please install 'stable-baselines3{SB3_VERSION_SPEC}' and 'gymnasium{GYMNASIUM_VERSION_SPEC}' "
            f'(e.g. `pip install -e ".[rl]"`) for the {policy} policy.'
        ) from exc
    if sb3_ver not in sb3_spec or gym_ver not in gym_spec:
        raise ImportError(
            f"Requires stable-baselines3{SB3_VERSION_SPEC} and gymnasium{GYMNASIUM_VERSION_SPEC} for {policy}; "
            f"found stable-baselines3={sb3_ver}, gymnasium={gym_ver}."
        )


def require_checkpoint(path: Path, *, train_command: str, output_root: str) -> Path:
    checkpoint = path.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint}. Train first with "
            f"`{train_command}`; "
            f"checkpoints are written under {output_root}/<exp-name>/."
        )
    config = checkpoint.parent / "config.yaml"
    if not config.is_file():
        raise FileNotFoundError(f"missing training config beside checkpoint: {config}")
    return checkpoint


def prepare_log_dir(path: Path, *, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"training directory already exists: {path}; pass --overwrite to replace it")
        shutil.rmtree(path)
    path.mkdir(parents=True)
