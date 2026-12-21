"""Architectural boundaries for the task-oriented public examples."""

from __future__ import annotations

import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _python_sources(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)


def test_production_package_does_not_import_examples() -> None:
    failures = []
    for source in _python_sources(PROJECT_ROOT / "ufactory"):
        text = source.read_text(encoding="utf-8")
        if "from examples" in text or "import examples" in text:
            failures.append(source.relative_to(PROJECT_ROOT).as_posix())
    assert failures == []


def test_public_examples_do_not_modify_python_path_or_keep_bootstraps() -> None:
    failures = []
    for source in _python_sources(PROJECT_ROOT / "examples"):
        text = source.read_text(encoding="utf-8")
        if "sys.path" in text or source.name == "_bootstrap.py":
            failures.append(source.relative_to(PROJECT_ROOT).as_posix())
    assert failures == []


def test_task_oriented_examples_exist_and_legacy_paths_are_removed() -> None:
    expected = {
        "examples/visualization/view_robot.py",
        "examples/visualization/view_tool.py",
        "examples/kinematics/verify_robot.py",
        "examples/kinematics/verify_fk.py",
        "examples/kinematics/verify_ik.py",
        "examples/simulation/README.md",
        "examples/simulation/README_zh.md",
        "examples/simulation/pick_place/run.py",
        "examples/simulation/pick_place/runtime.example.yaml",
        "examples/simulation/pick_place/README.md",
        "examples/simulation/pick_place/README_zh.md",
        "examples/simulation/packaging/run.py",
        "examples/simulation/packaging/runtime.example.yaml",
        "examples/simulation/packaging/README.md",
        "examples/simulation/packaging/README_zh.md",
        "examples/rl/pick_place/env.py",
        "examples/rl/pick_place/expert.py",
        "examples/rl/pick_place/evaluate.py",
        "examples/rl/pick_place/metrics.py",
        "examples/rl/pick_place/recipe.yaml",
        "examples/rl/pick_place/runtime.py",
        "examples/rl/pick_place/run_seeds.py",
        "examples/rl/pick_place/train.py",
        "examples/rl/pick_place/visualize.py",
        "examples/rl/pick_place/README.md",
        "examples/rl/pick_place/README_zh.md",
        "examples/rl/reach/env.py",
        "examples/rl/reach/evaluate.py",
        "examples/rl/reach/recipe.yaml",
        "examples/rl/reach/train.py",
        "examples/rl/reach/visualize.py",
        "examples/rl/reach/realtime_env.py",
        "examples/rl/reach/realtime_viewer.py",
        "examples/rl/reach/runtime.py",
        "examples/rl/reach/run_experiments.py",
        "examples/rl/reach/README.md",
        "examples/rl/reach/README_zh.md",
    }
    assert all((PROJECT_ROOT / relative).is_file() for relative in expected)
    for removed in (
        "examples/rl/pick_place/contacts.py",
        "examples/visualization/view_gripper_g2.py",
        "examples/visualization/view_bio_gripper_g2.py",
        "examples/visualization/view_lite6_gripper.py",
    ):
        assert not (PROJECT_ROOT / removed).exists()
    assert not (PROJECT_ROOT / "examples" / "pick_place").exists()
    assert not (PROJECT_ROOT / "examples" / "packaging").exists()
    assert not (PROJECT_ROOT / "examples" / "rl" / "pick_place" / "pretrained").exists()


def test_core_dependencies_include_simulation_and_no_pinocchio_or_coal() -> None:
    from packaging.requirements import Requirement

    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    core_names = {Requirement(spec).name.lower() for spec in project["dependencies"]}
    for required in ("genesis-world", "mujoco", "trimesh"):
        assert required in core_names
    extras = project["optional-dependencies"]
    assert set(extras) == {"dev", "real", "rl"}
    all_names = {
        Requirement(spec).name.lower() for spec in [*project["dependencies"], *(d for g in extras.values() for d in g)]
    }
    assert {"pin", "pinocchio", "coal", "hpp-fcl"}.isdisjoint(all_names)
    real_names = {Requirement(spec).name.lower() for spec in extras["real"]}
    assert "xarm-python-sdk" in real_names
    assert "matplotlib" in real_names


def test_public_runtime_has_no_development_imports():
    import ast

    root = Path(__file__).resolve().parents[2]
    for path in (root / "ufactory").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("dev."), path
            elif isinstance(node, ast.Import):
                assert all(not alias.name.startswith("dev.") for alias in node.names), path


def test_non_rl_examples_are_thin_cli_wrappers() -> None:
    import ast

    examples_root = PROJECT_ROOT / "examples"
    forbidden_roots = {"argparse", "torch", "genesis", "numpy", "xarm", "yaml"}
    checked: list[str] = []
    for path in _python_sources(examples_root):
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if rel == "examples/__init__.py" or rel.startswith("examples/rl/"):
            continue
        checked.append(rel)
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 20, f"{rel} has {len(lines)} lines; expected a thin wrapper (<= 20)"
        tree = ast.parse(text)
        cli_imports: list[str] = []
        for node in ast.walk(tree):
            assert not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)), (
                f"{rel} should not define classes or functions"
            )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.partition(".")[0] not in forbidden_roots, f"{rel} imports {alias.name}"
                    assert alias.name == "sys", f"{rel} unexpected import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "__future__":
                    continue
                assert mod.startswith("ufactory.cli."), f"{rel} must delegate to ufactory.cli.*, got {mod}"
                cli_imports.append(mod)
        assert len(cli_imports) == 1, f"{rel} should import one ufactory.cli entry, got {cli_imports}"

    assert sorted(checked) == [
        "examples/kinematics/verify_fk.py",
        "examples/kinematics/verify_ik.py",
        "examples/kinematics/verify_robot.py",
        "examples/simulation/packaging/run.py",
        "examples/simulation/pick_place/run.py",
        "examples/visualization/view_robot.py",
        "examples/visualization/view_tool.py",
    ]


def test_legacy_scripts_directory_is_removed() -> None:
    assert not (PROJECT_ROOT / "scripts").exists()
