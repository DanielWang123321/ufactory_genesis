"""Architectural hygiene rules: no CLI incoming imports, zero private imports, and dependency cleanliness.

Pure AST inspection under ``ufactory/``: runs in pure ``.[dev]`` CI without Torch,
Genesis, MuJoCo, or controller dependencies.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UFACTORY_ROOT = PROJECT_ROOT / "ufactory"


def _python_sources() -> list[Path]:
    return sorted(p for p in UFACTORY_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


def _module_of(path: Path) -> str:
    rel = path.relative_to(UFACTORY_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["ufactory", *parts]) if parts else "ufactory"


def _subpackage_of(module_name: str) -> str:
    parts = module_name.split(".")
    return parts[1] if len(parts) > 1 else "__root__"


def _resolve_import_from(src_file: Path, module: str | None, level: int) -> str:
    if level == 0:
        return module or ""
    base = _module_of(src_file).split(".")
    if src_file.name != "__init__.py":
        base = base[:-1]
    up = level - 1
    if up:
        base = base[:-up]
    return ".".join([*base, module] if module else base)


class _ImportVisitor(ast.NodeVisitor):
    def __init__(self, src_file: Path) -> None:
        self.src_file = src_file
        self.src_mod = _module_of(src_file)
        self.src_pkg = _subpackage_of(self.src_mod)
        self.rel_file = src_file.relative_to(PROJECT_ROOT).as_posix()
        self.cli_incoming: list[tuple[str, int, str]] = []
        self.private_imports: list[tuple[str, int, str, list[str]]] = []
        self.argparse_imports: list[tuple[str, int]] = []

    def _record(self, target_mod: str, lineno: int, imported_names: list[str]) -> None:
        if target_mod == "argparse" or target_mod.startswith("argparse."):
            self.argparse_imports.append((self.rel_file, lineno))
        if target_mod != "ufactory" and not target_mod.startswith("ufactory."):
            return
        dst_pkg = _subpackage_of(target_mod)
        if self.src_pkg != "__root__" and dst_pkg == "cli" and dst_pkg != self.src_pkg:
            self.cli_incoming.append((self.rel_file, lineno, target_mod))
        if target_mod != self.src_mod:
            private_names = [
                name
                for name in imported_names
                if name.startswith("_") and not (name.startswith("__") and name.endswith("__"))
            ]
            target_parts = target_mod.split(".")
            private_parts = [
                part
                for part in target_parts[1:]
                if part.startswith("_") and not (part.startswith("__") and part.endswith("__"))
            ]
            if private_names or private_parts:
                self.private_imports.append((self.rel_file, lineno, target_mod, private_names or private_parts))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(alias.name, node.lineno, [])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        target = _resolve_import_from(self.src_file, node.module, node.level)
        if target == "ufactory":
            for alias in node.names:
                if alias.name == "cli":
                    self._record("ufactory.cli", node.lineno, [])
                else:
                    self._record(target, node.lineno, [alias.name])
        else:
            self._record(target, node.lineno, [alias.name for alias in node.names])


@functools.cache
def _scan_ufactory() -> dict[str, list[object]]:
    cli_incoming: list[object] = []
    private_imports: list[object] = []
    argparse_imports: list[object] = []

    for path in _python_sources():
        visitor = _ImportVisitor(path)
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        cli_incoming.extend(visitor.cli_incoming)
        private_imports.extend(visitor.private_imports)
        argparse_imports.extend(visitor.argparse_imports)

    return {
        "cli_incoming": cli_incoming,
        "private_imports": private_imports,
        "argparse_imports": argparse_imports,
    }


def _example_sources(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)


def test_no_cli_incoming_imports() -> None:
    assert _scan_ufactory()["cli_incoming"] == []


def test_no_cross_module_private_symbol_imports() -> None:
    assert _scan_ufactory()["private_imports"] == []


def test_argparse_restricted_to_cli_and_quality() -> None:
    argparse_imports = _scan_ufactory()["argparse_imports"]
    disallowed = [
        item
        for item in argparse_imports
        if not (str(item[0]).startswith("ufactory/cli/") or item[0] == "ufactory/quality/project_check.py")  # type: ignore[index]
    ]
    assert disallowed == []


def test_production_package_does_not_import_examples() -> None:
    failures = [
        source.relative_to(PROJECT_ROOT).as_posix()
        for source in _python_sources()
        if "from examples" in (text := source.read_text(encoding="utf-8")) or "import examples" in text
    ]
    assert failures == []


def test_public_runtime_has_no_development_imports() -> None:
    for path in _python_sources():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("dev."), path
            elif isinstance(node, ast.Import):
                assert all(not alias.name.startswith("dev.") for alias in node.names), path


def test_public_examples_do_not_modify_python_path_or_keep_bootstraps() -> None:
    failures = [
        source.relative_to(PROJECT_ROOT).as_posix()
        for source in _example_sources(PROJECT_ROOT / "examples")
        if "sys.path" in source.read_text(encoding="utf-8") or source.name == "_bootstrap.py"
    ]
    assert failures == []


def test_core_dependencies_include_simulation_and_no_pinocchio_or_coal() -> None:
    import tomllib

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
    assert {"pin", "pinocchio", "coal", "hpp-fcl", "ikpy", "scipy"}.isdisjoint(all_names)
    real_reqs = {Requirement(spec).name.lower(): Requirement(spec) for spec in extras["real"]}
    assert "xarm-python-sdk" in real_reqs
    assert "matplotlib" in real_reqs
    assert not real_reqs["xarm-python-sdk"].specifier.contains("1.18.4")
    assert not real_reqs["xarm-python-sdk"].specifier.contains("1.18.19")
    assert real_reqs["xarm-python-sdk"].specifier.contains("1.18.20")
