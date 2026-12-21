"""Architectural layering rules: DAG enforcement, zero private imports, and CLI isolation.

Pure AST inspection under ``ufactory/``: runs in pure ``.[dev]`` CI without Torch,
Genesis, MuJoCo, or controller dependencies.
"""

from __future__ import annotations

import ast
import functools
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UFACTORY_ROOT = PROJECT_ROOT / "ufactory"

# Explicit dependency hierarchy (lower rank may never depend on same/higher rank).
LAYER_RANK: dict[str, int] = {
    "types": 0,
    "robots": 1,
    "config": 2,
    "grippers": 3,
    "kinematics": 3,
    "dynamics": 3,
    "control": 4,
    "safety": 5,
    "hardware": 6,
    "simulation": 6,
    "visualization": 7,
    "trajectory": 8,
    "manipulation": 9,
    "training": 9,
    "quality": 9,
    "cli": 10,
}

# Exact allowlist of legacy upward/peer edges slated for follow-up decomposition (#17 / future).
# Stored as (relative_file, src_pkg, dst_pkg, target_module) so neither new edges nor stale
# entries can linger undetected.
KNOWN_LAYERING_VIOLATIONS: frozenset[tuple[str, str, str, str]] = frozenset(
    {
        ("ufactory/dynamics/probe.py", "dynamics", "simulation", "ufactory.simulation"),
        ("ufactory/kinematics/genesis.py", "kinematics", "simulation", "ufactory.simulation.compat"),
        ("ufactory/kinematics/genesis.py", "kinematics", "trajectory", "ufactory.trajectory.ik"),
        ("ufactory/kinematics/validation.py", "kinematics", "hardware", "ufactory.hardware.xarm"),
        ("ufactory/kinematics/validation.py", "kinematics", "simulation", "ufactory.simulation"),
        ("ufactory/robots/runtime.py", "robots", "config", "ufactory.config.loader"),
        ("ufactory/robots/runtime.py", "robots", "config", "ufactory.config.models"),
        ("ufactory/robots/runtime.py", "robots", "dynamics", "ufactory.dynamics.poses"),
        ("ufactory/safety/approved.py", "safety", "trajectory", "ufactory.trajectory.segments"),
        ("ufactory/safety/gate.py", "safety", "trajectory", "ufactory.trajectory.segments"),
        ("ufactory/trajectory/mirror_process.py", "trajectory", "manipulation", "ufactory.manipulation.packaging"),
        (
            "ufactory/trajectory/mirror_process.py",
            "trajectory",
            "manipulation",
            "ufactory.manipulation.packaging.simulation",
        ),
        ("ufactory/trajectory/scene.py", "trajectory", "manipulation", "ufactory.manipulation.tcp"),
    }
)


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
        self._func_depth = 0
        self.top_edges: set[tuple[str, str]] = set()
        self.violations: set[tuple[str, str, str, str]] = set()
        self.cli_incoming: list[tuple[str, int, str]] = []
        self.private_imports: list[tuple[str, int, str, list[str]]] = []
        self.argparse_imports: list[tuple[str, int]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    def _record(self, target_mod: str, lineno: int, imported_names: list[str]) -> None:
        if target_mod == "argparse" or target_mod.startswith("argparse."):
            self.argparse_imports.append((self.rel_file, lineno))
        if target_mod != "ufactory" and not target_mod.startswith("ufactory."):
            return
        dst_pkg = _subpackage_of(target_mod)
        if self.src_pkg != "__root__" and dst_pkg != "__root__" and dst_pkg != self.src_pkg:
            if self._func_depth == 0:
                self.top_edges.add((self.src_pkg, dst_pkg))
            if dst_pkg == "cli":
                self.cli_incoming.append((self.rel_file, lineno, target_mod))
            if LAYER_RANK[dst_pkg] >= LAYER_RANK[self.src_pkg]:
                self.violations.add((self.rel_file, self.src_pkg, dst_pkg, target_mod))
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
                if alias.name in LAYER_RANK:
                    self._record(f"ufactory.{alias.name}", node.lineno, [])
                else:
                    if self.src_pkg != "__root__":
                        self.violations.add((self.rel_file, self.src_pkg, "__root__", f"ufactory.{alias.name}"))
                    self._record(target, node.lineno, [alias.name])
        else:
            self._record(target, node.lineno, [alias.name for alias in node.names])


@functools.cache
def _scan_ufactory() -> dict[str, object]:
    top_edges: set[tuple[str, str]] = set()
    violations: set[tuple[str, str, str, str]] = set()
    cli_incoming: list[tuple[str, int, str]] = []
    private_imports: list[tuple[str, int, str, list[str]]] = []
    argparse_imports: list[tuple[str, int]] = []
    discovered_subpackages: set[str] = set()

    for path in _python_sources():
        pkg = _subpackage_of(_module_of(path))
        if pkg != "__root__":
            discovered_subpackages.add(pkg)
        visitor = _ImportVisitor(path)
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        top_edges.update(visitor.top_edges)
        violations.update(visitor.violations)
        cli_incoming.extend(visitor.cli_incoming)
        private_imports.extend(visitor.private_imports)
        argparse_imports.extend(visitor.argparse_imports)

    return {
        "discovered_subpackages": discovered_subpackages,
        "top_edges": top_edges,
        "violations": violations,
        "cli_incoming": cli_incoming,
        "private_imports": private_imports,
        "argparse_imports": argparse_imports,
    }


def _strong_components(nodes: set[str], edges: set[tuple[str, str]]) -> list[list[str]]:
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    components: list[list[str]] = []
    adj: dict[str, set[str]] = defaultdict(set)
    for src, dst in edges:
        adj[src].add(dst)

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in sorted(adj[node]):
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            comp: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                comp.append(member)
                if member == node:
                    break
            components.append(sorted(comp))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return [comp for comp in components if len(comp) > 1]


def test_every_subpackage_is_assigned_a_layer() -> None:
    scan = _scan_ufactory()
    discovered = scan["discovered_subpackages"]
    assert isinstance(discovered, set)
    assert discovered == set(LAYER_RANK)


def test_layering_dag_has_no_new_or_stale_violations() -> None:
    scan = _scan_ufactory()
    violations = scan["violations"]
    assert isinstance(violations, set)
    unexpected = sorted(violations - KNOWN_LAYERING_VIOLATIONS)
    stale = sorted(KNOWN_LAYERING_VIOLATIONS - violations)
    assert unexpected == [], f"new upward/same-layer imports introduced: {unexpected}"
    assert stale == [], f"stale entries in KNOWN_LAYERING_VIOLATIONS can be removed: {stale}"


def test_flagship_layers_have_no_upward_or_cli_incoming_edges() -> None:
    scan = _scan_ufactory()
    assert scan["cli_incoming"] == []
    violations = scan["violations"]
    assert isinstance(violations, set)
    clean_layers = {
        "types",
        "config",
        "grippers",
        "control",
        "hardware",
        "simulation",
        "visualization",
        "manipulation",
        "training",
        "quality",
        "cli",
    }
    dirty = sorted(item for item in violations if item[1] in clean_layers)
    assert dirty == []

    top_edges = scan["top_edges"]
    discovered = scan["discovered_subpackages"]
    assert isinstance(top_edges, set)
    assert isinstance(discovered, set)
    sccs = _strong_components(discovered, top_edges)
    acyclic_layers = {"cli", "grippers", "hardware", "manipulation", "quality", "training", "types"}
    for layer in sorted(acyclic_layers):
        assert all(layer not in comp for comp in sccs), f"{layer} fell back into top-level SCC: {sccs}"


def test_no_cross_module_private_symbol_imports() -> None:
    scan = _scan_ufactory()
    assert scan["private_imports"] == []


def test_argparse_restricted_to_cli_and_quality() -> None:
    scan = _scan_ufactory()
    argparse_imports = scan["argparse_imports"]
    assert isinstance(argparse_imports, list)
    disallowed = [
        (path, line)
        for path, line in argparse_imports
        if not (path.startswith("ufactory/cli/") or path == "ufactory/quality/project_check.py")
    ]
    assert disallowed == []


def test_import_visitor_catches_root_reexport_and_private_submodule_bypasses() -> None:
    src = UFACTORY_ROOT / "robots" / "dummy.py"
    code = (
        "from ufactory import cli\n"
        "from .. import simulation\n"
        "from ufactory import ArmController\n"
        "import ufactory.config._secret\n"
    )
    visitor = _ImportVisitor(src)
    visitor.visit(ast.parse(code, filename=str(src)))
    assert ("ufactory/robots/dummy.py", 1, "ufactory.cli") in visitor.cli_incoming
    assert ("ufactory/robots/dummy.py", "robots", "cli", "ufactory.cli") in visitor.violations
    assert ("ufactory/robots/dummy.py", "robots", "simulation", "ufactory.simulation") in visitor.violations
    assert ("ufactory/robots/dummy.py", "robots", "__root__", "ufactory.ArmController") in visitor.violations
    assert ("ufactory/robots/dummy.py", 4, "ufactory.config._secret", ["_secret"]) in visitor.private_imports
