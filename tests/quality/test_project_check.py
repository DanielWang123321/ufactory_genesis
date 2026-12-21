"""Unit tests for project-check helpers (no GPU / inventory)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from ufactory.quality.project_check import (
    DEEP_PYTEST_MARKER,
    PACKAGING_CHECK_NAMES,
    SIM_PYTEST_MARKER,
    _fast_pytest_parallel_args,
    _fast_report_complete,
    _packaging_report_complete,
    _path_allowed_for_evidence_carry,
    build_parser,
    build_pip_audit_command,
    compare_lock_to_installed,
    filter_uv_export_lines,
    package_version,
)
from ufactory.quality.project_check import (
    main as project_check_main,
)


def test_package_version_reads_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.2.8"\n',
        encoding="utf-8",
    )
    assert package_version(tmp_path) == "0.2.8"


def test_package_version_rejects_missing(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="project.version"):
        package_version(tmp_path)


@pytest.mark.parametrize(
    ("path", "allowed"),
    [
        ("README.md", True),
        ("CHANGELOG.md", True),
        ("docs/guide.md", True),
        ("examples/README.md", True),
        ("examples/simulation/README.md", True),
        ("examples/simulation/pick_place/README_zh.md", True),
        ("examples/simulation/packaging/README.md", True),
        ("examples/README_exploit.py", False),
        ("examples/simulation/README_exploit.py", False),
        ("examples/simulation/pick_place/run.py", False),
        ("ufactory/quality/project_check.py", False),
        ("tests/foo.py", False),
    ],
)
def test_evidence_carry_path_whitelist(path: str, allowed: bool) -> None:
    assert _path_allowed_for_evidence_carry(path) is allowed


def test_fast_report_complete_requires_all_checks() -> None:
    checks = [
        {"name": name, "status": "PASS"}
        for name in (
            "config-assets",
            "ruff-check",
            "ruff-format",
            "mypy-domain",
            "compileall",
            "pytest-fast",
            "pytest-safety-coverage",
            "safety-coverage-threshold",
        )
    ]
    assert _fast_report_complete({"mode": "fast", "passed": True, "checks": checks}) is True
    assert _fast_report_complete({"mode": "fast", "passed": True, "checks": checks[:-1]}) is False
    assert _fast_report_complete({"mode": "sim", "passed": True, "checks": checks}) is False


def test_filter_uv_export_lines_drops_comments_and_editables() -> None:
    text = "# comment\ntorch==2.10.0\n-e .\npillow==11.3.0\n"
    assert filter_uv_export_lines(text) == ["torch==2.10.0", "pillow==11.3.0"]


def test_build_pip_audit_command_skips_venv_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    req = tmp_path / "requirements.txt"
    req.write_text("torch==2.15.0\n", encoding="utf-8")
    command_default = build_pip_audit_command(req, python="/usr/bin/python")
    assert command_default[:3] == ["/usr/bin/python", "-m", "pip_audit"]
    assert "--no-deps" in command_default
    assert "--disable-pip" in command_default
    assert "--strict" in command_default
    assert command_default[command_default.index("-r") + 1] == str(req)

    monkeypatch.setattr("ufactory.quality.project_check.PIP_AUDIT_IGNORED_VULNS", ("PYSEC-TEST-1",))
    command_with_ignore = build_pip_audit_command(req, python="/usr/bin/python")
    assert command_with_ignore[-2:] == ["--ignore-vuln", "PYSEC-TEST-1"]


def test_compare_lock_to_installed_reports_drift_and_missing() -> None:
    import importlib.metadata as md

    lines = [
        "demo-matched==1.0.0",
        "demo-drift==2.0.0",
        "demo-absent==3.0.0",
        "skip-me>=1.0",
    ]

    def fake_version(name: str) -> str:
        if name == "demo-matched":
            return "1.0.0"
        if name == "demo-drift":
            return "2.1.0"
        raise md.PackageNotFoundError(name)

    with patch("ufactory.quality.project_check.importlib.metadata.version", side_effect=fake_version):
        result = compare_lock_to_installed(lines)

    assert result["matched"] == 1
    assert result["mismatches"] == [{"name": "demo-drift", "locked": "2.0.0", "installed": "2.1.0"}]
    assert result["missing"] == [{"name": "demo-absent", "locked": "3.0.0"}]
    assert result["skipped"] >= 1


def test_compare_lock_to_installed_respects_false_markers() -> None:
    lines = ["only-windows==1.0.0 ; sys_platform == 'win32'"]
    with patch(
        "ufactory.quality.project_check.importlib.metadata.version",
        side_effect=AssertionError("should not query inactive markers"),
    ):
        result = compare_lock_to_installed(lines)
    assert result["matched"] == 0
    assert result["mismatches"] == []
    assert result["missing"] == []


def test_release_requires_deep_evidence_for_the_commit(tmp_path: Path, monkeypatch) -> None:
    import json

    from ufactory.quality.project_check import RELEASE_EVIDENCE, ProjectCheck

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "1.2.3"\n', encoding="utf-8")
    evidence = tmp_path / "reports" / "project-check"
    evidence.mkdir(parents=True)
    for mode in ("sim", "sdk-sim", "hardware"):
        report = {"passed": True, "git": {"commit": "abc123", "dirty": False}}
        (evidence / f"20261209_000000_{mode}.json").write_text(json.dumps(report), encoding="utf-8")
    check = ProjectCheck(tmp_path, "release")
    check.commit, check.dirty = "abc123", False
    monkeypatch.setattr(check, "snapshot_fast", lambda record=False: [])
    monkeypatch.setattr(check, "_export_and_audit", lambda: [])
    monkeypatch.setattr(check, "_check_packaging", lambda: [])

    check.release("1.2.3")

    status = {result.name: result.status for result in check.results}
    assert "deep" in RELEASE_EVIDENCE
    assert status["evidence-sim"] == status["evidence-sdk-sim"] == status["evidence-hardware"] == "PASS"
    assert status["evidence-deep"] == "INCOMPLETE"
    assert check.report()["passed"] is False

    (evidence / "20261209_000000_deep.json").write_text(
        json.dumps({"passed": True, "git": {"commit": "abc123", "dirty": False}}), encoding="utf-8"
    )
    check.results = []
    check.release("1.2.3")
    assert {result.name: result.status for result in check.results}["evidence-deep"] == "PASS"


def test_release_rejects_dirty_and_legacy_reports_and_reuses_clean_docs_descendant(tmp_path: Path, monkeypatch) -> None:
    import json
    import os

    from ufactory.quality.project_check import FAST_CHECK_NAMES, ProjectCheck

    evidence = tmp_path / "reports" / "project-check"
    evidence.mkdir(parents=True)
    checks = [{"name": name, "status": "PASS"} for name in FAST_CHECK_NAMES]

    clean_fast = evidence / "20261210_010000_fast.json"
    dirty_fast = evidence / "20261210_020000_fast.json"
    legacy_fast = evidence / "20261210_030000_fast.json"
    clean_fast.write_text(
        json.dumps({"mode": "fast", "passed": True, "git": {"commit": "head1", "dirty": False}, "checks": checks}),
        encoding="utf-8",
    )
    dirty_fast.write_text(
        json.dumps({"mode": "fast", "passed": True, "git": {"commit": "head1", "dirty": True}, "checks": checks}),
        encoding="utf-8",
    )
    legacy_fast.write_text(
        json.dumps({"mode": "fast", "passed": True, "git": {"commit": "head1"}, "checks": checks}),
        encoding="utf-8",
    )
    os.utime(clean_fast, (1000, 1000))
    os.utime(dirty_fast, (2000, 2000))
    os.utime(legacy_fast, (3000, 3000))

    selector = ProjectCheck(tmp_path, "release")
    selector.commit = "head1"
    reused = selector._find_reusable_fast_report()
    assert reused is not None
    assert reused["_reused_from"] == str(clean_fast)

    clean_fast.unlink()
    assert selector._find_reusable_fast_report() is None

    # Evidence selection rejects dirty/missing-dirty reports and allows docs-only carry only from clean reports.
    dirty_deep = evidence / "20261210_010000_deep.json"
    legacy_deep = evidence / "20261210_020000_deep.json"
    clean_ancestor_deep = evidence / "20261210_030000_deep.json"
    dirty_ancestor_deep = evidence / "20261210_040000_deep.json"
    dirty_deep.write_text(json.dumps({"passed": True, "git": {"commit": "head2", "dirty": True}}), encoding="utf-8")
    legacy_deep.write_text(json.dumps({"passed": True, "git": {"commit": "head2"}}), encoding="utf-8")
    clean_ancestor_deep.write_text(
        json.dumps({"passed": True, "git": {"commit": "docs_base", "dirty": False}}), encoding="utf-8"
    )
    dirty_ancestor_deep.write_text(
        json.dumps({"passed": True, "git": {"commit": "docs_base", "dirty": True}}), encoding="utf-8"
    )

    monkeypatch.setattr(
        "ufactory.quality.project_check.commits_differ_only_by_docs",
        lambda _root, base, head: base == "docs_base" and head == "head2",
    )
    selector.commit = "head2"
    assert selector._collect_evidence("deep") == [str(clean_ancestor_deep)]


def test_packaging_report_complete_and_release_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import os

    from ufactory.quality.project_check import ProjectCheck

    checks = [{"name": name, "status": "PASS"} for name in PACKAGING_CHECK_NAMES]
    assert _packaging_report_complete({"mode": "packaging", "passed": True, "checks": checks}) is True
    assert _packaging_report_complete({"mode": "packaging", "passed": True, "checks": checks[:-1]}) is False
    assert _packaging_report_complete({"mode": "fast", "passed": True, "checks": checks}) is False

    evidence = tmp_path / "reports" / "project-check"
    evidence.mkdir(parents=True)
    clean_pkg = evidence / "20261211_010000_packaging.json"
    dirty_pkg = evidence / "20261211_020000_packaging.json"
    ancestor_pkg = evidence / "20261211_030000_packaging.json"
    clean_pkg.write_text(
        json.dumps({"mode": "packaging", "passed": True, "git": {"commit": "head1", "dirty": False}, "checks": checks}),
        encoding="utf-8",
    )
    dirty_pkg.write_text(
        json.dumps({"mode": "packaging", "passed": True, "git": {"commit": "head1", "dirty": True}, "checks": checks}),
        encoding="utf-8",
    )
    ancestor_pkg.write_text(
        json.dumps({"mode": "packaging", "passed": True, "git": {"commit": "base", "dirty": False}, "checks": checks}),
        encoding="utf-8",
    )
    os.utime(clean_pkg, (1000, 1000))
    os.utime(dirty_pkg, (2000, 2000))
    os.utime(ancestor_pkg, (3000, 3000))

    monkeypatch.setattr(
        "ufactory.quality.project_check.commits_differ_only_by_docs",
        lambda _root, base, head: base == "base" and head == "head1",
    )

    selector = ProjectCheck(tmp_path, "release")
    selector.commit = "head1"
    reused = selector._find_reusable_packaging_report()
    assert reused is not None
    assert reused["_reused_from"] == str(clean_pkg)

    pkg_results = selector._check_packaging()
    assert len(pkg_results) == 1
    assert pkg_results[0].name == "packaging"
    assert pkg_results[0].status == "PASS"

    clean_pkg.unlink()
    assert selector._find_reusable_packaging_report() is None


def test_project_check_packaging_cli_parser_and_flag_validation(tmp_path: Path) -> None:
    parsed = build_parser().parse_args(["packaging", "--dist-dir", "dist", "--no-isolation"])
    assert parsed.mode == "packaging"
    assert parsed.dist_dir == Path("dist")
    assert parsed.no_isolation is True

    with pytest.raises(SystemExit) as exc_fast:
        project_check_main(["fast", "--dist-dir", str(tmp_path)])
    assert exc_fast.value.code == 2

    with pytest.raises(SystemExit) as exc_summary:
        project_check_main(["evidence-summary", "a.json", "-o", str(tmp_path / "out.json"), "--no-isolation"])
    assert exc_summary.value.code == 2


def test_fast_pytest_parallel_args_respects_xdist_and_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ufactory.quality.project_check.importlib.util.find_spec", lambda _name: object())
    monkeypatch.setattr("ufactory.quality.project_check.os.cpu_count", lambda: 16)
    assert _fast_pytest_parallel_args() == ("-n", "8", "--dist", "worksteal")

    monkeypatch.setattr("ufactory.quality.project_check.os.cpu_count", lambda: 4)
    assert _fast_pytest_parallel_args() == ("-n", "4", "--dist", "worksteal")

    monkeypatch.setattr("ufactory.quality.project_check.os.cpu_count", lambda: 1)
    assert _fast_pytest_parallel_args() == ()

    monkeypatch.setattr("ufactory.quality.project_check.importlib.util.find_spec", lambda _name: None)
    assert _fast_pytest_parallel_args() == ()


def test_sim_reuses_clean_fast_report_and_uses_orthogonal_markers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from ufactory.quality.project_check import FAST_CHECK_NAMES, CheckResult, ProjectCheck

    evidence = tmp_path / "reports" / "project-check"
    evidence.mkdir(parents=True)
    checks = [{"name": name, "status": "PASS"} for name in FAST_CHECK_NAMES]
    clean_fast = evidence / "20261211_000000_fast.json"
    clean_fast.write_text(
        json.dumps({"mode": "fast", "passed": True, "git": {"commit": "head1", "dirty": False}, "checks": checks}),
        encoding="utf-8",
    )

    sim_check = ProjectCheck(tmp_path, "sim")
    sim_check.commit, sim_check.dirty = "head1", False
    fast_calls: list[str] = []
    recorded_cmds: list[tuple[str, tuple[str, ...]]] = []

    monkeypatch.setattr(sim_check, "fast", lambda: fast_calls.append("fast"))
    monkeypatch.setattr(
        sim_check,
        "command",
        lambda name, cmd, **_kw: recorded_cmds.append((name, tuple(cmd))) or CheckResult(name, "PASS", 0.0),
    )

    sim_check.sim()
    assert fast_calls == []
    assert sim_check.results[0].name == "fast"
    assert sim_check.results[0].data["reused_from"] == str(clean_fast)
    assert recorded_cmds == [
        ("pytest-sim", (sys.executable, "-m", "pytest", "-q", "-m", SIM_PYTEST_MARKER, "--maxfail=1"))
    ]

    # Dirty worktree must not reuse cached fast report.
    sim_dirty = ProjectCheck(tmp_path, "sim")
    sim_dirty.commit, sim_dirty.dirty = "head1", True
    monkeypatch.setattr(sim_dirty, "fast", lambda: fast_calls.append("dirty-fast"))
    monkeypatch.setattr(
        sim_dirty,
        "command",
        lambda name, cmd, **_kw: CheckResult(name, "PASS", 0.0),
    )
    sim_dirty.sim()
    assert fast_calls == ["dirty-fast"]

    deep_check = ProjectCheck(tmp_path, "deep")
    deep_cmds: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(
        deep_check,
        "command",
        lambda name, cmd, **_kw: deep_cmds.append((name, tuple(cmd))) or CheckResult(name, "PASS", 0.0),
    )
    deep_check.deep()
    assert deep_cmds == [
        ("pytest-deep", (sys.executable, "-m", "pytest", "-q", "-m", DEEP_PYTEST_MARKER, "--maxfail=1"))
    ]


def test_pytest_tier_markers_partition_all_32_combinations() -> None:
    import itertools

    from ufactory.quality.project_check import FAST_PYTEST_MARKER

    def _eval(expr: str, env: dict[str, bool]) -> bool:
        return bool(eval(expr, {"__builtins__": {}}, env))

    names = ("gpu", "slow", "integration", "display", "hardware")
    for bits in itertools.product((False, True), repeat=len(names)):
        env = dict(zip(names, bits, strict=True))
        hits = [
            _eval(FAST_PYTEST_MARKER, env),
            _eval(SIM_PYTEST_MARKER, env),
            _eval(DEEP_PYTEST_MARKER, env),
            _eval("hardware", env),
        ]
        assert sum(hits) == 1, f"markers not orthogonal/complete for {env}: {hits}"


def test_uv_export_extras_match_pyproject() -> None:
    import tomllib

    from ufactory.quality.project_check import UV_EXPORT_EXTRAS

    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(UV_EXPORT_EXTRAS) == set(pyproject["project"]["optional-dependencies"])


def test_hardware_inventory_requires_confirm_real(tmp_path: Path) -> None:
    import yaml

    from ufactory.quality.project_check import ROBOT_KEYS, ProjectCheck

    inv = tmp_path / "inventory.yaml"
    inv.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "robots": [
                    {"robot_key": key, "serial_number": "XI130504L56A13", "hardware_commands": [["echo", "ok"]]}
                    for key in ROBOT_KEYS
                ],
            }
        ),
        encoding="utf-8",
    )
    checker = ProjectCheck(tmp_path, "hardware")
    checker._inventory(inv, "hardware", confirm_real=False)
    assert any(r.name == "hardware-confirmation" and r.status == "FAIL" for r in checker.results)
