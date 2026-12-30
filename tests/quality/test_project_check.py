"""Unit tests for project-check helpers (no GPU / hardware devices)."""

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
    lines = ["only-never-os==1.0.0 ; sys_platform == 'never_os'"]
    with patch(
        "ufactory.quality.project_check.importlib.metadata.version",
        side_effect=AssertionError("should not query inactive markers"),
    ):
        result = compare_lock_to_installed(lines)
    assert result["matched"] == 0
    assert result["mismatches"] == []
    assert result["missing"] == []


def _valid_evidence_report(mode: str, commit: str, *, dirty: bool = False) -> dict[str, object]:
    from ufactory.quality.project_check import ROBOT_KEYS

    if mode == "sim":
        checks = [{"name": "fast", "status": "PASS"}, {"name": "pytest-sim", "status": "PASS"}]
    elif mode == "deep":
        checks = [{"name": "pytest-deep", "status": "PASS"}]
    elif mode in ("sdk-sim", "hardware"):
        checks = [{"name": f"{mode}-{key}-0", "status": "PASS"} for key in ROBOT_KEYS]
    else:
        raise ValueError(mode)
    return {
        "format_version": 1,
        "mode": mode,
        "passed": True,
        "git": {"commit": commit, "dirty": dirty},
        "checks": checks,
    }


def test_release_requires_deep_evidence_for_the_commit(tmp_path: Path, monkeypatch) -> None:
    import json

    from ufactory.quality.project_check import RELEASE_EVIDENCE, ProjectCheck

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "1.2.3"\n', encoding="utf-8")
    evidence = tmp_path / "reports" / "project-check"
    evidence.mkdir(parents=True)
    for mode in ("sim", "sdk-sim", "hardware"):
        report = _valid_evidence_report(mode, "abc123")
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
        json.dumps(_valid_evidence_report("deep", "abc123")), encoding="utf-8"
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
    dirty_deep.write_text(json.dumps(_valid_evidence_report("deep", "head2", dirty=True)), encoding="utf-8")
    legacy_deep.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "deep",
                "passed": True,
                "git": {"commit": "head2"},
                "checks": [{"name": "pytest-deep", "status": "PASS"}],
            }
        ),
        encoding="utf-8",
    )
    clean_ancestor_deep.write_text(json.dumps(_valid_evidence_report("deep", "docs_base")), encoding="utf-8")
    dirty_ancestor_deep.write_text(
        json.dumps(_valid_evidence_report("deep", "docs_base", dirty=True)), encoding="utf-8"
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


def test_hardware_devices_requires_confirm_real(tmp_path: Path) -> None:
    import yaml

    from ufactory.quality.project_check import ROBOT_KEYS, ProjectCheck

    devices_yaml = tmp_path / "devices.yaml"
    devices_yaml.write_text(
        yaml.safe_dump(
            {
                "format_version": 1,
                "robots": [
                    {"robot_key": key, "serial_number": "XI130504L56A13", "hardware_commands": [["echo", "ok"]]}
                    for key in ROBOT_KEYS
                ],
            }
        ),
        encoding="utf-8",
    )
    checker = ProjectCheck(tmp_path, "hardware")
    checker._run_device_checks(devices_yaml, "hardware", confirm_real=False)
    assert any(r.name == "hardware-confirmation" and r.status == "FAIL" for r in checker.results)


def test_release_rejects_version_mismatch_and_dirty_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ufactory.quality.project_check import ProjectCheck

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "1.2.3"\n', encoding="utf-8")
    dirty_check = ProjectCheck(tmp_path, "release")
    dirty_check.commit, dirty_check.dirty = "abc123", True
    monkeypatch.setattr(
        dirty_check,
        "snapshot_fast",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not run on dirty worktree")),
    )
    monkeypatch.setattr(
        dirty_check,
        "_export_and_audit",
        lambda: (_ for _ in ()).throw(AssertionError("must not run on dirty worktree")),
    )
    monkeypatch.setattr(
        dirty_check,
        "_check_packaging",
        lambda: (_ for _ in ()).throw(AssertionError("must not run on dirty worktree")),
    )

    dirty_check.release("9.9.9")
    dirty_status = {result.name: result.status for result in dirty_check.results}
    assert dirty_status["release-version"] == "FAIL"
    assert dirty_status["clean-worktree"] == "FAIL"
    assert dirty_check.report()["passed"] is False

    clean_check = ProjectCheck(tmp_path, "release")
    clean_check.commit, clean_check.dirty = "abc123", False
    monkeypatch.setattr(clean_check, "snapshot_fast", lambda record=False: [])
    monkeypatch.setattr(clean_check, "_export_and_audit", lambda: [])
    monkeypatch.setattr(clean_check, "_check_packaging", lambda: [])
    monkeypatch.setattr(clean_check, "_collect_evidence", lambda _req: ["ok.json"])
    clean_check.release("9.9.9")
    clean_status = {result.name: result.status for result in clean_check.results}
    assert clean_status["release-version"] == "FAIL"
    assert clean_status["clean-worktree"] == "PASS"
    assert clean_check.report()["passed"] is False


def test_commits_differ_only_by_docs_real_git_and_fail_closed(tmp_path: Path) -> None:
    import subprocess

    from ufactory.quality.project_check import commits_differ_only_by_docs

    def _git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()

    _git("init")
    _git("config", "user.name", "test")
    _git("config", "user.email", "test@example.com")
    (tmp_path / "ufactory").mkdir()
    (tmp_path / "README.md").write_text("v1\n", encoding="utf-8")
    (tmp_path / "ufactory" / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "c1")
    c1 = _git("rev-parse", "HEAD")

    (tmp_path / "README.md").write_text("v2\n", encoding="utf-8")
    _git("add", "README.md")
    _git("commit", "-m", "c2")
    c2 = _git("rev-parse", "HEAD")

    (tmp_path / "ufactory" / "a.py").write_text("x = 2\n", encoding="utf-8")
    _git("add", "ufactory/a.py")
    _git("commit", "-m", "c3")
    c3 = _git("rev-parse", "HEAD")

    assert commits_differ_only_by_docs(tmp_path, c1, c1) is True
    assert commits_differ_only_by_docs(tmp_path, c1, c2) is True
    assert commits_differ_only_by_docs(tmp_path, c1, c3) is False
    assert commits_differ_only_by_docs(tmp_path, c1, "deadbeef1234") is False

    # R100 renames crossing the docs boundary must be treated as code changes.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "c.md").write_text("doc\n", encoding="utf-8")
    _git("add", "docs/c.md")
    _git("commit", "-m", "c4-doc")
    c4 = _git("rev-parse", "HEAD")

    _git("mv", "docs/c.md", "docs/d.md")
    _git("commit", "-m", "c5-doc-rename")
    c5 = _git("rev-parse", "HEAD")
    assert commits_differ_only_by_docs(tmp_path, c4, c5) is True

    _git("mv", "ufactory/a.py", "docs/a.py")
    _git("commit", "-m", "c6-code-to-docs")
    c6 = _git("rev-parse", "HEAD")
    assert commits_differ_only_by_docs(tmp_path, c5, c6) is False

    _git("mv", "docs/d.md", "ufactory/d.md")
    _git("commit", "-m", "c7-docs-to-code")
    c7 = _git("rev-parse", "HEAD")
    assert commits_differ_only_by_docs(tmp_path, c6, c7) is False

    # End-to-end: _collect_evidence rejects stale hardware report across code->docs rename.
    import json

    from ufactory.quality.project_check import ProjectCheck

    evidence_dir = tmp_path / "reports" / "project-check"
    evidence_dir.mkdir(parents=True)
    (evidence_dir / "old_hardware.json").write_text(
        json.dumps({"mode": "hardware", "passed": True, "git": {"commit": c5, "dirty": False}}),
        encoding="utf-8",
    )
    release_check = ProjectCheck(tmp_path, "release")
    release_check.commit, release_check.dirty = c6, False
    assert release_check._collect_evidence("hardware") == []


def test_packaging_orchestration_missing_tools_dirty_source_and_clean_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ufactory.quality.project_check import CheckResult, ProjectCheck

    # 1. Missing twine fails closed
    monkeypatch.setattr(
        "ufactory.quality.project_check.importlib.util.find_spec",
        lambda name: None if name == "twine" else object(),
    )
    missing = ProjectCheck(tmp_path, "packaging")
    missing.packaging()
    assert missing.results[0].name == "packaging-tools"
    assert missing.results[0].status == "FAIL"

    # 2. Build creating ufactory/_bundled fails packaging-source-clean
    monkeypatch.setattr("ufactory.quality.project_check.importlib.util.find_spec", lambda _name: object())
    monkeypatch.setattr(
        "ufactory.quality.project_check.load_project_metadata",
        lambda _root: {"name": "demo", "version": "1.0.0", "license": "MIT"},
    )
    dirty = ProjectCheck(tmp_path, "packaging")

    def _dirty_build(name, _cmd, **_kw):
        assert name == "packaging-build"
        (tmp_path / "ufactory" / "_bundled").mkdir(parents=True, exist_ok=True)
        return CheckResult(name, "PASS", 0.0)

    monkeypatch.setattr(dirty, "command", _dirty_build)
    dirty.packaging()
    assert any(r.name == "packaging-source-clean" and r.status == "FAIL" for r in dirty.results)

    # 3. Clean dist_dir flow passes all 5 PACKAGING_CHECK_NAMES
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    sdist = dist_dir / "demo-1.0.0.tar.gz"
    wheel = dist_dir / "demo-1.0.0-py3-none-any.whl"
    sdist.write_bytes(b"sdist")
    wheel.write_bytes(b"wheel")
    monkeypatch.setattr(
        "ufactory.quality.project_check.find_built_artifacts",
        lambda _d, **_kw: (sdist, wheel),
    )
    monkeypatch.setattr("ufactory.quality.project_check.inspect_wheel", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr("ufactory.quality.project_check.inspect_sdist", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr("ufactory.quality.project_check.run_clean_venv_smoke", lambda *_a, **_kw: {"ok": True})

    clean = ProjectCheck(tmp_path, "packaging")

    def _clean_cmd(name, _cmd, **kw):
        res = CheckResult(name, "PASS", 0.0)
        if kw.get("record", True):
            clean.results.append(res)
        return res

    monkeypatch.setattr(clean, "command", _clean_cmd)
    clean.packaging(dist_dir=dist_dir)
    assert [r.name for r in clean.results] == list(PACKAGING_CHECK_NAMES)
    assert all(r.status == "PASS" for r in clean.results)
    assert clean.report()["passed"] is True


def test_collect_evidence_rejects_renamed_empty_wrong_format_version_and_incomplete_reports(tmp_path: Path) -> None:
    import json

    from ufactory.quality.project_check import ROBOT_KEYS, ProjectCheck

    evidence = tmp_path / "reports" / "project-check"
    evidence.mkdir(parents=True)
    commit = "head_strict"

    # 1. Renamed empty fast report pretending to be hardware
    (evidence / "renamed_hardware.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "fast",
                "passed": True,
                "git": {"commit": commit, "dirty": False},
                "checks": [],
            }
        ),
        encoding="utf-8",
    )
    # 2. Hardware report missing one robot
    (evidence / "missing_robot_hardware.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "hardware",
                "passed": True,
                "git": {"commit": commit, "dirty": False},
                "checks": [{"name": f"hardware-{key}-0", "status": "PASS"} for key in ROBOT_KEYS[:-1]],
            }
        ),
        encoding="utf-8",
    )
    # 3. Hardware report with one non-PASS check despite passed=True
    (evidence / "failed_item_hardware.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "hardware",
                "passed": True,
                "git": {"commit": commit, "dirty": False},
                "checks": [
                    *[{"name": f"hardware-{key}-0", "status": "PASS"} for key in ROBOT_KEYS],
                    {"name": "hardware-lite6-1", "status": "FAIL"},
                ],
            }
        ),
        encoding="utf-8",
    )
    # 4. Wrong format_version
    bad_version = _valid_evidence_report("sim", commit)
    bad_version["format_version"] = 2
    (evidence / "bad_version_sim.json").write_text(json.dumps(bad_version), encoding="utf-8")
    # 5. Sim report missing pytest-sim
    (evidence / "no_pytest_sim.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "sim",
                "passed": True,
                "git": {"commit": commit, "dirty": False},
                "checks": [{"name": "fast", "status": "PASS"}],
            }
        ),
        encoding="utf-8",
    )
    # 6. Deep report with empty checks
    (evidence / "empty_deep.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "deep",
                "passed": True,
                "git": {"commit": commit, "dirty": False},
                "checks": [],
            }
        ),
        encoding="utf-8",
    )

    checker = ProjectCheck(tmp_path, "release")
    checker.commit, checker.dirty = commit, False
    assert checker._collect_evidence("hardware") == []
    assert checker._collect_evidence("sim") == []
    assert checker._collect_evidence("deep") == []

    # Valid hardware report passes
    valid_hw = evidence / "valid_hardware.json"
    valid_hw.write_text(json.dumps(_valid_evidence_report("hardware", commit)), encoding="utf-8")
    assert checker._collect_evidence("hardware") == [str(valid_hw)]


def test_device_checks_reject_duplicate_physical_devices_and_abort_on_first_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yaml

    from ufactory.quality.project_check import ROBOT_KEYS, CheckResult, ProjectCheck

    # 1. Duplicate serial number across distinct robot keys must fail before running any command.
    dup_sn_devices = tmp_path / "dup_sn.yaml"
    dup_sn_devices.write_text(
        yaml.safe_dump(
            {
                "format_version": 1,
                "robots": [
                    {
                        "robot_key": key,
                        "serial_number": "SHARED000001" if idx < 2 else f"UNIQUE00000{idx}",
                        "sdk-sim_commands": [["echo", key]],
                    }
                    for idx, key in enumerate(ROBOT_KEYS)
                ],
            }
        ),
        encoding="utf-8",
    )
    executed: list[list[str]] = []
    checker_sn = ProjectCheck(tmp_path, "sdk-sim")
    monkeypatch.setattr(
        checker_sn,
        "command",
        lambda name, cmd, **_kw: executed.append(list(cmd)) or CheckResult(name, "PASS", 0.0),
    )
    checker_sn._run_device_checks(dup_sn_devices, "sdk-sim", confirm_real=False)
    assert executed == []
    assert any(
        r.name == "sdk-sim-device-conflict" and r.status == "FAIL" and "duplicate serial_number" in r.reason
        for r in checker_sn.results
    )

    # 2. Duplicate controller IP across distinct robot keys must fail before running any command.
    dup_ip_devices = tmp_path / "dup_ip.yaml"
    dup_ip_devices.write_text(
        yaml.safe_dump(
            {
                "format_version": 1,
                "robots": [
                    {
                        "robot_key": key,
                        "serial_number": f"UNIQUE00000{idx}",
                        "sdk-sim_commands": [["cmd", "--ip", "192.168.1.60" if idx < 2 else f"192.168.1.{70 + idx}"]],
                    }
                    for idx, key in enumerate(ROBOT_KEYS)
                ],
            }
        ),
        encoding="utf-8",
    )
    checker_ip = ProjectCheck(tmp_path, "sdk-sim")
    monkeypatch.setattr(
        checker_ip,
        "command",
        lambda name, cmd, **_kw: executed.append(list(cmd)) or CheckResult(name, "PASS", 0.0),
    )
    checker_ip._run_device_checks(dup_ip_devices, "sdk-sim", confirm_real=False)
    assert executed == []
    assert any(
        r.name == "sdk-sim-device-conflict" and r.status == "FAIL" and "duplicate controller IP" in r.reason
        for r in checker_ip.results
    )

    # 3. Failing first command on one robot aborts remaining commands on that robot only.
    abort_devices = tmp_path / "abort.yaml"
    abort_devices.write_text(
        yaml.safe_dump(
            {
                "format_version": 1,
                "robots": [
                    {
                        "robot_key": key,
                        "serial_number": f"UNIQUE00000{idx}",
                        "sdk-sim_commands": [
                            ["step0", key, "--ip", f"192.168.1.{70 + idx}"],
                            ["step1", key, "--ip", f"192.168.1.{70 + idx}"],
                            ["step2", key, "--ip", f"192.168.1.{70 + idx}"],
                        ],
                    }
                    for idx, key in enumerate(ROBOT_KEYS)
                ],
            }
        ),
        encoding="utf-8",
    )
    ran_cmds: list[str] = []
    checker_abort = ProjectCheck(tmp_path, "sdk-sim")

    def _fake_cmd(name: str, cmd: list[str], **_kw: object) -> CheckResult:
        ran_cmds.append(name)
        status = "FAIL" if name == "sdk-sim-xarm6_1305-0" else "PASS"
        return CheckResult(name, status, 0.0, command=list(cmd))

    monkeypatch.setattr(checker_abort, "command", _fake_cmd)
    checker_abort._run_device_checks(abort_devices, "sdk-sim", confirm_real=False)

    assert "sdk-sim-xarm6_1305-0" in ran_cmds
    assert "sdk-sim-xarm6_1305-1" not in ran_cmds
    assert "sdk-sim-xarm6_1305-2" not in ran_cmds
    assert "sdk-sim-lite6-2" in ran_cmds
    by_name = {r.name: r for r in checker_abort.results}
    assert by_name["sdk-sim-xarm6_1305-0"].status == "FAIL"
    assert by_name["sdk-sim-xarm6_1305-1"].status == "INCOMPLETE"
    assert "aborted after failure in sdk-sim-xarm6_1305-0" in by_name["sdk-sim-xarm6_1305-1"].reason
    assert by_name["sdk-sim-xarm6_1305-2"].status == "INCOMPLETE"
    assert by_name["sdk-sim-lite6-2"].status == "PASS"


def test_verify_evidence_summary_and_publish_workflow_guards(tmp_path: Path) -> None:
    import json

    import yaml

    from ufactory.quality.evidence_summary import verify_evidence_summary, write_evidence_summary

    commit = "a" * 40
    fast_path = tmp_path / "fast.json"
    pkg_path = tmp_path / "packaging.json"
    fast_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "fast",
                "passed": True,
                "git": {"commit": commit, "dirty": False},
                "checks": [{"name": "ruff-check", "status": "PASS", "duration_s": 0.1, "reason": ""}],
            }
        ),
        encoding="utf-8",
    )
    pkg_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "packaging",
                "passed": True,
                "git": {"commit": commit, "dirty": False},
                "checks": [{"name": "twine-check", "status": "PASS", "duration_s": 0.1, "reason": ""}],
            }
        ),
        encoding="utf-8",
    )
    summary_path = tmp_path / "summary.json"
    write_evidence_summary([fast_path, pkg_path], summary_path, release_version="0.4.2")

    verified = verify_evidence_summary(
        summary_path,
        expected_commit=commit,
        expected_version="0.4.2",
        required_modes=("fast", "packaging"),
    )
    assert verified["release_version"] == "0.4.2"

    with pytest.raises(ValueError, match="does not match expected"):
        verify_evidence_summary(summary_path, expected_commit="b" * 40)
    with pytest.raises(ValueError, match="release_version"):
        verify_evidence_summary(summary_path, expected_version="0.4.1")
    with pytest.raises(ValueError, match="missing required modes"):
        verify_evidence_summary(summary_path, required_modes=("fast", "hardware"))

    dirty_path = tmp_path / "dirty.json"
    dirty_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "fast",
                "passed": True,
                "git": {"commit": commit, "dirty": True},
                "checks": [{"name": "ruff-check", "status": "PASS", "duration_s": 0.1, "reason": ""}],
            }
        ),
        encoding="utf-8",
    )
    dirty_summary = tmp_path / "dirty_summary.json"
    write_evidence_summary([dirty_path], dirty_summary, release_version="0.4.2")
    with pytest.raises(ValueError, match="clean worktree"):
        verify_evidence_summary(dirty_summary, expected_commit=commit)

    publish_yml = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "publish.yml"
    wf = yaml.safe_load(publish_yml.read_text(encoding="utf-8"))
    steps = wf["jobs"]["build-and-verify"]["steps"]
    tag_step = next(s for s in steps if s.get("name") == "Verify release tag matches pyproject.toml version")
    assert "workflow_dispatch" in tag_step["if"] and "pypi" in tag_step["if"]
    assert any("project_check fast" in str(s.get("run", "")) for s in steps)
    assert any("verify_evidence_summary" in str(s.get("run", "")) for s in steps)
