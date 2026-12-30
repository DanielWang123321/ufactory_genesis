"""Unit tests for project-check helpers (no GPU / hardware devices)."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pytest
import yaml

from ufactory.quality.project_check import (
    DEEP_PYTEST_MARKER,
    FAST_CHECK_NAMES,
    FAST_PYTEST_MARKER,
    PACKAGING_CHECK_NAMES,
    ROBOT_KEYS,
    SIM_PYTEST_MARKER,
    CheckResult,
    ProjectCheck,
    _fast_pytest_parallel_args,
    _fast_report_complete,
    build_parser,
)
from ufactory.quality.project_check import (
    main as project_check_main,
)


def test_fast_report_complete_requires_all_checks() -> None:
    checks = [{"name": name, "status": "PASS"} for name in FAST_CHECK_NAMES]
    assert _fast_report_complete({"mode": "fast", "passed": True, "checks": checks}) is True
    assert _fast_report_complete({"mode": "fast", "passed": True, "checks": checks[:-1]}) is False
    assert _fast_report_complete({"mode": "sim", "passed": True, "checks": checks}) is False


def test_project_check_packaging_cli_parser_and_flag_validation(tmp_path: Path) -> None:
    parsed = build_parser().parse_args(["packaging", "--dist-dir", "dist", "--no-isolation"])
    assert parsed.mode == "packaging"
    assert parsed.dist_dir == Path("dist")
    assert parsed.no_isolation is True

    with pytest.raises(SystemExit) as exc_fast:
        project_check_main(["fast", "--dist-dir", str(tmp_path)])
    assert exc_fast.value.code == 2

    with pytest.raises(SystemExit) as exc_sim:
        project_check_main(["sim", "--no-isolation"])
    assert exc_sim.value.code == 2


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
    reports_dir = tmp_path / "reports" / "project-check"
    reports_dir.mkdir(parents=True)
    checks = [{"name": name, "status": "PASS"} for name in FAST_CHECK_NAMES]
    clean_fast = reports_dir / "20261211_000000_fast.json"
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


def test_hardware_devices_requires_confirm_real(tmp_path: Path) -> None:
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


def test_packaging_orchestration_missing_tools_dirty_source_and_clean_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_device_checks_reject_duplicate_physical_devices_and_abort_on_first_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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


def test_publish_workflow_guards() -> None:
    publish_yml = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "publish.yml"
    wf = yaml.safe_load(publish_yml.read_text(encoding="utf-8"))
    steps = wf["jobs"]["build-and-verify"]["steps"]
    tag_step = next(s for s in steps if s.get("name") == "Verify release tag matches pyproject.toml version")
    assert "workflow_dispatch" in tag_step["if"] and "pypi" in tag_step["if"]
    assert any("project_check fast" in str(s.get("run", "")) for s in steps)
    assert any("project_check packaging" in str(s.get("run", "")) for s in steps)
