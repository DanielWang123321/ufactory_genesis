"""Unit tests for sanitized release-evidence summaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ufactory.quality import project_check
from ufactory.quality.evidence_summary import build_evidence_document, summarize_report, write_evidence_summary


def test_summarize_report_redacts_ip_and_serial() -> None:
    report = {
        "format_version": 1,
        "mode": "hardware",
        "passed": True,
        "generated_at_utc": "2026-07-17T00:00:00+00:00",
        "git": {"commit": "deadbeef", "dirty": False},
        "environment": {
            "python": "3.13.0",
            "platform": "Linux",
            "genesis": "1.3.0",
            "torch": "2.10.0",
            "mujoco": None,
            "xarm_sdk": "1.0.0",
        },
        "checks": [
            {
                "name": "hardware-xarm6",
                "status": "PASS",
                "duration_s": 12.0,
                "reason": ("ok at 192.168.1.65 serial=ABC123 XI130504L56A13 LI100601A00001 AI1500123456 UF0850123456"),
                "output_tail": "raw output with XI130504L56A13",
                "data": {"serial_number": "XI130504L56A13", "command": ["should", "not", "appear"]},
            },
            {
                "name": "hardware-xarm7",
                "status": "INCOMPLETE",
                "duration_s": 0.0,
                "reason": "missing devices config",
            },
            {
                "name": "hardware-uf850",
                "status": "FAIL",
                "duration_s": 1.0,
                "reason": "boom",
            },
        ],
    }
    summary = summarize_report(report, source="reports/project-check/v0.2.7_hardware.json")
    assert summary["source_file"] == "v0.2.7_hardware.json"
    assert summary["passed"] is True
    assert summary["environment"]["xarm_sdk_installed"] is True
    assert summary["environment"]["mujoco_installed"] is False
    first = summary["checks"][0]
    assert "command" not in first
    assert "data" not in first
    assert "serial_number" not in first
    assert "output_tail" not in first
    assert (
        first["reason"] == "ok at <redacted-ip> <redacted-id> <redacted-id> <redacted-id> <redacted-id> <redacted-id>"
    )
    assert summary["check_counts"] == {"total": 3, "pass": 1, "fail": 1, "incomplete": 1}
    assert build_evidence_document([])["all_passed"] is False


def test_write_evidence_summary_roundtrip(tmp_path: Path) -> None:
    report_path = tmp_path / "v0.2.7_sim.json"
    report_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "sim",
                "passed": True,
                "generated_at_utc": "2026-07-17T00:00:00+00:00",
                "git": {"commit": "abc", "dirty": False},
                "environment": {"python": "3.13.0", "platform": "Linux", "genesis": "1.3.0"},
                "checks": [{"name": "pytest-gpu", "status": "PASS", "duration_s": 1.0, "reason": "ok"}],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "summary.json"
    document = write_evidence_summary([report_path], output)
    assert document["all_passed"] is True
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["kind"] == "ufactory_genesis_release_evidence_summary"
    assert loaded["reports"][0]["mode"] == "sim"


def test_write_evidence_summary_redacts_repo_model_and_legacy_batch_serials(tmp_path: Path) -> None:
    serials = (
        "FX851005TEST01",
        "LI100307TEST01",
        "LI100501TEST01",
        "LI100609TEST01",
        "XI130312TEST01",
        "XI130412TEST01",
        "XI130504L56A13",
        "XI130606XXXXXX",
        "XF130505D43A02",
        "XS130502F56A0C",
        "UF0850123456",
        "AI15000626001F",
    )
    report_path = tmp_path / "v0.4.0_hardware.json"
    report_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "hardware",
                "passed": True,
                "generated_at_utc": "2026-12-21T00:00:00+00:00",
                "git": {"commit": "deadbeef1234", "dirty": False},
                "environment": {"python": "3.13.0", "platform": "Linux", "genesis": "1.6.0"},
                "checks": [
                    {
                        "name": "hardware-matrix",
                        "status": "PASS",
                        "duration_s": 5.0,
                        "reason": f"v0.4.0 commit=deadbeef1234 ip=192.168.1.65 units={' '.join(serials)}",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "summary.json"
    write_evidence_summary([report_path], output)
    raw_json = output.read_text(encoding="utf-8")
    for sn in serials:
        assert sn not in raw_json, f"serial leaked into summary JSON: {sn}"
    assert "192.168.1.65" not in raw_json
    assert "<redacted-ip>" in raw_json
    assert "deadbeef1234" in raw_json
    assert "v0.4.0" in raw_json
    assert "3.13.0" in raw_json


def test_write_evidence_summary_redacts_underscore_delimited_serial_across_fields(tmp_path: Path) -> None:
    serial = "XI130506TEST01"
    ip = "192.168.1.67"
    report_path = tmp_path / f"v0.4.1_{serial}_hardware.json"
    report_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "hardware",
                "passed": True,
                "generated_at_utc": "2026-12-22T00:00:00+00:00",
                "git": {"commit": "deadbeef1234", "dirty": False},
                "environment": {"python": "3.14.0", "platform": "Linux", "genesis": "1.7.0"},
                "checks": [
                    {
                        "name": f"hardware_{serial}_pick_place",
                        "status": "PASS",
                        "duration_s": 5.0,
                        "reason": f"calib failed on xarm6_1305_{serial}_a1b2c3d4e5f6_calib.urdf at lite6_{ip}_host",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "summary.json"
    write_evidence_summary([report_path], output)
    raw_json = output.read_text(encoding="utf-8")
    assert serial not in raw_json
    assert ip not in raw_json
    assert "xarm6_1305_<redacted-id>_a1b2c3d4e5f6_calib.urdf" in raw_json
    assert "lite6_<redacted-ip>_host" in raw_json
    assert "hardware_<redacted-id>_pick_place" in raw_json
    assert "v0.4.1_<redacted-id>_hardware.json" in raw_json
    assert "deadbeef1234" in raw_json
    assert "v0.4.1" in raw_json


def _write_report(path: Path, *, passed: bool, mode: str = "sim") -> None:
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": mode,
                "passed": passed,
                "generated_at_utc": "2026-12-11T00:00:00+00:00",
                "git": {"commit": "abc123", "dirty": False},
                "environment": {"python": "3.13.0", "platform": "Linux", "genesis": "1.5.0"},
                "checks": [{"name": "pytest-gpu", "status": "PASS" if passed else "FAIL", "duration_s": 1.0}],
            }
        ),
        encoding="utf-8",
    )


def test_project_check_evidence_summary_cli_pass_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pass_report = tmp_path / "20261211_sim.json"
    fail_report = tmp_path / "20261211_deep.json"
    _write_report(pass_report, passed=True, mode="sim")
    _write_report(fail_report, passed=False, mode="deep")

    out_pass = tmp_path / "summary_pass.json"
    rc_pass = project_check.main(["evidence-summary", str(pass_report), "-o", str(out_pass)])
    stdout_pass = capsys.readouterr().out
    assert rc_pass == 0
    assert f"wrote {out_pass} (all_passed=True, reports=1)" in stdout_pass
    assert json.loads(out_pass.read_text(encoding="utf-8"))["all_passed"] is True

    out_fail = tmp_path / "summary_fail.json"
    rc_fail = project_check.main(["evidence-summary", str(pass_report), str(fail_report), "-o", str(out_fail)])
    stdout_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert f"wrote {out_fail} (all_passed=False, reports=2)" in stdout_fail
    loaded_fail = json.loads(out_fail.read_text(encoding="utf-8"))
    assert loaded_fail["all_passed"] is False
    assert len(loaded_fail["reports"]) == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["evidence-summary", "-o", "out.json"],
        ["evidence-summary", "r1.json"],
        ["evidence-summary", "r1.json", "-o", "out.json", "--version", "0.3.13"],
        ["evidence-summary", "r1.json", "-o", "out.json", "--report", "r.json"],
        ["evidence-summary", "r1.json", "-o", "out.json", "--devices", "devices.yaml"],
        ["evidence-summary", "r1.json", "-o", "out.json", "--confirm-real"],
        ["fast", "r1.json"],
        ["fast", "-o", "out.json"],
    ],
)
def test_project_check_evidence_summary_cli_rejects_invalid_args(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        project_check.main(argv)
    assert exc.value.code == 2
