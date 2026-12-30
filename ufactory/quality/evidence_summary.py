"""Sanitize local project-check reports for public Release attachments."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_IP_RE = re.compile(r"(?<![A-Za-z0-9])(?:\d{1,3}\.){3}\d{1,3}(?![A-Za-z0-9])")
_SERIALISH_RE = re.compile(r"(?<![A-Za-z0-9])(?:SN|serial)[=:\s]+[A-Za-z0-9_-]+(?![A-Za-z0-9])", re.IGNORECASE)
_BARE_SERIAL_RE = re.compile(r"(?<![A-Za-z0-9])(?:(?:X[A-Z]|LI|FX|UF|AI)\d{4})[A-Z0-9]{4,}(?![A-Za-z0-9])")


def scrub_text(text: str) -> str:
    text = _IP_RE.sub("<redacted-ip>", text)
    text = _SERIALISH_RE.sub("<redacted-id>", text)
    return _BARE_SERIAL_RE.sub("<redacted-id>", text)


def summarize_check(check: dict[str, Any]) -> dict[str, Any]:
    name = check.get("name")
    if isinstance(name, str):
        name = scrub_text(name)
    reason = check.get("reason")
    if isinstance(reason, str):
        reason = scrub_text(reason)
    return {
        "name": name,
        "status": check.get("status"),
        "duration_s": check.get("duration_s"),
        "reason": reason,
    }


def summarize_report(report: dict[str, Any], *, source: str) -> dict[str, Any]:
    raw_env = report.get("environment")
    env: dict[str, Any] = raw_env if isinstance(raw_env, dict) else {}
    raw_checks = report.get("checks")
    checks: list[Any] = raw_checks if isinstance(raw_checks, list) else []
    raw_git = report.get("git")
    git_map: dict[str, Any] = raw_git if isinstance(raw_git, dict) else {}
    return {
        "source_file": scrub_text(Path(source).name),
        "format_version": report.get("format_version"),
        "mode": report.get("mode"),
        "passed": report.get("passed"),
        "generated_at_utc": report.get("generated_at_utc"),
        "git": {
            "commit": git_map.get("commit"),
            "dirty": git_map.get("dirty"),
        },
        "environment": {
            "python": env.get("python"),
            "platform": env.get("platform"),
            "genesis": env.get("genesis"),
            "torch": env.get("torch"),
            "mujoco_installed": bool(env.get("mujoco")),
            "xarm_sdk_installed": bool(env.get("xarm_sdk")),
        },
        "checks": [summarize_check(item) for item in checks if isinstance(item, dict)],
        "check_counts": {
            "total": len(checks),
            "pass": sum(1 for item in checks if isinstance(item, dict) and item.get("status") == "PASS"),
            "fail": sum(1 for item in checks if isinstance(item, dict) and item.get("status") == "FAIL"),
            "incomplete": sum(1 for item in checks if isinstance(item, dict) and item.get("status") == "INCOMPLETE"),
        },
    }


def build_evidence_document(
    report_paths: list[Path],
    *,
    release_version: str | None = None,
) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    for path in report_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"report must be a JSON object: {path}")
        summaries.append(summarize_report(payload, source=str(path)))
    doc: dict[str, Any] = {
        "format_version": 1,
        "kind": "ufactory_genesis_release_evidence_summary",
        "all_passed": bool(summaries) and all(item.get("passed") is True for item in summaries),
        "reports": summaries,
    }
    if release_version is not None:
        ver = str(release_version).strip()
        if not ver:
            raise ValueError("release_version must be non-empty when provided")
        doc["release_version"] = ver
    return doc


def write_evidence_summary(
    report_paths: list[Path],
    output: Path,
    *,
    release_version: str | None = None,
) -> dict[str, Any]:
    document = build_evidence_document(report_paths, release_version=release_version)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return document


def verify_evidence_summary(
    path: str | Path,
    *,
    expected_commit: str | None = None,
    expected_version: str | None = None,
    required_modes: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate a sanitized release evidence summary against commit, version, and modes."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read evidence summary {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("evidence summary root must be a JSON object")
    if data.get("format_version") != 1:
        raise ValueError(f"unsupported evidence summary format_version: {data.get('format_version')!r}")
    if data.get("kind") != "ufactory_genesis_release_evidence_summary":
        raise ValueError(f"unexpected evidence summary kind: {data.get('kind')!r}")
    if data.get("all_passed") is not True:
        raise ValueError("evidence summary all_passed is not True")
    if expected_version is not None:
        recorded_ver = data.get("release_version")
        if recorded_ver is not None and str(recorded_ver).strip() != str(expected_version).strip():
            raise ValueError(
                f"evidence summary release_version {recorded_ver!r} does not match expected {expected_version!r}"
            )
    reports = data.get("reports")
    if not isinstance(reports, list) or not reports:
        raise ValueError("evidence summary must contain a non-empty reports list")
    seen_modes: set[str] = set()
    for idx, report in enumerate(reports):
        if not isinstance(report, dict):
            raise ValueError(f"evidence summary report[{idx}] must be an object")
        if report.get("format_version") != 1 or report.get("passed") is not True:
            raise ValueError(f"evidence summary report[{idx}] did not pass with format_version=1")
        git_info = report.get("git")
        if not isinstance(git_info, dict) or git_info.get("dirty") is not False:
            raise ValueError(f"evidence summary report[{idx}] must come from a clean worktree")
        commit = git_info.get("commit")
        if not isinstance(commit, str) or not commit.strip() or commit == "unknown":
            raise ValueError(f"evidence summary report[{idx}] has an invalid git commit")
        if expected_commit is not None and commit.strip() != expected_commit.strip():
            raise ValueError(
                f"evidence summary report[{idx}] commit {commit!r} does not match expected {expected_commit!r}"
            )
        checks = report.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError(f"evidence summary report[{idx}] has no check entries")
        for chk in checks:
            if not isinstance(chk, dict) or chk.get("status") != "PASS":
                raise ValueError(f"evidence summary report[{idx}] contains non-PASS check: {chk!r}")
        mode = report.get("mode")
        if isinstance(mode, str) and mode:
            seen_modes.add(mode)
    missing_modes = sorted(set(required_modes) - seen_modes)
    if missing_modes:
        raise ValueError(f"evidence summary missing required modes: {missing_modes}")
    return data
