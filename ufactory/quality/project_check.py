"""Local quality checks (no remote CI required)."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ufactory.config import RepositoryAssetStore, load_runtime_config
from ufactory.quality.evidence_summary import write_evidence_summary
from ufactory.quality.packaging import (
    find_built_artifacts,
    inspect_sdist,
    inspect_wheel,
    load_project_metadata,
    run_clean_venv_smoke,
)
from ufactory.safety.gate import sha256_file

MODES = ("fast", "sim", "sdk-sim", "hardware", "packaging", "release", "deep")
CLI_MODES = (*MODES, "evidence-summary")
ROBOT_KEYS = ("xarm5_1305", "xarm6_1305", "xarm7_1305", "uf850", "lite6")

FAST_PYTEST_MARKER = "not slow and not gpu and not integration and not display and not hardware"
SIM_PYTEST_MARKER = "gpu and not slow and not integration and not display and not hardware"
DEEP_PYTEST_MARKER = "(slow or integration or display) and not hardware"

# Evidence from an earlier commit may be reused when HEAD only touches these paths.
EVIDENCE_CARRY_PATH_PREFIXES = (
    "README.md",
    "README_zh.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "LICENSE",
    "docs/",
    "examples/README.md",
    "examples/README_zh.md",
    "examples/simulation/README.md",
    "examples/simulation/README_zh.md",
    "examples/simulation/pick_place/README.md",
    "examples/simulation/pick_place/README_zh.md",
    "examples/simulation/packaging/README.md",
    "examples/simulation/packaging/README_zh.md",
)

FAST_CHECK_NAMES = (
    "config-assets",
    "ruff-check",
    "ruff-format",
    "mypy-domain",
    "compileall",
    "pytest-fast",
    "pytest-safety-coverage",
    "safety-coverage-threshold",
)

PACKAGING_CHECK_NAMES = (
    "twine-check",
    "wheel-inspect",
    "sdist-inspect",
    "wheel-install-smoke",
    "sdist-install-smoke",
)

# Validated pins may carry advisories without a compatible fix in this stack.
# Genesis 1.5.0 dropped moviepy (unlocking pillow>=13.0.0) and upgrading torch to
# 2.15.0 cleared all legacy pillow 11.3.0 and torch 2.10.0 advisories.
PIP_AUDIT_IGNORED_VULNS: tuple[str, ...] = ()

UV_EXPORT_EXTRAS = ("real", "rl", "dev")
# PASS reports a release needs for its commit (or a docs-only descendant); deep runs the example
# scripts and the integration / display / slow suites that no other tier executes.
RELEASE_EVIDENCE = ("sim", "sdk-sim", "hardware", "deep")


@dataclass
class CheckResult:
    name: str
    status: str
    duration_s: float
    command: list[str] = field(default_factory=list)
    exit_code: int | None = None
    reason: str = ""
    output_tail: str = ""
    data: dict[str, Any] = field(default_factory=dict)


def _fast_pytest_parallel_args() -> tuple[str, ...]:
    """Return ``pytest-xdist`` flags for parallel ``pytest-fast`` runs when installed."""
    if importlib.util.find_spec("xdist") is None:
        return ()
    workers = min(8, os.cpu_count() or 1)
    if workers <= 1:
        return ()
    return ("-n", str(workers), "--dist", "worksteal")


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git(args: Sequence[str], root: Path) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def package_version(root: Path) -> str:
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("pyproject.toml project.version is required")
    return version.strip()


def _path_allowed_for_evidence_carry(path: str) -> bool:
    normalized = path.replace("\\", "/")
    for prefix in EVIDENCE_CARRY_PATH_PREFIXES:
        if prefix.endswith("/"):
            if normalized.startswith(prefix):
                return True
        elif normalized == prefix:
            return True
    return False


def commits_differ_only_by_docs(root: Path, base: str, head: str) -> bool:
    if base == head:
        return True
    try:
        diff = subprocess.run(
            ["git", "diff", "--no-renames", "--name-only", "-z", f"{base}..{head}"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    paths = [item for item in diff.split("\x00") if item]
    if not paths:
        return True
    return all(_path_allowed_for_evidence_carry(path) for path in paths)


def _passed_check_names(report: dict[str, Any]) -> set[str] | None:
    """Return check names iff ``checks`` is a non-empty list where every entry passed."""
    checks = report.get("checks")
    if not isinstance(checks, list) or not checks:
        return None
    names: set[str] = set()
    for item in checks:
        if not isinstance(item, dict):
            return None
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or item.get("status") != "PASS":
            return None
        names.add(name)
    return names


def _report_complete(report: dict[str, Any], *, mode: str, required_names: Sequence[str]) -> bool:
    if "format_version" in report and report.get("format_version") != 1:
        return False
    if report.get("mode") != mode or report.get("passed") is not True:
        return False
    names = _passed_check_names(report)
    if names is None:
        return False
    return set(required_names).issubset(names)


def _evidence_report_complete(report: dict[str, Any], required: str) -> bool:
    """Validate format, mode, non-empty PASS check list, and required checks for release evidence."""
    if report.get("format_version") != 1:
        return False
    if report.get("mode") != required or report.get("passed") is not True:
        return False
    names = _passed_check_names(report)
    if names is None:
        return False
    if required == "sim":
        has_fast = "fast" in names or set(FAST_CHECK_NAMES).issubset(names)
        return "pytest-sim" in names and has_fast
    if required == "deep":
        return "pytest-deep" in names
    if required in ("sdk-sim", "hardware"):
        return all(
            any(re.fullmatch(rf"{re.escape(required)}-{re.escape(key)}-\d+", name) for name in names)
            for key in ROBOT_KEYS
        )
    return False


def _fast_report_complete(report: dict[str, Any]) -> bool:
    return _report_complete(report, mode="fast", required_names=FAST_CHECK_NAMES)


def _packaging_report_complete(report: dict[str, Any]) -> bool:
    return _report_complete(report, mode="packaging", required_names=PACKAGING_CHECK_NAMES)


def _report_from_clean_worktree(report: dict[str, Any]) -> bool:
    """Return True iff the report records a valid commit from a clean git worktree."""
    git = report.get("git")
    if not isinstance(git, dict):
        return False
    commit = git.get("commit")
    if not isinstance(commit, str) or not commit or commit == "unknown":
        return False
    return git.get("dirty") is False


def filter_uv_export_lines(text: str) -> list[str]:
    """Drop comments and editable lines from ``uv export`` output."""
    return [
        line for line in text.splitlines() if line.strip() and not line.startswith("#") and not line.startswith("-e ")
    ]


def build_pip_audit_command(requirements_path: Path, *, python: str | None = None) -> list[str]:
    """Audit a fully pinned requirements file without creating a temp venv or downloading wheels."""
    command: list[str] = [
        python or sys.executable,
        "-m",
        "pip_audit",
        "--strict",
        "--no-deps",
        "--disable-pip",
        "--progress-spinner",
        "off",
        "--timeout",
        "30",
        "-r",
        str(requirements_path),
    ]
    for vuln_id in PIP_AUDIT_IGNORED_VULNS:
        command.extend(["--ignore-vuln", vuln_id])
    return command


def compare_lock_to_installed(requirement_lines: Sequence[str]) -> dict[str, Any]:
    """Compare active exact pins to the current environment.

    Installed version drift is a hard failure signal for callers. Packages listed
    in the lock export but not installed are reported only (extras may be absent).
    """
    from packaging.requirements import Requirement
    from packaging.version import InvalidVersion, Version

    mismatches: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    matched = 0
    skipped = 0
    for line in requirement_lines:
        try:
            req = Requirement(line)
        except ValueError:
            skipped += 1
            continue
        if req.marker is not None and not req.marker.evaluate():
            continue
        pinned: str | None = None
        for spec in req.specifier:
            if spec.operator != "==":
                pinned = None
                break
            pinned = spec.version
        if pinned is None:
            skipped += 1
            continue
        try:
            installed = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            missing.append({"name": req.name, "locked": pinned})
            continue
        try:
            same = Version(installed) == Version(pinned)
        except InvalidVersion:
            same = installed == pinned
        if same:
            matched += 1
        else:
            mismatches.append({"name": req.name, "locked": pinned, "installed": installed})
    return {
        "matched": matched,
        "missing": missing,
        "mismatches": mismatches,
        "skipped": skipped,
    }


class ProjectCheck:
    def __init__(self, root: Path, mode: str) -> None:
        self.root = root
        self.mode = mode
        self.results: list[CheckResult] = []
        try:
            self.commit = _git(("rev-parse", "HEAD"), root)
            self.dirty = bool(_git(("status", "--porcelain"), root))
        except (OSError, subprocess.CalledProcessError):
            self.commit = "unknown"
            self.dirty = True

    def command(
        self,
        name: str,
        command: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        record: bool = True,
        cwd: Path | None = None,
    ) -> CheckResult:
        started = time.perf_counter()
        try:
            run = subprocess.run(
                list(command),
                cwd=cwd or self.root,
                env=env,
                capture_output=True,
                text=True,
                timeout=3600,
            )
            output = (run.stdout + "\n" + run.stderr).strip()
            result = CheckResult(
                name=name,
                status="PASS" if run.returncode == 0 else "FAIL",
                duration_s=time.perf_counter() - started,
                command=list(command),
                exit_code=run.returncode,
                reason="" if run.returncode == 0 else f"command exited with {run.returncode}",
                output_tail=output[-12000:],
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result = CheckResult(
                name=name,
                status="FAIL",
                duration_s=time.perf_counter() - started,
                command=list(command),
                reason=str(exc),
            )
        if record:
            self.results.append(result)
        return result

    def record(self, name: str, function: Any) -> CheckResult:
        started = time.perf_counter()
        try:
            data = function() or {}
            result = CheckResult(name, "PASS", time.perf_counter() - started, data=data)
        except Exception as exc:
            result = CheckResult(name, "FAIL", time.perf_counter() - started, reason=str(exc))
        self.results.append(result)
        return result

    def incomplete(self, name: str, reason: str) -> None:
        self.results.append(CheckResult(name, "INCOMPLETE", 0.0, reason=reason))

    def config_and_assets(self) -> dict[str, Any]:
        store = RepositoryAssetStore.discover(self.root)
        manifest = store.validate_manifest()
        hashes = manifest.get("sha256", {})
        if not isinstance(hashes, dict):
            raise ValueError("asset manifest sha256 must be a mapping")
        for relative, expected in hashes.items():
            actual = sha256_file(store.require(relative))
            if actual != expected:
                raise ValueError(f"asset hash mismatch: {relative}")
        configs = {key: load_runtime_config(key, asset_store=store).sha256 for key in ROBOT_KEYS}
        if len(set(configs.values())) != len(configs):
            raise ValueError("robot default configurations unexpectedly share a hash")
        return {"manifest_version": manifest["manifest_version"], "config_sha256": configs}

    def fast(self) -> None:
        python = sys.executable
        self.record("config-assets", self.config_and_assets)
        self.command("ruff-check", (python, "-m", "ruff", "check", "."))
        self.command("ruff-format", (python, "-m", "ruff", "format", "--check", "."))
        self.command(
            "mypy-domain",
            (
                python,
                "-m",
                "mypy",
                "--strict",
                "--follow-imports=silent",
                "ufactory/__init__.py",
                "ufactory/types.py",
                "ufactory/config",
                "ufactory/control",
                "ufactory/robots",
                "ufactory/cli",
                "ufactory/hardware",
                "ufactory/quality",
                "ufactory/training/__init__.py",
                "ufactory/training/artifacts.py",
                "ufactory/training/asymmetric.py",
                "ufactory/training/env_protocol.py",
                "ufactory/training/recipe.py",
                "ufactory/training/runtime.py",
                "ufactory/training/train_config.py",
                "ufactory/training/wrappers.py",
                "ufactory/grippers/__init__.py",
                "ufactory/grippers/vacuum.py",
                "ufactory/grippers/g2.py",
                "ufactory/grippers/robotiq.py",
                "ufactory/grippers/adapters.py",
                "ufactory/kinematics/__init__.py",
                "ufactory/kinematics/orientation.py",
                "ufactory/kinematics/controller_fk.py",
                "ufactory/kinematics/tcp_offset.py",
                "ufactory/kinematics/calibration.py",
                "ufactory/manipulation/__init__.py",
                "ufactory/manipulation/tcp.py",
                "ufactory/manipulation/workflow.py",
                "ufactory/manipulation/commands.py",
                "ufactory/manipulation/packaging/core.py",
                "ufactory/dynamics/__init__.py",
                "ufactory/dynamics/calibration.py",
                "ufactory/dynamics/analysis.py",
                "ufactory/dynamics/poses.py",
                "ufactory/safety/__init__.py",
                "ufactory/safety/models.py",
                "ufactory/safety/interfaces.py",
                "ufactory/safety/statistics.py",
                "ufactory/safety/sdk_sim.py",
                "ufactory/safety/gate.py",
                "ufactory/safety/approved.py",
                "ufactory/safety/clock.py",
                "ufactory/trajectory/profile.py",
                "ufactory/trajectory/segments.py",
                "ufactory/trajectory/planner.py",
                "ufactory/trajectory/validation.py",
                "ufactory/trajectory/execution.py",
                "ufactory/trajectory/trajectory_check.py",
                "ufactory/trajectory/bio_g2_frames.py",
                "ufactory/trajectory/g2_confirmation.py",
                "ufactory/simulation/bio_g2_workstation.py",
                "ufactory/simulation/gripper_protocol.py",
                "ufactory/simulation/linkage_collision.py",
            ),
        )
        self.command("compileall", (python, "-m", "compileall", "-q", "ufactory", "examples"))
        fast_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "QD_KERNEL_COVERAGE": "0",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        self.command(
            "pytest-fast",
            (
                python,
                "-m",
                "pytest",
                "-q",
                *_fast_pytest_parallel_args(),
                "-m",
                FAST_PYTEST_MARKER,
                "--cov=ufactory",
                "--cov-branch",
                "--cov-fail-under=75",
                "--cov-report=term-missing",
            ),
            env=fast_env,
        )
        self.command(
            "pytest-safety-coverage",
            (
                python,
                "-m",
                "pytest",
                "-q",
                "tests/safety",
                # Prefer --cov=ufactory over --cov=ufactory.safety: the submodule
                # path triggers a numpy extension double-load on Torch-less CI.
                "--cov=ufactory",
                "--cov-branch",
                "--cov-fail-under=0",
                "--cov-report=term-missing",
            ),
            env=fast_env,
        )
        self.command(
            "safety-coverage-threshold",
            (
                python,
                "-m",
                "coverage",
                "report",
                "--include=ufactory/safety/*",
                "--omit=ufactory/safety/adapters/*",
                "--fail-under=90",
                "--show-missing",
            ),
            env=fast_env,
        )

    def sim(self) -> None:
        reused = None if self.dirty else self._find_reusable_fast_report()
        if reused is not None:
            self.results.append(
                CheckResult(
                    "fast",
                    "PASS",
                    0.0,
                    reason="reused same-commit fast report",
                    data={"reused_from": reused.get("_reused_from")},
                )
            )
        else:
            self.fast()
        self.command(
            "pytest-sim",
            (sys.executable, "-m", "pytest", "-q", "-m", SIM_PYTEST_MARKER, "--maxfail=1"),
        )

    def deep(self) -> None:
        """Heavy maintainer suite; release requires its PASS report (run ``project-check fast`` first).

        Collects slow / integration / display markers (excluding hardware) —
        strictly orthogonal to ``fast`` and ``sim`` so no tests run twice.
        Five-robot cabinet CLI evidence belongs in ``sdk-sim`` (already
        parallel by robot IP); in-process GPU stays serial.
        """
        self.command(
            "pytest-deep",
            (
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-m",
                DEEP_PYTEST_MARKER,
                "--maxfail=1",
            ),
        )

    def _run_inventory_command(
        self,
        name: str,
        command: list[str],
        *,
        robot_key: str,
        serial_number: str,
    ) -> CheckResult:
        result = self.command(name, command, record=False)
        result.data.update(robot_key=robot_key, serial_number=serial_number)
        return result

    @staticmethod
    def _extract_inventory_ips(row: dict[str, Any], commands: Sequence[Sequence[str]]) -> set[str]:
        ips: set[str] = set()
        raw_ip = row.get("ip")
        if isinstance(raw_ip, str) and raw_ip.strip():
            ips.add(raw_ip.strip())
        for argv in commands:
            idx = 0
            while idx < len(argv):
                token = argv[idx]
                if token == "--ip" and idx + 1 < len(argv):
                    val = argv[idx + 1].strip()
                    if val:
                        ips.add(val)
                    idx += 2
                    continue
                if token.startswith("--ip="):
                    val = token.split("=", 1)[1].strip()
                    if val:
                        ips.add(val)
                idx += 1
        return ips

    def _inventory(self, path: Path | None, mode: str, *, confirm_real: bool) -> None:
        if path is None or not path.is_file():
            self.incomplete(f"{mode}-inventory", "an operator-maintained --inventory YAML is required")
            return
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != 1:
            self.results.append(CheckResult(f"{mode}-inventory", "FAIL", 0.0, reason="invalid inventory format"))
            return
        robots = data.get("robots")
        if not isinstance(robots, list):
            self.results.append(CheckResult(f"{mode}-inventory", "FAIL", 0.0, reason="robots must be a list"))
            return
        by_key: dict[str, dict[str, Any]] = {}
        duplicate_keys: list[str] = []
        for item in robots:
            if not isinstance(item, dict):
                continue
            rkey = str(item.get("robot_key"))
            if rkey in by_key:
                duplicate_keys.append(rkey)
            by_key[rkey] = item
        if duplicate_keys:
            self.results.append(
                CheckResult(
                    f"{mode}-inventory",
                    "FAIL",
                    0.0,
                    reason=f"duplicate robot_key entries: {sorted(set(duplicate_keys))}",
                )
            )
            return
        missing = sorted(set(ROBOT_KEYS) - set(by_key))
        if missing:
            self.results.append(CheckResult(f"{mode}-inventory", "FAIL", 0.0, reason=f"missing robots: {missing}"))
            return
        if mode == "hardware" and not confirm_real:
            self.results.append(CheckResult("hardware-confirmation", "FAIL", 0.0, reason="--confirm-real is required"))
            return

        # Validate rows and physical device uniqueness first, then run one robot's
        # command matrix per worker so distinct physical robots proceed in parallel
        # while the same physical robot stays serial and stops on first failure.
        jobs: list[tuple[str, str, list[list[str]]]] = []
        serial_owners: dict[str, list[str]] = {}
        ip_owners: dict[str, list[str]] = {}
        for key in ROBOT_KEYS:
            row = by_key[key]
            serial = str(row.get("serial_number", "")).strip()
            if len(serial) < 8 or serial == "REQUIRED":
                self.incomplete(f"{mode}-{key}-identity", "inventory requires the complete robot serial number")
                continue
            serial_owners.setdefault(serial.upper(), []).append(key)
            commands = row.get(f"{mode}_commands")
            if not isinstance(commands, list) or not commands:
                self.incomplete(f"{mode}-{key}", "inventory has no approved command matrix")
                continue
            normalized: list[list[str]] = []
            invalid = False
            for index, command in enumerate(commands):
                if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
                    self.results.append(
                        CheckResult(f"{mode}-{key}-{index}", "FAIL", 0.0, reason="command must be argv list")
                    )
                    invalid = True
                    break
                normalized.append(list(command))
            if not invalid:
                for ip in self._extract_inventory_ips(row, normalized):
                    ip_owners.setdefault(ip, []).append(key)
                jobs.append((key, serial, normalized))

        conflicts: list[str] = []
        for serial_key, owners in sorted(serial_owners.items()):
            if len(owners) > 1:
                conflicts.append(f"duplicate serial_number {serial_key} shared by {owners}")
        for ip, owners in sorted(ip_owners.items()):
            if len(owners) > 1:
                conflicts.append(f"duplicate controller IP {ip} shared by {owners}")
        if conflicts:
            self.results.append(
                CheckResult(
                    f"{mode}-inventory-conflict",
                    "FAIL",
                    0.0,
                    reason="; ".join(conflicts),
                )
            )
            return

        if not jobs:
            return

        def _robot_job(item: tuple[str, str, list[list[str]]]) -> list[CheckResult]:
            key, serial, commands = item
            robot_results: list[CheckResult] = []
            failed_command: str | None = None
            for index, command in enumerate(commands):
                cmd_name = f"{mode}-{key}-{index}"
                if failed_command is not None:
                    robot_results.append(
                        CheckResult(
                            cmd_name,
                            "INCOMPLETE",
                            0.0,
                            command=list(command),
                            reason=f"aborted after failure in {failed_command}",
                            data={"robot_key": key, "serial_number": serial},
                        )
                    )
                    continue
                res = self._run_inventory_command(
                    cmd_name,
                    command,
                    robot_key=key,
                    serial_number=serial,
                )
                robot_results.append(res)
                if res.status != "PASS":
                    failed_command = cmd_name
            return robot_results

        # Cap workers at robot count; hardware/sdk-sim use distinct IPs per key.
        with ThreadPoolExecutor(max_workers=min(len(jobs), len(ROBOT_KEYS))) as pool:
            futures = [pool.submit(_robot_job, job) for job in jobs]
            for future in as_completed(futures):
                self.results.extend(future.result())

        # Stable report order: robot key then command index.
        inventory_prefix = f"{mode}-"
        inventory_results = [item for item in self.results if item.name.startswith(inventory_prefix)]
        other_results = [item for item in self.results if not item.name.startswith(inventory_prefix)]

        def _sort_key(result: CheckResult) -> tuple[str, int]:
            match = re.fullmatch(rf"{re.escape(mode)}-(.+)-(\d+)", result.name)
            if match is None:
                return (result.name, 0)
            return (match.group(1), int(match.group(2)))

        self.results = other_results + sorted(inventory_results, key=_sort_key)

    def _find_reusable_report(
        self,
        glob_pattern: str,
        complete_fn: Callable[[dict[str, Any]], bool],
    ) -> dict[str, Any] | None:
        evidence_dir = self.root / "reports" / "project-check"
        if not evidence_dir.is_dir():
            return None
        candidates: list[tuple[float, Path, dict[str, Any]]] = []
        for path in evidence_dir.glob(glob_pattern):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not _report_from_clean_worktree(report):
                continue
            if report["git"]["commit"] != self.commit:
                continue
            if not complete_fn(report):
                continue
            mtime = path.stat().st_mtime
            candidates.append((mtime, path, report))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, path, report = candidates[0]
        report = dict(report)
        report["_reused_from"] = str(path)
        return report

    def _find_reusable_fast_report(self) -> dict[str, Any] | None:
        return self._find_reusable_report("*_fast.json", _fast_report_complete)

    def _find_reusable_packaging_report(self) -> dict[str, Any] | None:
        return self._find_reusable_report("*_packaging.json", _packaging_report_complete)

    def snapshot_fast(self, *, record: bool = True) -> list[CheckResult]:
        results: list[CheckResult] = []
        reused = self._find_reusable_fast_report()
        if reused is not None:
            results.append(
                CheckResult(
                    "snapshot-fast",
                    "PASS",
                    0.0,
                    reason="reused same-commit fast report",
                    data={"snapshot_report": reused, "reused_from": reused.get("_reused_from")},
                )
            )
            if record:
                self.results.extend(results)
            return results

        # Use a detached worktree so snapshot tests that call ``git ls-files`` /
        # ``git show`` still have repository metadata (``git archive`` does not).
        with tempfile.TemporaryDirectory(prefix="ufactory-release-") as temp_dir:
            snapshot = Path(temp_dir) / "source"
            add = subprocess.run(
                ["git", "worktree", "add", "--detach", str(snapshot), "HEAD"],
                cwd=self.root,
                capture_output=True,
                text=True,
            )
            if add.returncode != 0:
                results.append(
                    CheckResult("snapshot-fast", "FAIL", 0.0, reason=add.stderr.strip() or add.stdout.strip())
                )
                if record:
                    self.results.extend(results)
                return results
            report_path = Path(temp_dir) / "snapshot-report.json"
            env = {**os.environ, "PYTHONPATH": str(snapshot), "CUDA_VISIBLE_DEVICES": ""}
            try:
                result = self.command(
                    "snapshot-fast",
                    (sys.executable, "-m", "ufactory.quality.project_check", "fast", "--report", str(report_path)),
                    env=env,
                    record=False,
                    cwd=snapshot,
                )
            finally:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(snapshot)],
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                )
            if result.status == "PASS" and report_path.is_file():
                result.data["snapshot_report"] = json.loads(report_path.read_text(encoding="utf-8"))
            results.append(result)
        if record:
            self.results.extend(results)
        return results

    def _collect_evidence(self, required: str) -> list[str]:
        evidence_dir = self.root / "reports" / "project-check"
        matches: list[str] = []
        if not evidence_dir.is_dir():
            return matches
        for path in evidence_dir.glob(f"*_{required}.json"):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(report, dict):
                continue
            if not _evidence_report_complete(report, required):
                continue
            if not _report_from_clean_worktree(report):
                continue
            evidence_commit = report["git"]["commit"]
            if evidence_commit == self.commit or commits_differ_only_by_docs(self.root, evidence_commit, self.commit):
                matches.append(str(path))
        return matches

    def _export_and_audit(self) -> list[CheckResult]:
        """Frozen uv.lock audit without temp-venv wheel downloads, plus installed drift check."""
        results: list[CheckResult] = []
        with tempfile.TemporaryDirectory(prefix="ufactory-pip-audit-") as temp_dir:
            export_path = Path(temp_dir) / "uv-export.txt"
            filtered_path = Path(temp_dir) / "requirements.txt"
            export_cmd: list[str] = [
                "uv",
                "export",
                "--frozen",
                "--no-annotate",
                "--no-hashes",
            ]
            for extra in UV_EXPORT_EXTRAS:
                export_cmd.extend(["--extra", extra])
            export_cmd.extend(["-o", str(export_path)])
            export = subprocess.run(
                export_cmd,
                cwd=self.root,
                capture_output=True,
                text=True,
            )
            if export.returncode != 0:
                results.append(
                    CheckResult(
                        "pip-audit",
                        "FAIL",
                        0.0,
                        reason=(export.stderr or export.stdout or "uv export failed").strip(),
                    )
                )
                return results

            lines = filter_uv_export_lines(export_path.read_text(encoding="utf-8"))
            filtered_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            results.append(self.command("pip-audit", build_pip_audit_command(filtered_path), record=False))

            comparison = compare_lock_to_installed(lines)
            mismatches = comparison["mismatches"]
            if mismatches:
                sample = ", ".join(
                    f"{item['name']} locked={item['locked']} installed={item['installed']}" for item in mismatches[:5]
                )
                more = f" (+{len(mismatches) - 5} more)" if len(mismatches) > 5 else ""
                results.append(
                    CheckResult(
                        "lock-installed-match",
                        "FAIL",
                        0.0,
                        reason=f"{len(mismatches)} installed version drift(s): {sample}{more}",
                        data=comparison,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "lock-installed-match",
                        "PASS",
                        0.0,
                        reason=(
                            f"matched={comparison['matched']} "
                            f"missing={len(comparison['missing'])} "
                            f"(missing extras not failing)"
                        ),
                        data=comparison,
                    )
                )
        return results

    def packaging(self, *, dist_dir: Path | None = None, no_isolation: bool = False) -> None:
        """Build (unless ``dist_dir`` is given), twine-check, inspect, and clean-venv smoke sdist + wheel."""
        missing_tools: list[str] = []
        if dist_dir is None and importlib.util.find_spec("build") is None:
            missing_tools.append("build")
        if importlib.util.find_spec("twine") is None:
            missing_tools.append("twine")
        if missing_tools:
            self.results.append(
                CheckResult(
                    "packaging-tools",
                    "FAIL",
                    0.0,
                    reason=f"missing packaging tool(s) {missing_tools}; install with `pip install build twine`",
                )
            )
            return

        meta = load_project_metadata(self.root)
        expected_name = str(meta["name"])
        expected_version = str(meta["version"])
        expected_license = meta.get("license") if isinstance(meta.get("license"), str) else None

        with contextlib.ExitStack() as stack:
            if dist_dir is None:
                resolved_dist = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ufactory-dist-")))
                bundled_before = (self.root / "ufactory" / "_bundled").exists()
                build_cmd = [sys.executable, "-m", "build", "--outdir", str(resolved_dist)]
                if no_isolation:
                    build_cmd.append("--no-isolation")
                build_result = self.command("packaging-build", build_cmd)
                if not bundled_before and (self.root / "ufactory" / "_bundled").exists():
                    self.results.append(
                        CheckResult(
                            "packaging-source-clean",
                            "FAIL",
                            0.0,
                            reason="build unexpectedly created ufactory/_bundled inside the source tree",
                        )
                    )
                    return
                if build_result.status != "PASS":
                    return
            else:
                resolved_dist = dist_dir.resolve()

            try:
                sdist_path, wheel_path = find_built_artifacts(
                    resolved_dist,
                    expected_name=expected_name,
                    expected_version=expected_version,
                )
            except (FileNotFoundError, ValueError) as exc:
                self.results.append(CheckResult("packaging-artifacts", "FAIL", 0.0, reason=str(exc)))
                return

            self.command(
                "twine-check",
                (sys.executable, "-m", "twine", "check", "--strict", str(sdist_path), str(wheel_path)),
            )
            self.record("wheel-inspect", lambda: inspect_wheel(wheel_path, expected_license=expected_license))
            self.record("sdist-inspect", lambda: inspect_sdist(sdist_path))
            self.record(
                "wheel-install-smoke",
                lambda: run_clean_venv_smoke(
                    wheel_path,
                    expected_name=expected_name,
                    expected_version=expected_version,
                ),
            )
            self.record(
                "sdist-install-smoke",
                lambda: run_clean_venv_smoke(
                    sdist_path,
                    expected_name=expected_name,
                    expected_version=expected_version,
                    no_build_isolation=no_isolation,
                ),
            )

    def _check_packaging(self) -> list[CheckResult]:
        reused = self._find_reusable_packaging_report()
        if reused is not None:
            return [
                CheckResult(
                    "packaging",
                    "PASS",
                    0.0,
                    reason="reused same-commit packaging report",
                    data={"reused_from": reused.get("_reused_from")},
                )
            ]
        runner = ProjectCheck(self.root, "packaging")
        runner.packaging()
        return list(runner.results)

    def release(self, version: str | None) -> None:
        expected = package_version(self.root)
        if version != expected:
            self.results.append(
                CheckResult(
                    "release-version",
                    "FAIL",
                    0.0,
                    reason=f"--version must match pyproject.toml ({expected})",
                )
            )
        else:
            self.results.append(CheckResult("release-version", "PASS", 0.0, data={"version": expected}))
        if self.dirty:
            self.results.append(CheckResult("clean-worktree", "FAIL", 0.0, reason="release requires a clean worktree"))
            return
        self.results.append(CheckResult("clean-worktree", "PASS", 0.0))

        # Snapshot (local) and lock audit (network/vuln DB) in parallel; stable append order.
        with ThreadPoolExecutor(max_workers=2) as pool:
            snap_future = pool.submit(self.snapshot_fast, record=False)
            audit_future = pool.submit(self._export_and_audit)
            snapshot_results = snap_future.result()
            audit_results = audit_future.result()
        self.results.extend(snapshot_results)
        self.results.extend(audit_results)
        self.results.extend(self._check_packaging())

        for required in RELEASE_EVIDENCE:
            matches = self._collect_evidence(required)
            if matches:
                self.results.append(CheckResult(f"evidence-{required}", "PASS", 0.0, data={"reports": matches}))
            else:
                self.incomplete(f"evidence-{required}", f"no PASS evidence for commit {self.commit}")

    def report(self) -> dict[str, Any]:
        passed = bool(self.results) and all(result.status == "PASS" for result in self.results)
        return {
            "format_version": 1,
            "mode": self.mode,
            "passed": passed,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git": {"commit": self.commit, "dirty": self.dirty},
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "genesis": _version("genesis-world"),
                "mujoco": _version("mujoco"),
                "torch": _version("torch"),
                "xarm_sdk": _version("xarm-python-sdk"),
            },
            "checks": [asdict(result) for result in self.results],
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="project-check", allow_abbrev=False)
    parser.add_argument("mode", choices=CLI_MODES)
    parser.add_argument(
        "reports",
        nargs="*",
        type=Path,
        help="project-check JSON reports (evidence-summary mode)",
    )
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--confirm-real", action="store_true")
    parser.add_argument("--version")
    parser.add_argument("--dist-dir", type=Path, help="pre-built dist directory to verify (packaging mode)")
    parser.add_argument(
        "--no-isolation",
        action="store_true",
        help="pass --no-isolation/--no-build-isolation during packaging mode",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="sanitized summary JSON output path (evidence-summary mode)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "evidence-summary":
        if not args.reports:
            parser.error("evidence-summary requires one or more report paths")
        if args.output is None:
            parser.error("evidence-summary requires -o/--output")
        if (
            args.inventory is not None
            or args.confirm_real
            or args.version is not None
            or args.dist_dir is not None
            or args.no_isolation
            or args.report is not None
        ):
            parser.error("evidence-summary only accepts report paths and -o/--output")
        document = write_evidence_summary(list(args.reports), args.output)
        print(f"wrote {args.output} (all_passed={document['all_passed']}, reports={len(document['reports'])})")
        return 0 if document["all_passed"] else 1
    if args.reports or args.output is not None:
        parser.error("report paths and -o/--output are only valid with evidence-summary")
    if args.mode != "packaging" and (args.dist_dir is not None or args.no_isolation):
        parser.error("--dist-dir and --no-isolation are only valid with packaging")
    root = RepositoryAssetStore.discover().root
    check = ProjectCheck(root, args.mode)
    if args.mode == "fast":
        check.fast()
    elif args.mode == "sim":
        check.sim()
    elif args.mode == "deep":
        check.deep()
    elif args.mode == "sdk-sim":
        check._inventory(args.inventory, "sdk-sim", confirm_real=False)
    elif args.mode == "hardware":
        check._inventory(args.inventory, "hardware", confirm_real=args.confirm_real)
    elif args.mode == "packaging":
        check.packaging(dist_dir=args.dist_dir, no_isolation=args.no_isolation)
    else:
        check.release(args.version)
    report = check.report()
    path = args.report
    if path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = root / "reports" / "project-check" / f"{stamp}_{args.mode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"project-check {args.mode}: {'PASS' if report['passed'] else 'FAIL'}")
    print(f"report: {path}")
    for result in check.results:
        print(f"  {result.status:10s} {result.name}{': ' + result.reason if result.reason else ''}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
