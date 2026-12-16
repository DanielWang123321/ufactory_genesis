# Contributing to ufactory-genesis

Thanks for your interest in contributing! This guide explains how to set up your development environment and contribute changes.

## Development Setup

```bash
# Clone the repository
git clone https://github.com/xArm-Developer/ufactory_genesis.git
cd ufactory_genesis

# Create a virtual environment (Python >= 3.12 required; 3.12–3.14 validated)
python -m venv .venv
source .venv/bin/activate

# Pre-install PyTorch >= 2.8 matching your platform (Python 3.14 >= 2.9; Apple Metal >= 2.12;
# for CUDA 12.x drivers < 580 use e.g. --index-url https://download.pytorch.org/whl/cu128)
pip install torch

# Recommended contributor install (reference Genesis baseline + test tools)
pip install -e ".[sim,dev]"

# For public-CI parity (no Genesis / no GPU):
#   pip install -e ".[dev]"
# Optional: Pinocchio for dynamics unit tests in the fast tier
pip install -e ".[dynamics,dev]"

# Optional: real robot / RL library APIs
pip install -e ".[real]"
pip install -e ".[sim,rl]"   # public Reach + Pick-and-Place RL examples + ufactory.training
```

The `[sim]` extra requires `genesis-world>=1.4.2` (no upper version cap) and does not declare `torch`; pre-install `torch>=2.8` for your platform first (Python 3.14 requires `>=2.9`, Apple Metal requires `>=2.12`, and older CUDA 12.x drivers `<580` should pick a `cu126`/`cu128` wheel; the lock file and local Python 3.14 validation use `torch==2.15.0`). The tracked lock file pins the **reference baseline** Genesis World 1.5.1 and Quadrants 1.5.0; `[rl]` requires `rsl-rl-lib>=5.4.2,<6` (lock file `5.4.2`), `stable-baselines3>=2.4,<3` (lock file `2.9.2`), and `gymnasium>=1.0,<2`, and `[real]` / `[dynamics]` pin `pin==4.0.0` and `coal==3.0.3`. Genesis 1.4.1 and older are unsupported. Versions >= 1.4.2 other than 1.5.1 run with one warning and are checked fail-fast against the required runtime capabilities and hooks. Genesis 1.4.5 and later require `trimesh>=5.0.0` and `zstandard`; GPU `precision="64"` is rejected by `ufactory.simulation.compat` on Genesis releases (1.4.5–1.5.0) carrying the SupportField azimuth index underflow and restored on 1.5.1+ (default simulations use `precision="32"`). Install PyTorch from https://pytorch.org/get-started/locally/ and Genesis from PyPI or https://genesis-world.readthedocs.io/.

The official repository is [xArm-Developer/ufactory_genesis](https://github.com/xArm-Developer/ufactory_genesis). The project is still 0.x, so entry points may be renamed or removed before 1.0.0. Genesis World 1.5.1 is the validated baseline — see [ROADMAP.md](ROADMAP.md).

The `tests/` suite is for **contributors and maintainers**, not end-user onboarding. Library users should start from `examples/` and the dynamics CLI entry points.

Local CPU quality reports (same class as public CI; not a substitute for sim/hardware evidence):

```bash
project-check fast
```

GitHub Actions invokes the same `project-check fast` command and uploads its JSON report.

## Running Tests

Use **`project-check`** as the single quality entry. Pytest markers remain orthogonal; do not treat raw `pytest -m "not hardware"` as the default pre-release check (it pulls in long `integration` / `slow` matrices that overlap `sdk-sim`).

| Tier | Command | When |
|------|---------|------|
| **fast** (default for PRs / daily) | `project-check fast` | Seconds to ~1 min; parallelized via `pytest-xdist` on CPU |
| **sim** (pre-release GPU) | `project-check sim` | Reuses clean same-commit `fast` (or runs `fast`) + `-m "gpu and not slow and not integration and not display and not hardware"`; minutes |
| **sdk-sim** | `project-check sdk-sim --inventory <yaml>` | Five-robot cabinet evidence |
| **hardware** | `project-check hardware --inventory <yaml> --confirm-real` | Real robot acceptance |
| **packaging** | `project-check packaging` | Build sdist/wheel, run `twine check --strict`, inspect archives, and clean-venv install smoke outside the source tree |
| **release** | `project-check release --version X.Y.Z` | Requires a clean worktree (`git.dirty == false`). Reuses or runs clean same-commit `fast` + `packaging`, verifies clean PASS evidence (`sim`, `sdk-sim`, `hardware`, `deep` — exact commit or earlier commit differing only in `EVIDENCE_CARRY_PATH_PREFIXES`), and runs lock `pip-audit` (`--no-deps`, parallel with snapshot) |
| **deep** (release evidence) | `project-check deep` | Heavy markers orthogonal to `fast`/`sim`: `(slow or integration or display) and not hardware`, including example-script smokes. Target ≤15–20 min |
| **evidence-summary** | `project-check evidence-summary <reports...> -o <out>` | Build a sanitized GitHub Release attachment from local reports |

```bash
# Daily / before push
project-check fast

# Pre-release GPU (excludes @pytest.mark.slow)
project-check sim

# Deep regression; release requires a clean worktree and clean PASS evidence (`fast` and `packaging` must match the release commit; `sim`/`sdk-sim`/`hardware`/`deep` may reuse an earlier commit when only `EVIDENCE_CARRY_PATH_PREFIXES` docs changed)
project-check deep
# equivalent: pytest -m "(slow or integration or display) and not hardware"

# Hardware via inventory (preferred) or ad-hoc marker
# project-check hardware --inventory path/to/hardware_inventory.yaml --confirm-real  (template: assets/configs/quality/hardware_inventory.example.yaml)
# The ad-hoc marker reads the robot model from the controller; add XARM_ROBOT=<xarm5|xarm6|xarm7|lite6|uf850>
# only when the controller model cannot be read.
#
# Read-only controller FK/IK checks only (no motor enable or controller setting writes):
XARM_IP=192.168.1.xx pytest -m hardware -k "test_fk_verify or test_ik_verify"

# WARNING — PHYSICAL ROBOT MOTION: the full `hardware` marker also runs `test_dynamics_verify_real`,
# which passes `--confirm-real` internally, physically moves the robot (bare flange required), and modifies
# controller gravity direction, TCP load, and torque report mode without restoring them on disconnect.
XARM_IP=192.168.1.xx pytest -m hardware
```

Every real-robot entry point (`dynamics-hardware-check`, `dynamics-sim-collision-check`, `observe-hold-current`, FK/IK verification, pick-place and packaging `sdk-sim`/`real`) compares the controller-reported model with `--robot` before sending any command and refuses a mismatch.

**Parallelism boundary:** `sdk-sim` / `hardware` inventory runs **one worker per `robot_key`** (commands within each robot run serially; the scheduler does not parse or deduplicate IP addresses, so maintainers must verify that distinct robot entries in the inventory point to distinct controller IPs). In-process `@gpu` multi-robot matrices stay **serial** on a single GPU (Genesis one owner per process; 8GB VRAM). Five-robot CLI smoke is **not** re-run in `deep`; use `sdk-sim`.

Online real-policy deployment, random-action real modes, and the `ufactory.deploy` package were removed in v0.2.7; see [SECURITY.md](SECURITY.md).

### Markers

| Marker | Meaning |
|--------|---------|
| `hardware` | Real UFACTORY robot + xArm SDK (`XARM_IP`); includes read-only FK/IK checks AND `test_dynamics_verify_real`, which passes `--confirm-real` internally and drives physical motion |
| `gpu` | In-process Genesis GPU simulation |
| `integration` | Subprocess smoke tests (`examples/` public entries); xArm6 representative + cheap `--print-config` |
| `display` | Visual subprocess dry-run (`DISPLAY` required) |
| `slow` | Extra multi-robot GPU samples for `deep` (e.g. five-robot packaging one cycle); excluded from `project-check sim` |

### Layout

Tests are grouped under `tests/` by `ufactory` module:

| Subdirectory | Module | Examples |
|--------------|--------|----------|
| `tests/robots/` | `ufactory.robots`, kinematics SN, assets | `test_robot_registry.py`, `test_asset_integrity.py` |
| `tests/config/` | `ufactory.config` | `test_runtime_config.py` |
| `tests/safety/` | `ufactory.safety` | `test_gate_failures.py`, `test_models.py` |
| `tests/kinematics/` | `ufactory.kinematics` | `test_pinocchio_pose_ik.py`, `test_strict_calibration.py` |
| `tests/dynamics/` | `ufactory.dynamics` | `test_dynamics_validation.py`, `test_dynamics_sim_regression.py` |
| `tests/hardware/` | `ufactory.hardware` | `test_xarm_control.py`, `test_real_robot_session.py`, `test_real_robot.py` (`hardware` marker) |
| `tests/trajectory/` | `ufactory.trajectory` | `test_trajectory_profile.py` |
| `tests/training/` | `ufactory.training` | `test_artifacts.py`, `test_public_rl_example.py`, `test_recipe.py`, `test_pick_place_e2e.py`, `test_runner.py` |
| `tests/visualization/` | `ufactory.visualization` | `test_pbr_scope.py` |
| `tests/manipulation/` | `ufactory.manipulation` | `test_commands.py`, `test_packaging_drop.py` |

- Unmarked files — unit / mock tests (fast tier). Artifact integrity and command-helper tests run without Torch; serializer and simulation tests require their owning optional dependencies.
- `tests/robots/test_representative_example_smoke.py` — xArm6 representative integration smoke (examples CLI)
- `tests/robots/test_example_wrapper_scripts.py` — runs the pick-place / packaging wrappers as scripts for every robot × gripper (`--print-config`) without the optional extras (fast tier)
- `tests/robots/test_baseline_snapshot.py` — byte-level baseline of every runtime configuration and composed URDF (`tests/robots/fixtures/baseline_snapshot.json`). Refactors keep it unchanged; for an intended change, regenerate with `UFACTORY_UPDATE_BASELINE=1 pytest tests/robots/test_baseline_snapshot.py` and review the diff
- `tests/quality/test_docs_consistency.py` — relative links and anchors, `NOTICE` asset paths, English/Chinese command parity, `ROADMAP.md` root exports
- `tests/dynamics/test_dynamics_*.py` — dynamics validation helpers and regressions

## Code Style

- Python >= 3.12 with `from __future__ import annotations`
- Use type hints on public functions
- Keep docstrings concise but informative
- Follow the existing patterns in the codebase

## Asset Policy

Do not commit RL policy weights or checkpoints to Git. Pretrained checkpoints are hosted on Hugging Face (`UFACTORY-Developer/ufactory_genesis_rl`); keep local and downloaded training artifacts under the Git-ignored `outputs/rl/` directory.

The public release contains final URDF, STL meshes, and GLB visual meshes needed by users and tests. Registered arm URDFs use selective convex-hull STL meshes under `meshes/<variant>/collision/<robot>_<link>_col_<nn>.stl` for link collision (not OBJ; public `collision/**/*.obj` is forbidden). Unused per-arm collision shells and Lite6 finger GLBs have been removed; historical assets remain available in Git. Raw/source GLBs, relocalize metrics, and vendor generation scripts are internal maintenance material and are ignored from the public source tree.

Arm + end-effector URDFs are not committed. `ufactory.robots.assembly` composes them at runtime from the arm URDF, the end-effector part URDF, and the mount table in `assets/urdf/assembly.yaml`, writing deterministic files to the per-user cache directory `~/.cache/ufactory_genesis/urdf/composed/` (`default_urdf_cache_dir("composed")`, honoring `UFACTORY_CACHE_DIR` / `XDG_CACHE_HOME` / `LOCALAPPDATA`, with resolved POSIX mesh paths and content-addressed names). Runtime configurations reference them as `urdf: "assembly:<end_effector>[:<visual>]"`. To support a new accessory or mount, add a part URDF and an `assembly.yaml` entry instead of a combined URDF.

Before release, run the fast tier plus the asset integrity tests. They verify every public URDF mesh reference resolves and prevent raw/source GLB intermediates from returning to the public file set.

## Packaging & Publishing

- Local verification (requires `build` and `twine`): `project-check packaging` builds the sdist and wheel, runs `twine check --strict`, inspects bundle contents (`py.typed`, licenses, size cap, and vendor CAD exclusions), and executes clean-venv installation smoke tests for both artifacts outside the repository root.
- PyPI / TestPyPI releases run through `.github/workflows/publish.yml` using GitHub Actions OIDC Trusted Publishing (`workflow_dispatch` targets `testpypi` or `pypi`; published GitHub Releases `vX.Y.Z` verify tag/version parity and publish to PyPI).

## Project Structure

| Directory | Purpose |
|-----------|---------|
| `ufactory/config/` | Versioned runtime YAML loading, validation, and hashes |
| `ufactory/safety/` | SafetyGate, ApprovedProgram, collision/timing ports |
| `ufactory/cli/` | Console entry points (`ufactory-pick-place`, packaging) |
| `ufactory/quality/` | Local `project-check` reports and sanitized release-evidence summaries |
| `ufactory/robots/` | Robot registry, asset paths, and runtime profiles |
| `ufactory/kinematics/` | Calibration and Genesis FK/IK validation helpers |
| `ufactory/dynamics/` | Dynamics simulation, validation, reports, and CLIs |
| `ufactory/hardware/` | xArm SDK/session helpers and hold-current observation |
| `ufactory/grippers/` | Gripper command conversions and controllers |
| `ufactory/trajectory/`, `ufactory/manipulation/` | Trajectory planning/preflight/execution and reusable task helpers |
| `ufactory/simulation/` | Shared Genesis runtime ownership |
| `ufactory/training/` | RL configuration, shared runners/caches, action scaling, and safe checkpoint artifacts |
| `ufactory/visualization/` | GLB/PBR visualization helpers |
| `assets/urdf/` | Robot and gripper URDFs + mesh files |
| `assets/configs/runtime/` | Versioned robot/task/safety/motion YAML |
| `examples/` | Task-oriented visualization, kinematics, and simulation (`pick_place`, `packaging`) entries |
| `examples/rl/` | Reach and Pick-and-Place PPO training, evaluation, visualization, and recipes (validated on Linux/NVIDIA; `--backend cpu` supported) |
| `tests/` | Contributor pytest suite (not required for library use) |

## Pull Request Process

1. Fork the repository and create a feature branch
2. Make your changes, following the code style
3. Run the **fast** tier to verify no regressions (must match public CI markers):
   `pytest -m "not slow and not hardware and not gpu and not integration and not display"`
   or simply `project-check fast` when `[sim,dev]` (or at least `[dev]`) is installed
4. Update documentation if needed
5. Submit a PR with a clear description of the change

## Questions?

Open an issue on GitHub.
