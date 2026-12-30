# Roadmap

## 0.4.x (current — xArm-Developer/ufactory_genesis)

The official repository is [xArm-Developer/ufactory_genesis](https://github.com/xArm-Developer/ufactory_genesis). This project is still 0.x. Entry points may be renamed or removed before 1.0.0. Genesis World 1.7.0 is the validated reference baseline. 1.5.1 is the minimum with no upper version cap; other versions >= 1.5.1 still run and emit one warning. This repository does not promise that today's interfaces keep working on later Genesis versions, or that contact numbers on older releases match 1.7.0.

### Current entry points

Current commands, example directories and `ufactory` root exports are listed below. Later 0.x releases may rename or remove them. `ufactory.cameras`, `ufactory.simulation.cameras`, `ufactory.hardware.cameras`, `ufactory.kinematics.orientation`, `ufactory.training`, `ufactory.quality`, and modules left off the list can change without a deprecation window.

- Commands: `ufactory-pick-place`, `ufactory-packaging-showcase`, `ufactory-ft-sensor-check`, `ufactory-gen-kinematics-params`, `dynamics-sim-check`, `dynamics-sim-collision-check`, `dynamics-hardware-check`, `dynamics-report-compare`. `project-check` and `observe-hold-current` are maintainer tools.
- Examples: `examples/visualization`, `examples/kinematics`, `examples/simulation/pick_place`, `examples/simulation/packaging`, including the `runtime.example.yaml` files beside the pick-place and packaging entries. See the [examples guide](examples/README.md) for usage. RL and Sim2Real examples (`reach`, `pick_place`, `sim2real_pick_place`) moved to [ufactory_genesis_examples](https://github.com/DanielWang123321/ufactory_genesis_examples).
- Library exports from `ufactory` (`ufactory.__all__`): `PROJECT_ROOT`, `ROBOT_PROFILES`, `RobotModelSpec`, `ArmController`, `AssetLayoutError`, `PackageAssetLocator`, `compose_robot_urdf`, `RepositoryAssetLocator`, `discover_asset_locator`, `get_robot_profile`, `robot_assets`, `robot_cli_choices`, `robot_urdf`, `robot_visual_glb_urdf`, `supported_end_effectors`.
- Compatibility note: `PROJECT_ROOT` resolves to the active asset root in both source checkouts and installed wheels (`ufactory/_bundled`) and is retained as a compatibility alias; prefer `discover_asset_locator()` for new code.

## Out of scope for public CI

Public CI covers the **fast** CPU check (Python 3.12–3.14) and the **packaging** build/clean-venv check (Python 3.13). Full GPU matrices and real-robot acceptance stay on maintainer machines (`project-check sim` / `sdk-sim` / `hardware` / `deep`); sanitized evidence summaries may attach to GitHub Releases.
