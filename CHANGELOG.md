# Changelog

All notable changes to ufactory-genesis will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking (Extract Bio Gripper G2 Microplate Simulation to `ufactory_genesis_examples`):** Moved the SBS 96-well microplate workstation simulation (`ufactory/simulation/bio_g2_{microplate,workstation,collision}.py`, `ufactory/trajectory/bio_g2_{frames,replay}.py`, `assets/urdf/objects/microplate/`, microplate tests, and `NOTICE` BSD-3-Clause entry) to `ufactory_genesis_examples` (`examples/simulation/bio_g2_microplate/`). Removed `microplate_sbs_96_well_urdf()` (`ufactory/robots/paths.py`), the `bio_g2_microplate` dispatch in `ufactory/trajectory/sim_executor.py`, and `_run_bio_sim` / `--speed-mm-s` / `--transport-speed-mm-s` from `ufactory-pick-place` (`ufactory/cli/pick_place.py`). Removed `"sim"` from `_BIO_G2_CAPABILITY.supported_modes` and `default_sim_executor="servo_cartesian"` (`ufactory/robots/capabilities.py`), so `ufactory-pick-place --gripper bio_gripper_g2 --mode sim` now exits with code 2 pointing to `ufactory_genesis_examples`, while `dry-run` / `sdk-sim` / `real` (xArm6 validated), `view_robot`/`view_tool --gripper-demo`, and core Bio G2 model/controller/adapter modules remain in this repository. Slimmed `ufactory/simulation/bio_g2_adapter.py` by moving `DOWN_QUAT_WXYZ`, `origin_transform`, `collision_gripping_planes`, `signed_plate_gaps_mm`, and `base_link_xyz_to_grasp_xyz` into `ufactory_genesis_examples` and removing dead `grasp_xyz_to_base_link_xyz` and duplicate `*_PICK_PLACE_MIMIC_SOL_PARAMS` constants.
- **Breaking (Terminology Cleanup — Remove `showcase` Naming in Favor of `packaging`):** Renamed console entry point `ufactory-packaging-showcase` → `ufactory-packaging` (`pyproject.toml`, `ufactory/cli/packaging.py`, `ufactory/quality/packaging.py`), task name `"packaging_showcase"` → `"packaging"`, YAML configs `assets/configs/tasks/packaging_showcase.yaml` → `packaging.yaml` and `assets/configs/tasks/robots/lite6_packaging_showcase.yaml` → `lite6_packaging.yaml` (with `assets/asset_index.json`), `ShowcaseRobotCtx` / `init_showcase_robot()` → `PackagingRobotCtx` / `init_packaging_robot()` (`ufactory/manipulation/packaging/simulation.py`), `tests/trajectory/test_packaging_showcase.py` → `test_packaging.py`, and bilingual documentation headings (`Packaging Showcase Simulation` / `装箱展示仿真` → `Packaging Simulation` / `装箱仿真`).
- **Breaking (Terminology Cleanup & Module Consolidation — Replace `recipe` / `artifact` with `train_config` / `checkpoint` / `run_config`):** Merged `ufactory/training/recipe.py` into `ufactory/training/train_config.py` (`load_training_recipe` → `load_train_config`, raising `ValueError` instead of depending on `checkpoint.py`; `recipe_path` → `config_path`, `_normalize_sb3_algorithm_for_recipe` → `_normalize_sb3_algorithm`). Renamed `ufactory/training/artifacts.py` → `checkpoint.py`, `tests/training/test_artifacts.py` → `test_checkpoint.py`, `tests/training/test_recipe.py` → `test_train_config.py`, `ArtifactError` → `CheckpointError`, `write_training_config` / `load_training_config` → `write_run_config` / `load_run_config` (disk filename remains `config.yaml` with legacy `schema_version` / `*_sha256` / `executor_action_contract` read compatibility preserved), `validate_checkpoint_artifacts` → `validate_checkpoint`, `ArtifactOnPolicyRunner` → `CheckpointOnPolicyRunner`, `ArtifactCheckpointCallback` → `Sb3CheckpointCallback`, `save_trajectory_artifacts` → `save_trajectory_files`, and `audit_collisions(..., joint_artifact=...)` → `joint_trajectory` (preserving packaging `find_built_artifacts`, CI `upload/download-artifact`, and physical/visual/CAD artifact comments).
- **Breaking (Terminology Cleanup — Replace `shadow` with `PlannedTrajectory` and `max_tracking_*`):** Renamed `ShadowTimeline` (`ufactory.safety`) → `PlannedTrajectory` (and internal `_Timeline` / `_build_timeline()` → `_SampledTrajectory` / `_sample_trajectory()`, keeping `SafetyCheckItem.name == "timeline"`), merged `SafetyChecker.shadow_timeline()` and `shadow_joint_stream()` into the single method `planned_trajectory()` (removing `_extract_shadow` / `getattr` duck-typing fallback in `ufactory/manipulation/task_runner.py`), renamed `validate_sdk_simulation(..., shadow_joint_stream_rad=...)` → `planned_joint_stream_rad` (updating failure strings from `firmware/shadow` to `firmware/planned`), and renamed `SafetyLimits` / `assets/configs/safety/default.yaml` keys `max_shadow_joint_error_rad` / `max_shadow_ee_error_m` → `max_tracking_joint_error_rad` / `max_tracking_ee_error_m` (preserving rendering `shadow textures`, Genesis `force_skip_shadows`, Pyglet `shadow_window`, and Python package-shadowing comments).
- **Breaking (Terminology Cleanup & Config Flattening — Replace `runtime` / `profile` / `canonical` / `contract`):** Flattened `assets/configs/runtime/*` to `assets/configs/*` (updating `assets/asset_index.json`, robot URDF READMEs, and `examples/simulation/{pick_place,packaging}/runtime.example.yaml` → `config.example.yaml`; `test_docs_consistency.py` now stops link checks before released `CHANGELOG.md` sections so historical entries stay immutable). Renamed `ufactory.config` structs/loaders (`ResolvedRuntimeConfig` → `RobotConfig`, `load_runtime_config` → `load_robot_config`, `replace_runtime_config` → `replace_robot_config`, `resolve_runtime_config_sources` → `resolve_robot_config_sources`, `runtime_config_dict` → `robot_config_dict`, `dump_runtime_config` → `dump_robot_config`, `ArmControlProfile` → `ArmControlConfig`, `GripperProfile` → `GripperConfig`, `TaskProfile` → `TaskConfig`, `CarrierProfile` → `CarrierConfig`, `load_gripper_profile_defaults` → `load_gripper_defaults`, `VacuumProfileAdapter` → `VacuumAdapter`), `ufactory/robots/runtime.py` → `params.py` (`RobotRuntimeProfile` → `RobotParams`, `get_robot_runtime_profile` → `get_robot_params`, `JointServoDrive.from_runtime_profile` → `from_robot_params`, deleting unused duplicate `robots::TaskProfile`), and `ufactory/robots/registry.py` (`ROBOT_PROFILES` → `ROBOT_MODELS`, `get_robot_profile` → `get_robot_model`, `get_profile_key_for_robot_name` → `resolve_robot_key`). Renamed `arm.dynamics_profile` / `arm.dynamics.profiles` / `--dynamics-profile` → `dynamics_mode` / `modes` / `--dynamics-mode` (`DYNAMICS_MODE_*`, `VALID_DYNAMICS_MODES`, `ArmDynamicsSpec.mode`, `apply_dynamics_calibration(..., mode_name=...)`), `*_PHYSICS_PROFILE` / `physics_profile` → `*_PHYSICS_MODEL` / `physics_model` (`model_name` in linkage physics helpers and `bio_g2_model.py`), `ufactory/training/runtime.py` → `env_setup.py` (`setup_training_env`, `check_rsl_rl_installed`, `check_sb3_installed`), `SafetyChecker.runtime_monitor` → `check_tracking_step`, and `Camera.get_calibration_profile` → `get_calibration` (preserving `GenesisRuntimeManager`, `ufactory/trajectory/profile.py`, camera SDK `stream_profile`, and `RuntimeError`). Replaced `canonical` / `contract` names (`_config_to_dict`, `registered_end_effectors`, `END_EFFECTOR_NAMES`, `short_robot_name`, `TrajectoryPlannerConfig.resolved_robot_key` / `resolved_config`, `normalized_urdf_bytes`, `genesis_pinhole_intrinsics` / `use_pinhole_intrinsics`, `compute_rectify_maps`, `extract_env_params`, `CheckpointMeta.action_mode` / `expected_action_mode` / `expected_env` / `env_keys` with legacy `"executor_action_contract"` read fallback in `load_checkpoint_meta()`, `_validate_execution_commands`, and `test_asymmetric_obs.py`). Also cleaned dict `payload` → `data` / `summary` in `config/loader.py`, `task_runner.py`, and `bio_g2_model.py`.
- **Breaking (Terminology Cleanup & DI Slimming — Replace `workflow` / `request` / `hooks` / `session`):** Renamed `ufactory/manipulation/workflow.py` → `ufactory/manipulation/task_runner.py`, `run_manipulation_workflow` → `run_manipulation_task`, `ManipulationWorkflowRequest` → `TaskOptions`, `ManipulationWorkflowHooks` → `TaskCallbacks` (slimmed from 29 dependency-injected callables to the 4 task-specific callbacks `build_backends`, `compile_program`, `home_xyz_m`, and `start_mirror`; removed `inspect.signature` `_accepts_kwarg` reflection and redundant CLI pass-through imports/wiring in `pick_place.py` and `packaging.py`), and `RealMirrorSession` → `RealMirrorViewer` (`_PickPlaceMirrorViewer` / `_PackagingMirrorViewer`). Renamed `ufactory/hardware/session.py` → `ufactory/hardware/connection.py`, `RealRobotSession` → `RobotConnection`, and `read_session_q_for_path` → `read_joint_positions_for_path` (plus `make_run_config(..., conn=...)` and `test_robot_connection.py` / `test_task_runner.py` / `test_manipulation_cli_runner.py`). Renamed same-origin extensions: `MirrorConfigRequest` → `MirrorConfigSpec` (`config_spec`), `validate_kinematics_calibration_request` → `validate_kinematics_calibration`, `XArmFTSensor.{admittance,force_control}_session` → `{admittance,force_control}_mode`, `genesis_robot_session` → `genesis_robot_context`, `_run_{standalone,glb}_viewer_in_session` → `_run_{standalone,glb}_viewer_scene`, and `capture_hook` → `on_capture` (preserving Genesis `Viewer._render(..., request=None)`, `require_*_hooks` compatibility checks, `ROBOTIQ_OBJ_AT_REQUESTED` / `requested_speed_*`, `.github/workflows/*`, and `start_new_session`).
- **Breaking (Terminology Cleanup — Rename `ArmTransport`/`XArmTransport` to `ArmDriver`/`XArmDriver`):** Renamed `ArmTransport` (`ufactory.safety`) → `ArmDriver`, `XArmTransport` (`ufactory.hardware`) → `XArmDriver`, module `ufactory/hardware/transport.py` → `ufactory/hardware/arm_driver.py` (`tests/hardware/test_xarm_driver.py`), `execute_real(..., *, driver=...)` / `stop_with_fault_report(driver, ...)`, and `ManipulationWorkflowHooks.driver_factory` (superseded by direct `XArmDriver` call in `ufactory/manipulation/task_runner.py`; preserving physical object-carry `transport_speed_mm_s` / `--transport-speed-mm-s` / `TRANSPORT_PHASE_NAMES` / `transport_passed` and control-theory `command transport delay`).
- **Breaking (SHA-256 Reduction & Terminology Cleanup — Remove Compliance/Audit Naming & Unused Hashes):** Removed `project-check` `release` / `evidence-summary` / docs-only carry whitelist / `pip-audit`, `ufactory/quality/evidence_summary.py`, the 41-file `sha256` table from `assets/asset_index.json`, `assets/urdf/objects/microplate/checksums.json`, and baseline snapshot/public-layout lock tests (`tests/robots/test_baseline_snapshot.py`, `fixtures/baseline_snapshot.json`, `test_public_api_layout.py`). Renamed `SafetyPolicy` → `SafetyLimits` (removing empty `CollisionExemption` and `exemptions: []`), `SafetyViolation` / `ViolationType` → `SafetyFailure` / `SafetyFailureKind` (`.failures`, `print_failure_summary`), `PdHoldGateDecision` / `evaluate_pd_hold_gate` → `PdHoldCheckResult` / `evaluate_pd_hold_check`, `SafetyGate` → `SafetyChecker` (`prepare_real` / `prepare_sim`), `ApprovedProgram` → `CheckedProgram` (dropping `_ISSUER`, `issue_approved_program`, and hash bindings), `SdkSimulationEvidence` → `SdkSimReport` (`load_sdk_sim_report`, `sdk_report_path`), `ConsecutiveFrameGate` / `GripForceGate` / `ReleaseGate` → `*Confirmer`, `model_and_hashes` → `resolve_model_urdf`, `runtime_config_dict(..., include_provenance=...)` → `include_sources`, and `write_run_provenance` → `write_run_metadata` (writing `run_metadata.json` with paths and package/Git metadata only). Removed `ResolvedRuntimeConfig.sha256`, `config_sha256()`, `{Kinematics,Dynamics,Camera}Calibration.sha256`, `expected_runtime_config_sha256`, and `*_sha256` fields from `DynamicsRunConfig`, `TrajectoryCheckReport`, `SdkSimReport`, `CheckpointMeta`, training `config.yaml`, and `write_checkpoint_index` (loaders ignore legacy `*_sha256` keys and accept `schema_version` as `format_version` for backward compatibility; internal 12-char URDF cache filename digests remain in `assembly.py` and `calibration.py`). Updated `SECURITY.md`, `CONTRIBUTING.md`, `README*.md`, and `examples/README*.md` in lockstep.
- **Breaking (Terminology Cleanup — Replace `manifest` + `store` with `AssetLocator` / `asset_index.json` / `CheckpointMeta`):** Renamed `AssetStore`, `RepositoryAssetStore`, `PackageAssetStore`, and `discover_asset_store()` (`ufactory` and `ufactory.config`) to `AssetLocator`, `RepositoryAssetLocator`, `PackageAssetLocator`, and `discover_asset_locator()`, unifying asset-locator parameters across `ufactory.config.loader`, `ufactory.robots.assembly`, `ufactory.control`, `ufactory.manipulation`, `ufactory.trajectory`, and `ufactory.quality` on `asset_locator` / `locator`. Renamed `assets/manifest.json` → `assets/asset_index.json` (key `"manifest_version"` → `"index_version"`, `AssetLocator.validate_index()`), `assets/urdf/objects/microplate/manifest.json` → `checksums.json`, and calibrated URDF cache sidecars `<calibrated>.urdf.manifest.json` → `<calibrated>.urdf.meta.json`. Renamed `CheckpointManifest`, `write_checkpoint_manifest()`, `load_checkpoint_manifest()`, and sidecar suffix `*.checkpoint_manifest.json` (`ufactory.training`) to `CheckpointMeta`, `write_checkpoint_meta()`, `load_checkpoint_meta()`, and `*.checkpoint_meta.json` (with `"meta_file"` in `write_checkpoint_index` output), and updated `ufactory_genesis_examples` (`reach`, `pick_place`, and `sim2real_pick_place` `*.checkpoint_meta.json` / `capture_meta.json`), tests, and bilingual docs in lockstep (preserving Python `setuptools` `MANIFEST.in`).
- **Breaking (Terminology Cleanup — Replace `inventory` with `devices` / `checkpoint_index`):** Renamed `assets/configs/quality/hardware_inventory.example.yaml` → `assets/configs/quality/hardware_devices.example.yaml`, `project-check {sdk-sim,hardware} --inventory <yaml>` → `--devices <yaml>` (with check names `{mode}-devices` and `{mode}-device-conflict` in `ufactory.quality.project_check`), and `ufactory.training.write_artifact_inventory` → `write_checkpoint_index` (updated `CONTRIBUTING.md`, `SECURITY.md`, tests, and `ufactory_genesis_examples` training scripts in lockstep).
- **Breaking (Terminology Cleanup — Replace configuration `overlay` / `overlay_yaml` with `override` / `config_yaml`):** Renamed `EndEffectorCapability.overlay_yaml` (`ufactory.robots`) to `config_yaml` across all seven end-effector capability entries and `ufactory.config.loader`, unified configuration-merging terminology across `ufactory.config.loader` (`_merge_strict`, `resolve_runtime_config_sources`, and `reach` gripper rejection error text), `ufactory.simulation.runtime`, `ufactory.trajectory.scene`, `NOTICE`, `examples/` guides and `runtime.example.yaml` comments, tests, and `ufactory_genesis_examples` on `override` / `configuration override`, and reworded `reproject_sim_to_real()`'s docstring (`config.sha256`, `assets/manifest.json`, and `baseline_snapshot.json` unchanged).
- **Breaking (Terminology Cleanup — Replace `preflight` / vague `预检` with `trajectory_check` / concrete check terms):** Renamed `ufactory/trajectory/preflight.py` → `ufactory/trajectory/trajectory_check.py`, `ufactory.trajectory.preflight_program` → `check_trajectory`, `SafetyGate.preflight` → `SafetyGate.check_trajectory`, `PreflightReport` → `TrajectoryCheckReport`, `PreflightCheck` → `SafetyCheckItem`, `CartesianPreflightResult` → `CartesianCheckResult`, `BioG2SimContext.preflight_sha256` / summary `"preflight_program_sha256"` → `checked_program_sha256` / `"checked_program_sha256"`, `run_pick_place_cycle(..., preflight_report_path=...)` → `check_report_path`, and `ManipulationWorkflowHooks` / `ufactory.manipulation.commands` printers (`print_trajectory_check_start`, `print_trajectory_check_complete`, `print_violation_summary`). Updated CLI terminal status lines (`[trajectory-check] ...`, `trajectory_check=PASS|FAIL`, `preposition_check=PASS|FAIL`), `--report` JSON key `report["preposition"]["trajectory_check"]`, `SafetyViolation.stage = "trajectory_check"`, bilingual capability table headers (`Sim & trajectory check` / `仿真与轨迹检查`), bilingual documentation (replacing vague Chinese `预检` with concrete `轨迹检查` / `碰撞检查` / `路径检查` / `净距检查` / `身份校验`), two runtime YAML comments + `assets/manifest.json` (`config.sha256` and `baseline_snapshot.json` unchanged), and `ufactory_genesis_examples` (`SegmentCheckResult`, `TrialPlan.segment_checks`, `check_full_stroke_cb`).
- **Breaking (Terminology Cleanup — Replace `ingress` with `preposition`):** Unified real-robot start-approach terminology on `preposition` across `ufactory.manipulation` (`IngressPlan` → `PrepositionPlan`, `plan_ingress_program` → `plan_preposition_program`, `ManipulationWorkflowHooks.plan_preposition_program`, `ensure_program_start` / `ensure_cartesian_program_start` `ingress_plan` → `preposition_plan`, `Program.metadata["task"]` `"ingress_preposition"` → `"preposition"`, `--report` JSON section `"ingress"` → `"preposition"`, and terminal status lines `preposition_program_sha256` / `preposition_preflight`) and hardware pre-motion path checks in `dynamics-hardware-check` / `observe-hold-current` (`path_checks[*]["phase"]` `"ingress"` → `"preposition"`).
- **Breaking (Terminology Cleanup — Replace `schema`/`schema_version` with `format_version`/`report_version`):** Renamed version keys and public fields across runtime YAML configs, `assets/urdf/assembly.yaml`, `assets/manifest.json`, `assets/configs/quality/hardware_inventory.example.yaml`, calibration/manifest files, `ResolvedRuntimeConfig`, `SafetyPolicy`, `KinematicsCalibration`, `CameraCalibration`, `PreflightReport`, `SdkSimulationEvidence`, `CheckpointManifest`, training recipes/configs/VecNormalize stats, and quality reports from `schema_version` to `format_version` (and `SDK_SIMULATION_EVIDENCE_SCHEMA_VERSION` → `SDK_SIMULATION_EVIDENCE_VERSION`). Renamed dynamics report export `REPORT_SCHEMA_VERSION` → `REPORT_VERSION` and bumped from `"5"` to `"6"` with CSV header / JSONL sample key `report_version` (and internal `_report_version`), removing the legacy CSV `schema_version` header fallback from `read_report_records()` (historical JSONL reports continue to parse via `run_config.version`). Refreshed `assets/manifest.json` (26 YAML SHA-256 entries; URDF/GLB hashes unchanged) and `tests/robots/fixtures/baseline_snapshot.json` (config hashes only; URDF hashes unchanged), updated `ufactory_genesis_examples` in lockstep, and updated `schema` wording in errors/docs/comments to `format`/`configuration` (preserving third-party `"$schema"` in `SBS_96_well_plate.json` and historical changelog entries).
- **Breaking (Single 6D TCP Height Source & Full `ResolvedRuntimeConfig` Consumption in Scene):** Removed the three legacy Z-decomposition fields (`tool_tip_offset_z_m`, `finger_pad_below_center_m`, `finger_close_descent_m`) from all seven `assets/configs/runtime/grippers/*.yaml` profiles, `GripperProfile`, `PackagingLayout`, and `ufactory/trajectory/scene.py`, unifying grasp pose/height resolution across `pick-place`, `scene.py`, and `packaging` around `ToolTcpSpec.grasp_flange_xyz()` (`resolve_tool_tcp_spec(config)`). Refactored `ufactory/trajectory/scene.py` (`_robot_defaults`, `dry_heights`, `build_scene`) to consume every geometry, TCP, clearance, collision-exclusion, simulation, and F/T-sensor setting directly from a passed `ResolvedRuntimeConfig` without reloading YAML defaults (preventing F/T tool-lift double-counting and removing hardcoded `0.084` G2 open gaps in `scene.py` and `packaging/simulation.py`), extended `resolve_gripper_control_params()` to cover 0-DOF end effectors (`vacuum_gripper`, `lite6_vacuum_gripper`), populated `tcp_offset_flange_m` in `packaging` `trajectory_context()`, simplified `ufactory/cli/pick_place.py` `_build_ik_scene()`, and refreshed `assets/manifest.json` and `tests/robots/fixtures/baseline_snapshot.json` (runtime config hashes only; default grasp heights and URDF hashes unchanged).
- **Breaking (Single YAML Source of Truth for Default Control Parameters):** Consolidated default arm and gripper control/stroke parameters under `assets/configs/runtime/` by adding `assets/configs/runtime/grippers/{gripper_g2,lite6_gripper,lite6_vacuum_gripper}.yaml`, removing duplicated inline `gripper` blocks from `assets/configs/runtime/robots/*.yaml`, unifying Gripper G2 `kp` to `40.0` (matching calibrated G2 servo physics), and updating `assets/manifest.json` and G2 entries in `tests/robots/fixtures/baseline_snapshot.json`. Added cached lazy YAML loaders `load_arm_control_defaults()` and `load_gripper_profile_defaults()` (`ufactory.config`), removed `GripperControlSpec` / `EndEffectorCapability.control` (`ufactory.robots.capabilities`), removed hardcoded `XARM6_KP`/`LITE6_KP` and `*_GRIPPER_PARAMS` module constants (`ufactory.robots.runtime`, replaced by `get_gripper_control_params()`), removed duplicate PD/stroke constants across `ufactory/grippers/*.py` and `ufactory/simulation/{g2,robotiq,bio_g2}_model.py`, and forwarded configured `kp`/`kv` into calibrated G2/Robotiq drives.
- **Breaking (`xarm-python-sdk>=1.18.20` Minimum Floor):** Raised the `[real]` optional dependency floor to `xarm-python-sdk>=1.18.20` (and updated `uv.lock` from `1.18.4` to `1.18.20`), removing the `<1.18.15` controller error 1–17 `tcp_offset` freeze workaround and runtime SDK version-gating logic (`ufactory.kinematics.ensure_tcp_offset_reported`, `ufactory.kinematics.tcp_offset.tcp_offset_unreported_error`, and the `sdk_version` keyword arguments on `read_tcp_offset` and `controller_tool_z_issues`).
- **Breaking (Strict `reach` Rejection of Gripper Config):** `load_runtime_config(..., task="reach")` now excludes all `grippers/*.yaml` sources and raises `ConfigError` when a user YAML includes a `gripper` section or `overrides` contains `gripper` / `gripper.*` keys (previously accepted and silently ignored).
- **Breaking (Single-Source Demo Bounds & Lazy `G2LinkageGeometry` Defaults):** Removed hardcoded `min_position_mm`, `max_position_mm`, and `default_position_mm` fields from `DemoTuningSpec` (`ufactory.robots.capabilities`); `ufactory.visualization.demo_settings` now resolves interactive demo jaw bounds lazily from `assets/configs/runtime/grippers/*.yaml` while keeping `ufactory.robots` decoupled from `ufactory.config`. Updated `G2LinkageGeometry` (`ufactory.grippers.g2`) to load default `drive_lower_rad`/`drive_upper_rad` lazily from `gripper_g2.yaml` via `default_factory` (preserving 7-positional-argument construction), added cached `g2_linkage_geometry()` with PEP 562 lazy `G2_LINKAGE_GEOMETRY` compatibility, and updated `G2Controller.reset()` to default `position_mm=None` (`self.open_gap_mm`).
- **Breaking (Removed No-Op Dynamics Stress Option):** Removed the `dynamics-hardware-check` `--include-stress` flag, the unused `stress_configs_for_robot()` loader, `DynamicsValidationParams.stress_configs`, and the `include_stress` arguments of `dynamics_default_configs()`, `dynamics_pose_tuples()`, and `xarm6_default_dynamics_configs()`; `load_dynamics_pose_lists()` now returns only the default pose list. No robot YAML defines stress poses, so default pose expansion, validation, reports, and command behavior are unchanged.

### Fixed

- Fixed `OrbbecCamera` (`ufactory.hardware.cameras`) real-hardware frame capture by enabling `OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE` and `enable_frame_sync()`, adding bounded partial-frameset retry in `read_frame()` and `as_frame_set()` fallback on `AlignFilter.process()`, adding non-blocking `flush_frames()` FIFO queue draining (alongside `RealSenseCamera.flush_frames()`), exposing optional `ae_reference` (`OB_PROP_DEVICE_AE_REFERENCE_INT`, default `1`), suppressing default `./Log/OrbbecSDK.log.txt` creation in the working directory, and adding Gemini 305's official `1280×720` RGB-D entry to `ufactory.cameras.specs`.
- Fixed `load_arm_dynamics_spec()` (`ufactory.config.loader`) so its default (`asset_store=None`) cached path no longer swallows corrupted robot YAML, invalid dynamics parameter errors (`ConfigError`/`KeyError`/`ValueError`), or missing asset root (`AssetLayoutError`) via `except Exception: return None`, matching the explicit `asset_store` path while retaining `@lru_cache` speed.
- Deduplicated URDF resolution by delegating `ufactory.robots.paths.robot_urdf()` to `ufactory.robots.assembly.resolve_robot_urdf()` and checking `_static_urdf_visual_mode()` consistently before static-file lookup when `ft_sensor` is set.
- Aligned `README.md` / `README_zh.md` (PyTorch CUDA/CPU indices live in `examples/README*.md`, full dependencies/extras in `pyproject.toml`), `ROADMAP.md` / `CONTRIBUTING.md` (public CI runs both `fast` and `packaging`), and MoveL IK docstrings in `ufactory/trajectory/{ik,segments,sim_executor}.py` (`ArmController` first, Genesis link6 IK fallback only when `arm_controller` is absent).
- Aligned `LITE6_KV` (`ufactory/robots/runtime.py`) and `_LITE6_GRIPPER_CAPABILITY` (`ufactory/robots/capabilities.py`) with `assets/configs/runtime/robots/lite6.yaml` (`arm.kv` wrist `[4.0, 8.0, 4.0]`, gripper `kp=700.0`, `kv=20.0`, `force=±3.0 N`), threaded `runtime_config` through `build_scene()` / `_build_ik_scene()` and `trajectory_context()` via `resolve_gripper_control_params()` so `pick-place` and `packaging` share identical control parameters and honor `--config` gain overrides, and added cross-source control-parameter parity tests.
- Wired `--calibration` through `ufactory-packaging-showcase --mode sim` (`ufactory/cli/packaging.py`, `ufactory/manipulation/commands.py`, `ufactory/manipulation/packaging/{scene,simulation}.py`) instead of silently ignoring it: extracted `resolve_packaging_base_urdf()` to preserve GLB visuals (including Lite6), added `nominal_calibration_sha256()` and `base_urdf` support to `model_and_hashes()` to share fail-fast calibration loading and URDF patching before initializing Genesis, thread `kinematics_yaml_path` and real `calibration_sha256` (with `NOMINAL:<robot_key>` fallback replacing `"0" * 64`) into `TrajSceneContext` and `SafetyGate`, updated bilingual packaging docs, and added CPU calibration wiring tests.

## [0.4.1] — 2026-12-25

### Added

- Pure-CPU camera optical model and alignment package `ufactory.cameras` (`specs`, `intrinsics`, `extrinsics`, `alignment`): authoritative multi-stream specifications for `d435` (incl. `d435i`), `d405`, `gemini_305`, and `zed_x_nano`; OpenCV ↔ OpenGL `0.5 px` principal-point mapping; pure-NumPy projection/deprojection covering `pinhole`, 4/5/8-coeff rational `brown_conrady`, RealSense `inverse_brown_conrady`, and `kannala_brandt`; canonical `cv2.remap` LUT rectification (bilinear RGB, `INTER_NEAREST` depth); stereo `MinZ` / left-edge blind-zone masking; stdlib XML fixed-joint URDF chain traversal (no Pinocchio/MuJoCo dependency); schema-v1 `CameraCalibration` YAML I/O with direct import support for `camera_tool` `eye_in_hand*.yaml`; and alignment metrics/overlay visualization helpers. Registered as rank-3 clean/acyclic layer in `tests/quality/test_layering_rules.py`.
- Lazy-exported Genesis wrist-camera adapter `ufactory.simulation.cameras` (`WristCameraMount`, `resolve_wrist_camera_mount`, `attach_wrist_camera`, `bind_wrist_camera`, `sync_wrist_camera`, `create_wrist_rasterizer_sensor_options`, `create_wrist_depth_sensor_options` with housing-clearing `ray_start_offset_m`, `read_wrist_depth_m`, `apply_stereo_depth_model`).
- Lazy-SDK real camera hardware adapter `ufactory.hardware.cameras` (`RealCameraFrame`, `RealSenseCamera`, `OrbbecCamera`, `ZedCamera`, `rs_extrinsics_to_matrix` with column-major rotation handling, `rs_intrinsics_to_model`). Note: `d435` is validated end-to-end on real hardware in `0.4.1`; `d405`, `gemini_305`, and `zed_x_nano` are validated via simulation and offline SDK unit tests, with live hardware verification scheduled for `0.4.2`.
- Generic Sim2Real / RL primitives upstreamed from `sim2real_pick_place`: G2 status/quantization and `pad_tip_z_m` linkage geometry (`ufactory.grippers.g2`), automatic `reset_viewer_aspect_ratio` in `start_deferred_viewer` (`ufactory.visualization.viewer`), task-agnostic Cartesian segment/corner preflight (`ufactory.safety.cartesian`, with multi-drive `gripper_drives` support), Actor-only / zero-privileged-leakage contract helpers (`ufactory.training.asymmetric`), and lazy-exported `robot_base_link` (`ufactory.simulation.contact_sensors`).
- Generic RL train-config builder module `ufactory.training.train_config` (`build_train_config`, `build_sb3_train_config`) and generic checkpoint validation hooks (`expected_action_contract`, `runtime_env_keys`, pre-deserialization `task_validator`) in `ufactory.training.artifacts` / `ufactory.training.sb3`.
- `envs_idx` boolean-mask / duplicate-index normalization (`normalize_envs_idx` in `ufactory.simulation.compat`).
- `clamp_blend_radius_m` helper (`ufactory.safety.cartesian`) and optional `require_robot_sn` enforcement on `load_camera_calibration` (`ufactory.cameras.extrinsics`).
- Unified pure-NumPy SO(3) / quaternion / RPY primitives in `ufactory.kinematics.orientation` (`wrap_angle_rad`, `wrap_angle_deg`, `wrap_rpy_diff_rad`, `rpy_matrix`, `matrix_to_rpy`, `axis_angle_matrix`, `rotation_to_quat_xyzw`, `rotation_to_quat_wxyz`, `quat_xyzw_to_rotation`, `quat_wxyz_to_rotation`, `so3_log`, `quat_wxyz_to_rpy`, `rpy_to_quat_wxyz`, `quat_angle_rad`, `quat_slerp`), deduplicating helpers across `kinematics`, `control`, `safety`, and `simulation`.

### Changed

- **Test-audit safety hardening:** `SafetyGate.preflight()` records `ViolationType.INVALID_INPUT` instead of crashing on malformed programs, `sdk_sim` validates FK pose lengths (3 or 7) and rotation limits strictly, and `ufactory.safety.cartesian` replaces SciPy pose error math with pure NumPy while rejecting non-finite values and per-sample joint jumps.

- **Breaking (Camera Optical Frames):** Relocated `<cam>_optical_frame` in all four camera URDFs from the front-face geometric center (`Y_flange = 0`) to each camera's nominal **primary optical sensor origin** (`d435`: Color sensor at `(67.50, -32.50, 23.755) mm` in `link6` flange; `d405`: Left sensor at `(67.50, -9.00, 22.20) mm`; `gemini_305`: Left sensor at `(67.496, -8.997, 22.020) mm`; `zed_x_nano`: Left sensor at `(67.487, -9.00, 31.052) mm`), eliminating 9–32.5 mm static lateral offsets and 3.8–5.8 mm nodal recess errors. Added explicit per-stream optical frames (`d435_{color,depth,infra2}_optical_frame`, `{d405,gemini_305,zed_x_nano}_{left,right}_optical_frame`), updated `assets/urdf/cameras/*/README.md`, `tests/robots/test_camera_assembly.py`, and refreshed `tests/robots/fixtures/baseline_snapshot.json` (camera entries only).
- **Breaking (RL Task Layer Extraction):** Moved `examples/rl/{reach,pick_place,sim2real_pick_place}` and all task-specific modules (`ufactory.training.tasks`, `pick_place_config`, `reach_config`, `reach_evaluation`, `logic`) plus their task tests to [`ufactory_genesis_examples`](https://github.com/DanielWang123321/ufactory_genesis_examples). `ufactory.training` now retains only the task-agnostic RL framework layer (`env_protocol`, `wrappers`, `rsl_rl`, `sb3`, `runner`, `artifacts`, `recipe`, `train_config`, `runtime`, `asymmetric`). `ufactory.training.artifacts` no longer hardcodes Reach / Pick & Place contract keys or physics profile checks — callers pass `expected_action_contract`, `runtime_env_keys`, and `task_validator` explicitly.
- **Breaking (`genesis-world>=1.5.1` & `trimesh>=5.0.0` Minimum Floor):** Raised core dependency floors from `genesis-world>=1.4.2` / `trimesh>=4.8.2` to `genesis-world>=1.5.1` / `trimesh>=5.0.0`, removing `<1.5.1` compatibility shims (`patch_mesh_decimate`, `require_gpu_fp64_support`, `<1.5.1` `surface_uvs_to_trimesh_visual` PBR patch, legacy `Viewer._render` / `render_flags`, `force_render=True` viewer sync, and pre-1.5.0 `rigid_nodes` mirror update path).
- **Breaking (MuJoCo 4.x Native Replacements):** Replaced finite-difference Jacobian and custom pose error in `solve_mujoco_pose_ik_dls` with MuJoCo native `mj_kinematics` + `mj_comPos` + `mj_jacBody` + `mju_mat2Quat`/`mju_subQuat` (~5× faster); replaced manual URDF XML `<mimic>` parsing in `MujocoCollisionBackend` with native MuJoCo `model.eq_*` (`mjEQ_JOINT`) equality constraints and removed internal `UrdfKinematicGraph.mimic_joints`; refactored `BioG2WorkstationCollisionBackend` to reuse `MujocoCollisionBackend` (removing duplicated `_WorkstationCollisionModel`); and removed the MuJoCo 3.x `data.qM` branch in `MujocoReference`.
- **Breaking (Pinocchio Naming Cleanup & Report Schema v5):** Renamed remaining Pinocchio-era identifiers in dynamics, hardware observation, and reports to neutral reference names (`analyze_pin_vs_real` → `analyze_reference_vs_real`, `analyze_pd_vs_pinocchio` → `analyze_pd_vs_reference`, `pin_vs_real_abs_scale` → `ref_vs_real_abs_scale`, `pin_G_l2` → `ref_G_l2`, `pin_G_l2_nm` → `ref_G_l2_nm`, `pin_g_j` → `ref_g_j`, `pd_hold_tau vs pin_G` → `pd_hold_tau vs ref_G`), and bumped `REPORT_SCHEMA_VERSION` from `"4"` to `"5"` (`read_report_records` remains compatible with v1–v4 reports).
- **Breaking (Removed Unused Wrappers):** Removed 0-caller wrappers `ufactory.simulation.motion_planner` (`plan_entity_path`, `require_batched_motion_planner`), `make_rigid_vis_options`, and `G2CommandDelayBuffer`.
- **Breaking (`rsl-rl-lib` Minimum & 6.x Compatibility):** Raised `[rl]` optional dependency from `rsl-rl-lib>=5.4.2,<6` to `rsl-rl-lib>=5.5.0,<7` (dropping the hard `torchvision` dependency; `uv.lock` updated to `rsl-rl-lib==6.1.0` with `torchvision` removed). `ArtifactOnPolicyRunner` now supports both `rsl-rl-lib` 5.5.x (`learning_rate`/`action_std` kwargs) and 6.x (`stats_dict` with `Optimizer/learning_rate` and `Model/mean_policy_std`) `Logger.log` signatures, and `require_rsl_runtime()` enforces `>=5.5.0,<7`.

### Fixed

- Converted `OrbbecCamera.read_frame()` depth scales from `pyorbbecsdk` millimeters-per-unit to meters (`* 0.001`) with finite positive validation for raw depth, aligned depth, and cached `depth_scale_m`.
- Fixed `resolve_stream_extrinsic()` direction convention so `sensor_extrinsics["{tgt}_to_{ref}"]` right-multiplies directly (`P_ref = T_{tgt_to_ref} @ P_tgt`, matching RealSense `depth_to_color`), and only `"{ref}_to_{tgt}"` is inverted.
- Preserved `kannala_brandt` equidistant projection when distortion coefficients are all zero, implemented OpenCV 12-coeff thin-prism and 14-coeff tilted-sensor projection terms in `ufactory.cameras.intrinsics`, and restricted `inverse_brown_conrady` / `modified_brown_conrady` to 0 or 5 coefficients.
- Fixed `check_cartesian_segment_clearance()` to validate joint jump on the first sample (`i == 0` relative to `q_start`) and copy `q_prev` before invoking external `ik_solver` callbacks; fixed `check_blended_corner_clearance()` to fail closed when `radius_m` is negative or exceeds 45% of either adjacent segment length, copy `q_prev`, and check first-sample jump/range against `q_corner` when `radius_m == 0`.
- Added `"kannala_brandt4"` alias in `normalize_distortion_model()` and updated `rs_intrinsics_to_model()` / `_ob_intrinsics_to_model()` to extract model-specific distortion coefficients (`pinhole`, 4-coeff `kannala_brandt`, 5-coeff `modified`/`inverse_brown_conrady`, 8-coeff `brown_conrady`) while rejecting non-zero trailing terms.
- Hardened pre-release safety, camera, training, and API checks (`review_041_final`):
  - `solve_mujoco_pose_ik_dls()` now validates joint existence/order and limit intersection and clamps `q_init` to `[lows, highs]` before convergence checks; `SafetyGate` copies IK seeds/outputs in MoveL & stationary projection and reports `ViolationType.INVALID_INPUT` for malformed `q_start` or non-numeric `rate`; `validate_sdk_simulation()` copies FK poses and rejects non-finite/inverted/one-sided joint limits; `bio_g2_collision.audit_collisions()` and `MujocoCollisionBackend.set_qpos_and_kinematics()` reject empty samples and non-finite finger/joint values; `project-check` `_collect_evidence()` verifies `schema_version`, `mode`, non-empty `PASS` checks, and mode-specific required checks.
  - `create_wrist_depth_sensor_options()` defaults `no_hit_value=0.0` and `read_wrist_depth_m()` masks missed rays before applying `ray_start_offset_m` and optical-Z cosine projection; `rectify_depth()` scales valid depths by `1 / r_src_z` when `rotation_dst_from_src` is provided and rejects back-facing rays; `RealSenseCamera` (D405) and `OrbbecCamera` (Gemini 305) retain distinct `"depth"` intrinsics with exact-key-first lookup in `CameraCalibration.stream_intrinsics()`.
  - `ArtifactOnPolicyRunner` tracks completed vs. next-start iterations separately so initial-eval saves on `rsl-rl-lib` 5.5.x do not advance resume iterations; `assert_zero_privileged_leakage()` copies policy outputs; `quat_wxyz_to_rpy()` delegates to `matrix_to_rpy(quat_wxyz_to_rotation(...))` for exact `±90°` gimbal-lock behavior; and `G2LinkageGeometry` appends `base_joint_z_m` / `pad_tip_z_m` at the end to preserve 0.4.0 7-positional-argument construction.
- Audited and aligned all tracked documentation (`README*`, `CONTRIBUTING.md`, `ROADMAP.md`, `NOTICE`, `ufactory/dynamics/README*`, and asset `README*`) for `0.4.1` (added camera optical-alignment coverage, aligned dynamics report schema v5 headings/fields, removed stale `scripts/` / deleted-test / `0.3.x` / internal-repo references) and added regression guards in `tests/quality/test_docs_consistency.py`.

## [0.4.0] — 2026-12-18

### Added

- Native Genesis contact-sensor infrastructure (`ufactory.simulation.contact_sensors`: `add_contact_force_sensor`, `add_contact_sensor`, `reset_scene_sensors`) and direct tabletop `Contact` / bilateral finger `ContactForce` predicates across trajectory replay, packaging, Bio G2, pneumatic grippers, and `XArm6PickPlaceEnv` (`PICK_PLACE_ENV_VERSION = 5`, `cartesian_and_g2_gap_delta_v5`, optional `contact_force_sensor` observation delay/jitter/noise/bias/random-walk/resolution validated by `validate_pick_place_contact_force_sensor_config` while keeping reward and acceptance on ground truth).
- Native Stable-Baselines3 `SAC` training support (`build_sb3_sac_kwargs`) and algorithm consistency checks (`train.py`, `tasks.py`, `artifacts.py`) across `examples/rl/reach` and `examples/rl/pick_place`, rejecting unimplemented SB3 algorithms fail-closed.
- C31 feedback-current and inverse-dynamics collision detection and simulation monitor (`ufactory.control.collision_detection`, `ufactory.simulation.collision_monitor`: `ArmCollisionMonitor`, `ArmCollisionMonitorConfig`, `CollisionMonitorError`, `build_halted_collision_result`, `collision_result_to_event_dict`, `hold_arm_stopped`), hardware sensitivity/rebound APIs (`set_collision_sensitivity`/`get_collision_sensitivity`, `set_collision_rebound`/`get_collision_rebound`), and non-blocking `ufactory.kinematics.ensure_tcp_offset_reported`.
- Firmware-aligned simulation joint torque adapter (`ufactory.simulation.joint_torque`: `ArmJointTorqueAdapter`, `ArmJointTorqueConfig`, `JointTorqueReading`, `JointTorqueRegime`, `build_arm_torque_adapter`, `compute_sim_friction_model_nm`, `compute_sim_net_joint_torque_nm`, `compute_sim_net_joint_torque_torch`), Mode 1/2/3 (`STEADY_GRAVITY`, `DISTURBED_HOLD`, `MOVING`) tracking `tcp_load` and `gravity_direction`, `ArmController.set_report_tau_or_i` / `get_report_tau_or_i`, and `TrajSceneContext.rebind_arm_controller`.
- Decoupled firmware sub-tick stepping helpers (`ufactory.simulation.firmware_stepper`: `step_single_arm_firmware_subticks`, `step_batched_arm_firmware_subticks`, `GripperSetpointCommand`) and Torch-free linkage contact collision backend module `ufactory.simulation.linkage_collision` (`LinkageContactCollisionBackend`, `G2ContactCollisionBackend`, `RobotiqContactCollisionBackend`).
- AI1500 F/T sensor bilingual documentation (`assets/urdf/accessories/ft_sensor_ai1500/README.md`, `README_zh.md`).

### Changed

- **Breaking (Collision & Reference Backend):** Replaced `pin` (`pinocchio`) + `coal` with `mujoco>=4.0.0` (`MujocoCollisionBackend`, `StageAwareObjectCollisionBackend`, `EnvironmentObstacle` in `ufactory.safety.adapters.mujoco`, `MujocoReference` in `ufactory.dynamics.reference`, and `_WorkstationCollisionModel` in `ufactory.simulation.bio_g2_collision`), removing platform/WSL2 packaging restrictions.
- **Breaking (Packaging Extras):** Promoted `genesis-world>=1.4.2`, `mujoco>=4.0.0`, and `trimesh>=4.8.2` to core `[project.dependencies]` in `pyproject.toml`, removed the `[sim]` and `[dynamics]` optional extras (retaining `[real]`, `[rl]`, and `[dev]`), refreshed `uv.lock`, and updated installation documentation (`pip install ufactory-genesis` / `pip install -e .` / `pip install -e ".[rl]"`).
- Upgraded the validated simulation reference baseline from `genesis-world==1.5.0` to `1.6.0` (supporting `1.5.1+` native PBR, `DiffuseSurface` opacity modes, `make_rigid_vis_options`, deferred viewer `sync_rasterizer_context`, generalized `SupportField._func_direction_cell` FP64 guard, and device-side `_clear_sensor_random_walk`).
- Standardized official firmware controller-to-servo rates as SSOT (`FIRMWARE_CONTROL_RATE_HZ_NO_FT = 250.0`, `FIRMWARE_CONTROL_RATE_HZ_WITH_FT = 200.0`, `resolve_firmware_control_rate_hz`), unified rigid simulation defaults to `substeps = 2` and `constraint_time_constant_s = 0.005` (`LINKAGE_MAX_RIGID_SUBSTEP_DT_S = 0.0025`), and added `+1 mm` `place-descend` clearance in `pick_place`.
- **Breaking (RL checkpoints):** Retrained and published updated `0.4.0` Hugging Face checkpoints (`UFACTORY-Developer/ufactory_genesis_rl`) matching `250 Hz` / `substeps = 2` / `JointServoDrive` / Genesis `1.6.0`: all five `Reach` bare-arm policies (`seed-7`, `99.22–100%` holdout success) and `xarm6` + `gripper_g2` `Pick & Place` (`seed-10/model_best.pt`, `v5` contract, `5/10` `C10` benchmark passing strict blind eval + `GLB B=1` replay, `98.44%` RTX 4060 Ti blind eval with `0.646 mm` max pressing).

### Removed

- **Breaking:** Removed `ufactory.safety.adapters.pinocchio` (`pin` / `coal` dependencies) and manual `get_contacts()` aggregation (`examples/rl/pick_place/contacts.py`, `object_finger_contact_forces_n`, `pad_normal`, `linkage_pad_normal`).
- **Breaking (CLI & API):** Removed `--sim-rate-hz` and `--substeps` from `ufactory-pick-place` and `ufactory-packaging-showcase` (rates derive automatically from F/T sensor presence), `target_qd_rad_s` from `ArmJointTorqueAdapter.observe_step` and C31 velocity gating (feedback-only `|qd| > 0.01 rad/s`), and deprecated `requires_jac_and_IK=True` flags in viewers/scenes.

### Fixed

- Propagated `robot.ft_sensor` URDF assembly, `tool_lift_m`, and `200 Hz` rate consistently across static URDF resolution (`resolve_robot_urdf`, `validate_robot_urdf`, `robot_urdf`), RL tasks/evaluators/visualizers, `packaging_layout` (lifting `home_position_m.z`), `BioG2TaskFrames` / `bio_g2_replay`, and direct `build_scene` / `dry_heights` calls.
- Scaled `measure_natural_drop` (`ufactory.manipulation.packaging.drop`) steps and `dt` by `simulation.rate_hz`, aligned `test_trajectory_mirror.py` and `test_robotiq_gpu.py` to config-driven rates (`250 Hz / substeps=2`), and updated `test_packaging_showcase.py` drop verification to require `first_drop` during `"release"` with `> 1.5 mm` jaw opening.
- Synced `ArmController` initial state (`q`/`mode`/`state`/`error_code`) to bound hardware and forwarded live `get_servo_angle()` / `get_position()`, protected `sensitivity`/`rebound`/`tcp_offset`/`tcp_load`/`gravity_direction` writes against stale `rich report` overwrites with a `0.5 s` settle window (`_HARDWARE_REPORT_SETTLE_WINDOW_S`), guarded `ArmController.tcp_offset` with non-blocking `ensure_tcp_offset_reported`, guarded zero-norm hardware gravity vectors, and attached/rebound `arm_torque_adapter` across packaging and `pick_place._run_sim`.
- Hardened C31 stop gates (`packaging` `hold_robot_home`, rebound isolation and latch guards, `on_trigger` error isolation, `100/250 Hz` non-integer subtick confirmation timing, `get_pos()` failure preservation in replay reports, and `_clear_sensor_random_walk` partial reset).
- Fixed Torch-less `.[dev]` CI compatibility (`linkage_collision`, lazy `gs`/`torch` dispatch in `sim_executor.py`, `@functools.wraps` in `render_patch.py`, `_TORCH_OR_GENESIS_COLLECTION_MODULES` and `pytest.importorskip("genesis")` torch guard in `tests/conftest.py`, `test_robot_viewer_controls.py` stubbing, and `mypy 2.5` strict return annotations).

## [0.3.14] — 2026-12-14

### Added

- Thin gripper simulation protocol and Bio G2 safety-pipeline convergence (`P3 #17`): `GripperActuationKind`, `ufactory.simulation.gripper_protocol` (`SimGripperProtocol`, `GripperSimCapabilities`, `ContinuousGripperCommand`, `BinaryGripperCommand`, `SuctionCommand`, `GripperSimSample`, `sim_capabilities_for`), shared linkage base `ufactory.simulation.linkage_gripper`, pneumatic/vacuum simulation adapters `ufactory.simulation.pneumatic_gripper` (`Lite6PneumaticSimGripper`, `VacuumSuctionSimGripper`), pure workstation/collision modules `ufactory.simulation.bio_g2_workstation` / `bio_g2_collision`, `MoveL.pose_samples` + `Segment.gap_samples` support, and shared viewer demo cycle `ufactory.visualization.gripper_demo_cycle` (`ArrivalHoldDemoCycle`).
- Packaging verification module `ufactory.quality.packaging` (`load_project_metadata`, `find_built_artifacts`, `inspect_wheel`, `inspect_sdist`, `run_clean_venv_smoke`), `project-check packaging` mode (`--dist-dir`, `--no-isolation`), automatic packaging checks in `project-check release`, a CI `packaging` job in `.github/workflows/ci.yml`, and `.github/workflows/publish.yml` for OIDC Trusted Publishing to TestPyPI and PyPI.
- Framework-agnostic RL environment protocol and dual-framework thin wrappers (`ufactory.training`):
  - `ufactory.training.env_protocol` (`BatchedEnvProtocol`, `SUPPORTED_FRAMEWORKS`, `SB3_ALGORITHMS`, `TERMINAL_OBSERVATIONS_KEY`, `TERMINAL_OBS_ENV_IDS_KEY`, `env_action_bounds`, `normalize_framework_name`, `validate_batched_env`) and lazy dispatcher `ufactory.training.wrappers.wrap_vec_env`.
  - `ufactory.training.rsl_rl` (`RslRlVecEnvWrapper`, `rsl_rl_inference_policy`) providing zero-copy GPU `TensorDict` adaptation for native `rsl_rl.runners.OnPolicyRunner`.
  - `ufactory.training.sb3` (`Sb3VecEnvWrapper`, `ArtifactCheckpointCallback`, `build_sb3_ppo_kwargs`, `save_sb3_checkpoint`, `validate_and_load_sb3_checkpoint`, `sb3_inference_policy`, and pickle-free finite JSON `VecNormalize` helpers `save_vec_normalize_stats`, `load_vec_normalize_stats`, `apply_vec_normalize_stats`, `normalize_obs_with_stats`) supporting native Stable-Baselines3 on-policy and off-policy algorithms (`PPO`, `SAC`, `TD3`, `A2C`, `DDPG`).
  - `ufactory.training.tasks.build_sb3_train_config`, `ufactory.training.runtime.require_sb3_runtime`, and `ufactory.training.artifacts.detect_checkpoint_framework`; extended `CheckpointManifest` with optional `framework`, `algorithm`, `vec_normalize_file`, and `vec_normalize_sha256` fields while keeping 11-field RSL-RL manifests unchanged on disk.
  - Added `--framework {rsl_rl,sb3}` (default `rsl_rl`) and automatic checkpoint framework detection across `examples/rl/reach` and `examples/rl/pick_place`.
- Unified asset discovery & packaging interfaces in `ufactory.robots.asset_root` (`find_repository_root`, `find_bundled_asset_root`, `discover_asset_root`, `default_user_cache_root`, `default_urdf_cache_dir`, `WHEEL_EXCLUDED_CAMERAS`) and `ufactory.config` (`PackageAssetStore`, `discover_asset_store`), plus portable URDF normalization `ufactory.robots.assembly.canonical_urdf_bytes` and `default_composed_dir`; vendored upstream BSD-3-Clause full text in `assets/urdf/robots/LICENSE` and added PyPI build configuration (`setup.py`, `MANIFEST.in`) with `tests/quality/test_packaging_readiness.py`.
- Layered `ufactory.config.safety_policy` (`CollisionExemption`, `SafetyPolicy`), `ufactory.control.lspb` (`LSPB_EPS`, `lspb_duration`, `lspb_alpha_for_duration`, `lspb_displacement`, `lspb_velocity`, `lspb_acceleration`, `sample_grid`, `joint_lspb_trajectory`), public `ufactory.manipulation.packaging.simulation.build_packaging_context` / `trajectory_context`, public `ufactory.trajectory.mirror_process.paced_start_hold`, and AST layering gate `tests/quality/test_layering_rules.py`.
- Shared hardware/controller manipulation workflow in `ufactory.manipulation.workflow` (`run_manipulation_workflow`, `ManipulationWorkflowRequest`, `ManipulationWorkflowHooks`, `CompiledManipulationProgram`, `RealMirrorSession`, `real_gripper_error`), re-exported from `ufactory.manipulation` and checked by strict `mypy-domain`.
- Unified single-source-of-truth capability registry in `ufactory.robots.capabilities` (`END_EFFECTOR_CAPABILITIES`, `CARRIER_CAPABILITIES`, `EndEffectorCapability`, `CarrierCapability`, `gripper_mode_error`, `task_gripper_choices`, `render_robot_capability_table`, `validate_carrier_combination`), synced with `tests/robots/test_capabilities.py` and checked against the capability/accessory/mounting-plate tables in `examples/README.md` and `examples/README_zh.md`.
- Reserved `Carrier` / `CarrierProfile` schema slots in `ufactory.robots.assembly` (`schema_version` 7 optional `carriers` section, `AssemblyRef.carrier`, mutual-exclusivity checks with `mounting_plate`) and `ufactory.config` (`load_runtime_config(..., carrier=...)`, `ResolvedRuntimeConfig.carrier`, excluded from hashed payloads while `None`).
- Shared `configure_cache_environment` / `default_simulation_cache_root` (`ufactory.simulation`) setting writable per-user cache directories (`~/.cache/ufactory_genesis` via `setdefault`) automatically before Genesis initialization, with `ufactory.training.runtime.configure_runtime` delegating to it with `override=True`.
- Expanded `GenesisRuntimeManager` (`logging_level`, `performance_mode`, `require_gpu_device`, `configure_cache`, `for_backend`, `is_active`) plus context managers `genesis_robot_session` and `genesis_dynamics_scene`.
- Shared CLI argument builders and canonical choices in `ufactory.cli.args` (`CANONICAL_END_EFFECTORS`, `canonical_robot_name`, `resolve_ip`, `add_robot_arg`, `add_gripper_arg`, `add_backend_arg`, `add_viewer_arg`, `add_ip_arg`, `add_confirm_real_arg`, `add_joint_speed_arg`, `add_kinematics_calibration_args`, `add_gripper_demo_tuning_args`).
- `--backend {cpu,gpu}` support on `dynamics-sim-check` and `dynamics-hardware-check` (forwarding `args.backend` to `build_genesis_scene`), and `tests/cli/test_cli_conventions.py` validating all documented README CLI commands against the real parsers on CI `.[dev]`.
- Console scripts `ufactory-ft-sensor-check` (`ufactory.cli.ft_sensor:main`) and `ufactory-gen-kinematics-params` (`ufactory.cli.kinematics_export:main`), replacing the standalone user scripts previously in `scripts/`.
- `project-check evidence-summary <reports...> -o <output>` mode in `ufactory.quality.project_check` to generate sanitized Release evidence summaries directly without a separate wrapper script.

### Changed

- Converged `Bio Gripper G2` simulation (`ufactory-pick-place --gripper bio_gripper_g2 --mode sim`) onto `SafetyGate.preflight` (`--report`), `approve_simulation`, `execute_sim`, and `sim_executor.replay_sim` (`--sim-report`), retiring `uses_dedicated_sim_pipeline`, deduplicating G2/Robotiq/Lite6 viewer demo cycles, and reducing legacy layering violations from 16 to 13.
- Accelerated `project-check` test tiers and removed redundant test matrix work: added `pytest-xdist` (`[dev]` + `uv.lock`) parallel workers for `pytest-fast`; slimmed CPU test hotspots (`tests/manipulation/test_shared_workflow.py`, `tests/control/test_dynamics_chain.py`, `tests/simulation/test_bio_g2_{multirobot,executors}.py`, `tests/robots/test_{camera_assembly,mounting_plate_assembly,tool_internal_clearance,example_wrapper_scripts}.py`, and cached AST scanning in `tests/quality/test_layering_rules.py`); allowed `project-check sim` to reuse clean same-commit `fast` reports and made `fast`/`sim`/`deep` marker selectors strictly orthogonal; consolidated mounting-plate drop-sphere GPU scenes, Bio G2/G2/Robotiq/home-pose GPU matrices, packaging multi-robot cycles, and duplicate representative subprocess smokes.
- Completed PyPI packaging Stage A readiness: added `readme = "README.md"`, `Documentation` / `Changelog` URLs, `numpy>=1.26` / `pyyaml>=6.0` bounds, and `[tool.setuptools.package-data]` (`ufactory/py.typed`, also included in `MANIFEST.in`) in `pyproject.toml`; converted cross-file links in `README.md` to absolute GitHub URLs with PyPI installation sections in `README.md` / `README_zh.md`; updated `examples/README*.md`, `CONTRIBUTING.md`, `assets/urdf/assembly.yaml`, and `assets/urdf/end_effectors/gripper_g2/README.md` to drop stale source-only / `.cache/ufactory/` references and note wheel-excluded vendor camera meshes (`gemini_305`, `zed_x_nano`).
- Renamed the distribution package name in `pyproject.toml` from `genesis-ufactory` to `ufactory-genesis` prior to the first PyPI release (import package remains `ufactory`).
- **Breaking (RL Environments):** Decoupled `examples/rl/reach/env.py` (`ReachEnv`), `examples/rl/reach/realtime_env.py` (`RealtimeReachEnv`), and `examples/rl/pick_place/env.py` (`XArm6PickPlaceEnv`) from `tensordict`: `get_observations()` now returns a pure `torch.Tensor` and `step()` returns a standard 5-tuple `(obs, rewards, terminated, truncated, extras)` capturing pre-reset `terminal_observations` before auto-reset (preserving `truncated=False` finite-horizon semantics for `pick_place`). Direct callers passing these environments to `rsl_rl.runners.OnPolicyRunner` should wrap them with `RslRlVecEnvWrapper(env)`.
- Merged `stable-baselines3>=2.4,<3` and `gymnasium>=1.0,<2` into `[project.optional-dependencies] rl` (with lazy module imports so pure `.[dev]` installs and non-RL tools remain unaffected), synced `uv.lock`, and updated `ufactory/quality/project_check.py` `mypy-domain` and `tests/robots/test_example_wrapper_scripts.py`.
- Prepared the codebase for PyPI wheel/sdist distribution (`#18`):
  - Unified asset-root discovery (`ufactory.config.discover_asset_store` supporting source checkouts via `RepositoryAssetStore` and installed wheels under `ufactory/_bundled/assets/` via `PackageAssetStore`, while keeping `RepositoryAssetStore.discover()` source-only for `project-check`); kept `PROJECT_ROOT` as a resolved compatibility alias in `ufactory.robots.registry` and migrated runtime callers (`config.loader`, `control`, `manipulation`, `trajectory.preflight`) onto `AssetStore`.
  - Moved all runtime URDF/artifact outputs out of the source tree into per-user cache directories (`default_user_cache_root` honoring `UFACTORY_CACHE_DIR` / `XDG_CACHE_HOME` / `LOCALAPPDATA`): composed URDFs (`ufactory.robots.assembly.default_composed_dir`, using resolved POSIX mesh paths + `canonical_urdf_bytes` for machine/install-invariant `#10` snapshots), calibrated URDFs (`ufactory.kinematics.calibration`), fallback microplate generation (`ufactory.simulation.bio_g2_microplate`), and `g2_replay.save_sim_report` failure dumps.
  - Eliminated import-time file reads/writes in `ufactory.dynamics.poses` (`xarm6_runtime()`, pure-constant `JOINT_NAMES`, PEP 562 lazy `XARM6_RUNTIME`) and `ufactory.trajectory.bio_g2_replay` (lazy getters + PEP 562 compatibility exports).
  - Configured PEP 639 license metadata (`MIT AND BSD-3-Clause AND Apache-2.0`, `assets/**/LICENSE*`), vendored `xarm_ros2` BSD-3-Clause in `assets/urdf/robots/LICENSE`, and excluded unlicensed vendor CAD camera meshes (`gemini_305`, `zed_x_nano`) from wheels/sdists with an explicit `AssemblyError` message and updated `NOTICE`.
- Expanded automated quality gates in `pyproject.toml`, `ufactory/quality/project_check.py`, and `tests/conftest.py`: enabled ruff `B` and `I` lint rules across the codebase; removed `ufactory/cli/*`, `ufactory/robots/paths.py`, and `ufactory/robots/runtime.py` from `[tool.coverage.run] omit`; upgraded `mypy-domain` from `--follow-imports=skip` to `--follow-imports=silent` and expanded it from 28 to 87 source files (adding `[[tool.mypy.overrides]]` for optional external packages); deferred top-level Torch/Genesis imports in `ufactory.kinematics.validation` and `ufactory.visualization.viewer.start_deferred_viewer`, isolated `sim_executor` monkeypatching in `tests/trajectory/test_pick_place_visual_cli.py`, and restored `test_tcp_offset.py`, `test_pick_place_program_defaults.py`, `test_pick_place_visual_cli.py`, `test_trajectory_ik.py`, and `ufactory.kinematics.validation` import validation in pure `.[dev]` CI.
- Eliminated upward/same-layer imports (`config -> safety`, `control -> trajectory`, `trajectory -> cli`, top-level `trajectory -> manipulation`) and promoted all remaining cross-module private imports to public APIs across `dynamics` (`effort_limits_for_runtime`, `abs_err_limits_for_runtime`, `XARM6_RUNTIME`), `kinematics` (`normalize_init_qpos`), and `trajectory` (`resolve_sim_rate_hz`, `assert_finite_replay_state`, `ik_damping_for_context`), while retaining explicit re-exports in `ufactory.safety.models`, `ufactory.trajectory.profile`, and `ufactory.manipulation.commands`.
- Extracted the duplicated controller execution pipeline (`connect` → `identity` → `preflight` → `TCP`/`XArmTransport` → start preposition → `sdk-sim` → `--confirm-real` guard → `ApprovedProgram` approval → `execute_real` → `finally: shutdown_real_gripper` / mirror `close()` / `disconnect()`) from `ufactory.cli.pick_place` and `ufactory.cli.packaging` into `ufactory.manipulation.workflow.run_manipulation_workflow`; aligned pre-connect `config.gripper.real_command` rejection on `ufactory-pick-place`, aligned the second `--confirm-real` check before `gate.approve(...)`, unified `shutdown_real_gripper` cleanup onto `ufactory-packaging-showcase`, standardized `sdk_evidence_path` handling, and parameterized `--visual` real-time mirroring via `RealMirrorSession`.
- Consolidated scattered end-effector capability tables, CLI choice lists, mode gates, overlay dispatch, simulation section selection, TCP tip-link lookups, and demo bounds (`config.loader`, `robots.paths`, `robots.runtime`, `grippers.{bio_g2,robotiq,vacuum}`, `manipulation.{tcp,commands,packaging.simulation}`, `visualization.{demo_settings,standalone_gripper}`, `cli.{args,view_robot,view_tool,pick_place,packaging}`) onto `ufactory.robots.capabilities`, removing `robots.runtime -> grippers` imports and keeping resolved configuration hashes and baseline snapshots byte-identical.
- Converged all 7 direct `gs.init(...)` call sites (`ufactory.dynamics.probe`, `ufactory.cli.dynamics`, `ufactory.kinematics.validation`, `ufactory.visualization.robot_viewer`, `ufactory.visualization.standalone_gripper`, `ufactory.trajectory.bio_g2_replay`) onto `GenesisRuntimeManager` so every entry initializes caches, guards `precision="64"` on GPU, and calls `gs.destroy()` cleanly on exit.
- **Breaking (CLI / Entry Points):** Consolidated `examples/visualization/view_robot.py` into `ufactory.cli.view_robot` and `examples/kinematics/verify_robot.py` into `ufactory.kinematics.validation.run_robot_verification` + `ufactory.cli.kinematics.main_verify_robot`, leaving all non-RL `examples/` scripts (including `examples/simulation/packaging/run.py`) as uniform 11-line thin wrappers. Promoted `scripts/ft_sensor_check.py` and `scripts/gen_kinematics_params.py` to `ufactory-ft-sensor-check` and `ufactory-gen-kinematics-params` with unified `--ip` / `XARM_IP` and option flags (`--kinematics-suffix`, `--output-dir`, `--robot` default `xarm6` on `ufactory-ft-sensor-check`) instead of positional arguments.
- **Breaking (CLI):** Consolidated all library CLI parsers under `ufactory/cli/` (`dynamics`, `observe`, `kinematics`, `view_tool`) with `build_parser()` / `main(argv) -> int` and lazy `torch`/`genesis` imports (`verify_robot.py` also defers `torch`/`genesis` imports).
- **Breaking (CLI):** Across non-RL library CLIs, `--robot` accepts `robot_cli_choices()` and defaults to `xarm6` (including `observe-hold-current`, previously `lite6`); `--gripper` standardizes on canonical `assembly.yaml` names (`g2` → `gripper_g2`, `lite6` → `lite6_gripper`, and `view_robot.py` merges its seven boolean end-effector flags into `--gripper <name>`); `--speed` is split into `--playback-speed` (`ufactory-packaging-showcase`) and `--joint-speed-rad-s` (`dynamics-*`, `observe-hold-current`); non-viewer library entry points standardize viewer display on `--visual` (removing `-v`/`--vis`, while RL training scripts under `examples/rl/` retain `-v`/`--vis`); `ufactory-pick-place` and `ufactory-packaging-showcase` both default to `--mode sim` and `--executor servo_j` (`bio_gripper_g2` `sim` defaults to `servo_cartesian`); hardware commands consistently fall back from `--ip` to `XARM_IP` (offline `sim`/`--dry-run` paths do not read `XARM_IP` implicitly).
- **Breaking (CLI):** `observe-hold-current` requires `--confirm-real` and, before any motion, refuses when the controller-FK TCP of a target pose is at or below the mounting surface (`controller_tool_z_issues`, shared with `dynamics-hardware-check`).
- Unified controller readiness preparation (`prepare_arm_for_motion`, `RealRobotSession.ensure_ready`, `XArmTransport`, `sdk_sim_feedback`): never rejects initial stop states (`state` 4 or 5) when `error_code == 0`, skips `motion_enable(True)` when all joint motors and brakes are already enabled, waits a fixed `0.5 s` after `set_mode` + `set_state(0)`, and verifies stationary readiness via a single `get_state() == (0, 2)` query; tightened `XArmTransport.read_state().ready` to `state in (1, 2)` so `state == 5` (deceleration/reset stop) is treated as not ready.
- `dynamics-sim-collision-check` no longer writes TCP load, gravity direction or torque reporting (self-collision is geometric); on exit it restores self-collision detection, reads the controller settings back (`read_controller_settings`, `finish_simulation_collision_check`) and exits non-zero if any differ.
- FK/IK verification (`ufactory.kinematics.validation`, `examples/kinematics/verify_{fk,ik}.py`) is read-only: no `motion_enable` / `set_mode` / `set_state`, and the controller is disconnected on every path.
- `--report` in `ufactory-pick-place` / `ufactory-packaging-showcase` keeps the preflight report; `sdk-sim` / `real` SDK evidence is written beside it as `<name>_sdk_sim.json` (`sdk_evidence_path`) instead of overwriting it.
- Documented that pick-place and packaging need `.[sim,real]` in every mode (including Bio G2 `sim`) and that `pin==4.0.0` / `coal==3.0.3` publish no Windows wheels on PyPI; the missing-dependency errors name the install command.
- **Breaking:** `ufactory.visualization.robot_viewer.run_glb_diagnose(profile, glb_path, *, backend)` takes the URDF to inspect, as `run_glb_viewer` does, instead of `with_gripper_g2` / `with_robotiq_2f_85` / `with_robotiq_2f_140`.
- Calibrated gripper demo ranges (`position_mm`, `speed_percent`, `force_percent`, `speed_mm_s`) are defined once in `ufactory.visualization.demo_settings` and shared by `view_robot.py`, `view_tool.py` and `run_glb_viewer`; `run_glb_viewer` now rejects `speed_mm_s` for Gripper G2 / Robotiq instead of ignoring it.
- The example overlays `examples/simulation/{pick_place,packaging}/runtime.example.yaml` change visible values instead of repeating the defaults: pick-place lowers Cartesian speed and acceleration to `0.10 m/s` / `0.5 m/s²` (previously `0.15` / `0.8`, which raised Lite6's tuned `0.12 m/s`, since `--config` is merged last), packaging doubles `post_release_settle_s` to `1.0 s`.
- `project-check release` also requires a PASS `deep` report for the release commit; `deep` now runs the example scripts (`view_tool.py`, packaging `run.py`) besides pick-place, and CI fast runs both `run.py` wrappers as scripts for every robot × gripper (`--print-config`) without the optional extras.

### Removed

- **Breaking:** Removed the top-level `scripts/` directory (`scripts/export_release_evidence_summary.py` and `scripts/README.md`), consolidating release-evidence summary generation into `project-check evidence-summary`.
- **Breaking:** Removed the `movable` compatibility shim from `ufactory.robots.paths.robot_visual_glb_urdf`, its internal `EndEffectorCapability.supports_movable_flag` / `ufactory.robots.capabilities.movable_end_effectors` helpers, and the no-op `--movable` CLI flag from `ufactory.cli.view_robot` / `examples/visualization/view_robot.py` (grippers always use per-link movable visuals).
- **Breaking:** `ufactory.dynamics.cli` (moved to `ufactory.cli.dynamics`), `scripts/ft_sensor_check.py` (promoted to `ufactory-ft-sensor-check`), `scripts/gen_kinematics_params.py` (promoted to `ufactory-gen-kinematics-params`), `ufactory.trajectory.bio_g2_replay.parse_args`, and the superseded library parser entry functions (`ufactory.kinematics.validation.{cli_fk,cli_ik}`, `ufactory.hardware.observe.cli_observe_hold_current`, `ufactory.visualization.standalone_gripper.{parse_standalone_tool_args,run_standalone_tool_viewer}`; non-CLI Python callers should use `ufactory.visualization.standalone_gripper.run_standalone_tool`).
- **Breaking:** `ufactory.robots.robot_runtime_cli_choices` (an alias of `robot_cli_choices`, which the CLIs now call directly) and `ufactory.visualization.standalone_gripper.run_standalone_gripper_viewer` (no callers).
- Dead code, with no behavior change: the unreachable `except ValueError` in `load_arm_dynamics_spec` (an unknown robot still raises `KeyError`), the unreachable `pd_demo` hold branch in the robot viewer loop, the test-only `_compile_servo_j_program` in `ufactory.cli.pick_place`, and the redundant `__all__` in `examples/visualization/view_tool.py`.

### Fixed

- Hardened real-robot pre-motion, ingress, servo-fault, and session safety across `ufactory.manipulation.{workflow,commands}`, `ufactory.trajectory.execution`, `ufactory.hardware.{session,transport,xarm,observe}`, `ufactory.dynamics.{poses,probe}`, and `ufactory.cli.{dynamics,observe}`: moved ingress precheck ahead of `--confirm-real` / `gate.approve` with start-drift gating and `allow_preposition` bound to `ingress_plan.required`; removed unconditional `finally: return_home()` on faults and propagated `return_home()` errors; added `stop_with_fault_report` and best-effort stop on pre-loop / in-loop servo communication exceptions; made `dynamics-hardware-check` modes mutually exclusive with zero-write read-only `--hold-current-only`; enforced fail-closed finite/shape validation and a `<= 1.0 deg` pre-motion double-read drift check (`PreMotionCheckError`) in `RealRobotSession` (`get_joint_states`, `move_to`, `controller_tool_z_issues`), aborting immediately on ingress failure and marking failed `path_checks` in reports.
- Aligned Bio G2 preflight and replay commands (`71.0 mm` / `150.0 mm`, `ticks_from_bio_g2_program`) so `preflight_program_sha256 == executed_program_sha256` with explicit planned/commanded/measured gap telemetry.
- Required `project-check` report reuse and release evidence collection (`_report_from_clean_worktree`) to accept only clean-worktree (`git.dirty is False`) reports.
- Fixed a latent `AttributeError` in `ufactory.trajectory.segments.JointLimits.from_speed_mvacc` (`P._EPS` / `P._DEFAULT_LINK_LINEAR_REACH_M` → `P.LSPB_EPS` / `P.DEFAULT_LINK_LINEAR_REACH_M`) exposed by `--follow-imports=silent`, and hardened `ufactory.trajectory.validation.validate_segment` to fail early when `q_start`/`q_end`/`pose_start`/`pose_end` are `None`.
- `ufactory-pick-place --mode real` without `--confirm-real` is rejected at parse time, before config loading and connection (previously after connection, preflight and SDK simulation).
- Bio G2 `--mode sim` honors `--print-config` (prints without running), takes the backend from `simulation.backend` (`--config` / `--backend`) instead of a hard-coded `gpu`, and rejects unsupported flags.
- The packaging real-mode `--visual` mirror subprocess re-resolves the parent's configuration (`MirrorConfigRequest`: `--config`, CLI overrides, backend) and refuses on a `sha256` mismatch; it previously loaded defaults only.
- `verify_ik` counts SDK-skipped samples and fails when none was evaluated; `--samples` must be at least 1.
- `examples/kinematics/verify_robot.py` prints PASS/FAIL only after each check, exits non-zero on failure, and checks PD tracking with `JointServoDrive.configure_entity` gains.
- `examples/visualization/view_robot.py --diagnose` inspects the full combo (`--gripper`, `--camera`, `--ft-sensor`, `--mounting-plate`; previously only Gripper G2 / Robotiq, the rest silently ignored) and rejects `--pd`, `--show-tcp`, `--show-base-axes`, `--gripper-demo` and the tuning flags.
- `examples/visualization/view_robot.py` rejects at parse time what it used to ignore or crash on: `--pd` / `--show-tcp` / `--show-base-axes` with `--headless`, and `--position-mm` / `--speed-percent` / `--speed-mm-s` / `--force-percent` without `--gripper-demo` on a gripper that supports them, or out of range (previously a traceback).
- On `xarm-python-sdk < 1.18.15`, `read_tcp_offset` and the controller tool-clearance precheck refuse while the controller reports error 1–17 (checked via synchronous RPC on entry and on every poll tick, closing the post-connect first-report race), when older SDK versions stop updating `tcp_offset`; `xarm-python-sdk >= 1.18.15` is allowed directly, and `ufactory-gen-kinematics-params` reports a clean failure without writing an exported calibration.
- `ufactory-pick-place` rejects `--speed-mm-s`, `--transport-speed-mm-s` and `--substeps` without `--gripper bio_gripper_g2` at parse time (previously ignored).
- Bio G2 `--mode sim` honors `simulation.show_viewer` from `--config`, `observe-hold-current` / `ufactory-pick-place` / `ufactory-packaging-showcase` disconnect on precheck/identity failures without calling `return_home()`, `dynamics-sim-collision-check` avoids write-back cleanup when simulation mode was never entered, and `controller_tool_z_issues` reads `tcp_offset` via `read_tcp_offset` (with synchronous RPC error checking and pre-release SDK version parsing).
- Documentation: `NOTICE` license paths follow the asset layout (`assets/urdf/{end_effectors,cameras,mounts,objects}/`); the pick-place / packaging flag tables list every flag and all `--mode` values; the packaging example uses `--robot xarm7`; the view_robot table covers `--show-base-axes`, the `--gripper-demo` settings and `--diagnose` accessories; the Hardware section explains how to generate `--calibration`; `ROADMAP.md` lists all 15 root exports; the representative smoke test expects the ArmController `servo_j` compile line printed since 0.3.11.

## [0.3.13] — 2026-12-08

### Added

- Pure-NumPy multi-body dynamics chain `ufactory.control.ArmDynamicsChain` / `load_dynamics_chain` (static RNEA, flange `TcpLoad`, arbitrary `gravity_direction`, armature/damping/smooth Coulomb friction, neutral-pose folding of downstream gripper/tool subtrees into arm link inertias, cross-checked against Pinocchio 4.0.0 to `<= 1e-10 Nm`) and analytical LSPB velocity/acceleration helper `joint_lspb_trajectory` (`ufactory.trajectory.profile`).
- Effort-limit overload protection (`ERROR_OVERLOAD = 31`, configurable `overload_duration_s` defaulting to `0.0` s) across Mode 0 MoveJ/MoveL (`plan_move_j`/`plan_move_l`) and Mode 1 `set_servo_angle_j`/`set_servo_cartesian`.
- Batched Torch per-joint motor servo drive `ufactory.simulation.JointServoDrive` (`JOINT_SERVO_LAG_PRESETS`, per-joint pure delay + 1st-order LPF, cascaded Position-P -> Velocity-PI with conditional anti-windup, `configure_entity`, shared `reset_arm_servo` / `step_arm_servo`, optional `feedforward_torque_nm` port, lazy-exported in `ufactory.simulation` for Torch-less CI compatibility).
- Multi-backend selection (`--backend {cpu,gpu,cuda,amdgpu,metal}`) with a silent GPU-to-CPU fallback guard and single-process multi-checkpoint / multi-seed batched evaluation in `examples/rl/reach` (`train`, `evaluate`, `visualize`, `run_experiments`), accelerating 5-arm end-to-end Reach runs by `2.82x–3.04x`.
- Physical motor current (`actual_current` -> `Kt * I`) hold sampling in `RealRobotSession.collect_hold_samples()` and Coulomb friction-band verification (`analyze_current_vs_gravity`, `motor_current_to_torque`, `static_friction_band_nm`, `CurrentFrictionBandResult`) across `ufactory.dynamics.{analysis,report,cli}`, separating controller gravity-model checks (`sdk_effort`) from physical drive torque (`Kt * I` vs `G ± raw.frictionloss`).

### Changed

- **Breaking:** Renamed `ArmMotionController` to `ArmController` across `ufactory` and `tests` (no legacy alias) and added SDK-parity dynamics methods (`set_tcp_load`/`get_tcp_load`, `set_gravity_direction`/`get_gravity_direction`, `get_joints_torque`, `compute_gravity`, `compute_feedforward`); clarified `get_joints_torque()` as pure-NumPy analytical inverse dynamics (`G(q)` at steady static hold).
- Wired `JointServoDrive` (integral servo pre-seeded with `G(q0)`) across all non-RL simulation entrypoints (`trajectory/{scene,sim_executor,g2_replay,bio_g2_replay}`, `manipulation/packaging/simulation`, `visualization/robot_viewer`, `cli/{pick_place,packaging}`); removed hand-written `URDFGravity` (`ufactory.simulation.bio_g2_adapter`), per-step finger gravity feedforward (`bio_g2_replay` / `extra_joint_positions`), and legacy pure-PD droop workarounds (`simulation_grasp_center_compensation_xy_m`, `simulation_arm_kp_scale`, `JointServoDrive.kp_scale`, and the `+0.0036 m` Pick & Place Z offset).
- **Breaking (RL env contracts & checkpoints):** Wired `JointServoDrive(enable_delay=True, enable_integral=True)` into Reach (`REACH_ENV_VERSION = 3`, lowered bare-arm `simulation.substeps` from `32` to `8`) and Pick & Place (`PICK_PLACE_ENV_VERSION = 4`, `PICK_PLACE_ACTION_CONTRACT = "cartesian_and_g2_gap_delta_v4"`, checkpoint `schema_version = 4`); retrained and published updated Hugging Face checkpoints (`UFACTORY-Developer/ufactory_genesis_rl`) on Genesis `1.5.0`:
  - Reach (5 arms, `seed-7`, `-B 4096`, `300` iterations; `model_299.pt` for `xarm5`/`xarm6`/`uf850`/`lite6`, `model_225.pt` for `xarm7`): `99.8–100%` holdout success (`17000`/`17001`, 512 episodes each), mean terminal distance `4.10–4.29 mm`.
  - Pick & Place (`xarm6` + `gripper_g2`, 10-seed `C10` benchmark: `8/10` passed strict blind evaluation + `GLB B=1` replay, `511/512 = 99.80%` combined blind success, `0.00` IK rejects): published `seed-1/model_best.pt` (`600` iterations, `100%` dual holdout `64/64` & `128/128`, `100%` blind `64/64` on seed `18001`, `max_press = 0.647 mm`, mean/median error `4.94 / 4.85 mm`, `GLB B=1` PASS).
- Simplified collision convex hulls across 13 URDF assets (`robotiq_2f_{85,140}`, `bio_g2_base`, `robotiq_mounting`, `gripper_g2` 6 moving links -> 14 hulls, `lite6_gripper` shell, `lite6_vacuum`, `vacuum_gripper` 33->8, `xarm_mounting_plate` 17->2, `xarm7_link4` 5->4, `camera_stand` 45->15), making all 184 referenced collision STLs watertight, strictly convex, and under Genesis `1.5.0`'s 500-face auto-decimation threshold (max `466 F`), enforced in `tests/robots/test_asset_integrity.py`; updated `assets/manifest.json`.
- Simplified packaging showcase cardboard box (`ufactory/manipulation/packaging/scene.py`) to 5 solid `gs.morphs.Box` primitives and removed `assets/scenes/packaging_showcase/` mesh/texture assets.
- Upgraded the validated simulation reference baseline to `genesis-world==1.5.0` and Python `3.12–3.14` (extended CI matrix to `3.14`; `ruff==0.17.1`), removed the upper version cap on `genesis-world` (`[sim]` requires `genesis-world>=1.4.2`; gated `patch_mesh_decimate` to `< 1.5.0`), removed `torch` from `[sim]`, refreshed `uv.lock` (`genesis-world==1.5.0`, `torch==2.15.0`, `pillow==13.0.0`, dropping `moviepy`), and cleared all 62 legacy CVE ignores from `PIP_AUDIT_IGNORED_VULNS` (`0` known vulnerabilities).

### Fixed

- Fixed `load_runtime_config()` (`ufactory/config/loader.py`) so `task="reach"` no longer inherits G2/Robotiq `constraint_time_constant_s = 0.00125` and merges `tasks/{task}.yaml` overrides after base layers.
- Fixed L2a static verification (`analyze_genesis_internal` in `ufactory/dynamics/analysis.py`) to evaluate net DOF smooth-force balance residual `actual_dof_force ≈ 0` instead of `pd_hold_tau - actual_dof_force`.
- Unified `patch_pyglet_screen` and added `resolve_default_viewer_res` with a `(0, 0) -> (640, 480)` Xwayland/RandR fallback in `ufactory.visualization.viewer`, reused by `examples/rl/reach/realtime_viewer.py`; disabled `ViewerOptions.update_on_setters` during `kinematic_mirror=True`.
- Preserved `emissiveFactor` / `emissiveTexture` alongside metallic PBR materials in `ufactory.visualization.glb.glb_pbr_surfaces`.
- Added stale-state `None` / `force=None` guards around `RigidEntity.get_contacts()` for Genesis 1.5.0 `TrackedCache` semantics in `g2_adapter`, `sim_executor`, `bio_g2_replay`, `dynamics/probe`, and `examples/rl/pick_place/contacts`.

## [0.3.12] — 2026-12-04

### Added

- **Breaking (config `sha256`):** Added identified arm joint dynamics to the five runtime robot configs (`assets/configs/runtime/robots/{xarm5_1305,xarm6_1305,xarm7_1305,uf850,lite6}.yaml`): `arm.dynamics_profile` (default `compensated`) and `arm.dynamics` (`kt_output_nm_per_a`, `profiles.{compensated,raw}.{armature,damping,frictionloss}`, and `domain_randomization` relative ranges, which are validated but not yet applied). `compensated` uses the identified rotor armature and viscous damping with zero Coulomb friction, because the controller compensates dry friction; `raw` adds the identified Coulomb `frictionloss`. `apply_arm_joint_dynamics(...)` (`ufactory.dynamics.calibration`) applies the selected profile in the pick-place and packaging scenes, the robot viewers and both RL environments. Previously Genesis used the URDF `<dynamics>` damping/friction (kept as the upstream `xarm_ros2` baseline) and its default armature of `0.1`. The new fields are part of the runtime config `sha256` (`xarm6` + `gripper_g2`: `f4ecfc73…` → `f2ef50f1…`). The published v0.3.11 Pick & Place checkpoint is therefore refused at load (runtime config hash); both the Pick & Place and Reach checkpoints were retrained under the new dynamics (see Changed).
- Added per-unit dynamics calibration overlays (`ufactory.dynamics.calibration.load_dynamics_calibration`; schema 1, bound to `robot_key` and the full serial number; optional per-joint `armature` / `damping` / `frictionloss`, where `frictionloss` applies only under `raw`) and `--dynamics-profile {compensated,raw}` / `--dynamics-calibration` in the dynamics checks, whose reports now record the profile, the calibration path and `sha256`, and the applied joint armature and damping.

### Changed

- Updated the moving-link (`link1..linkN`) inertials of `xarm5_1305`, `xarm6_1305` and `xarm7_1305` (STL and GLB URDFs) from `xarm_ros2` `HT_BR2` to the official `UJ_BR_2403` parameters for `>= 1305` hardware (moving mass: xArm5 `8.1568 → 8.5270 kg`, xArm6 `9.35164 → 9.6710 kg`, xArm7 `10.4315 → 11.7844 kg`), keeping the unified `Xarm+_P01` `link_base`, and refreshed `assets/manifest.json`. On a bare-flange xArm7 the mean static gravity-torque error of the reference poses fell from `1.47` to `0.15 N·m`. `urdf_sha256` bindings of xArm5/6/7 and composed URDFs change.
- `lite6_visual.glb.urdf` now carries the same `link_base` inertia tensor as `lite6.urdf` (it was zero; no effect on the fixed-base arm).
- Retrained the five Reach checkpoints at `989a5fb` under the new physics (`compensated` joint dynamics, `UJ_BR_2403` inertials; seed `7`, `-B 4096`, `300` iterations) and replaced them on Hugging Face (`UFACTORY-Developer/ufactory_genesis_rl`, `reach/`). Selected checkpoints: `model_250.pt` (xArm5), `model_275.pt` (xArm6) and `model_299.pt` (xArm7, UF850, Lite6). Holdout evaluation (`17000` / `17001`, 512 episodes each): success `97.1–100%` / `97.9–100%`, mean terminal distance `4.23–5.78` / `4.19–5.71 mm`; peak VRAM `1.92–2.56 GB` on an RTX 4060 Ti. Updated the bilingual Reach README benchmark and examples.
- Retrained the `xArm6` + `Gripper G2` Pick & Place RL checkpoint (`C10` recipe, `-B 2048`, `v0.3.12` physics with `compensated` joint dynamics and `UJ_BR_2403` inertials) across a 10-seed benchmark (`seeds 1..10`, up to `1200` iterations): `9/10 (90%)` passed strict blind evaluation and `GLB B=1` replay (`574/576 = 99.65%` combined blind success across passing seeds, `0.00` IK rejects). Replaced `seed-7` on Hugging Face (`UFACTORY-Developer/ufactory_genesis_rl`) with `pick_place/xarm6-pick-place/seed-2/model_best.pt` (early-stopped at `700` iterations): `100%` dual-holdout (`64/64` on seed `17000`, `128/128` on seed `17500`), `100%` (`64/64`) blind evaluation on seed `18002` on both Colab L4 (`max_press = 0.496 mm`, mean/median error `7.55 / 7.28 mm`) and local RTX 4060 Ti (`max_press = 0.339 mm`, mean/median error `7.36 / 7.38 mm`), and `GLB B=1` replay PASS. Updated bilingual Pick & Place README benchmark and inference examples.

### Fixed

- `scripts/gen_kinematics_params.py` skips a unit whose SN model code rules out per-unit kinematics compensation (Lite6 `< 1006`, xArm `< 1304`) with exit code `2` before it picks a file suffix. Previously the auto-filled suffix made the eligibility check raise `ValueError`, or print a misleading "loading it anyway" warning when a matching user YAML existed. `--force` still exports such units.

## [0.3.11] — 2026-11-28

### Added

- Published the pretrained `xArm6` + `Gripper G2` Pick & Place RL checkpoint (`pick_place/xarm6-pick-place/seed-7/model_best.pt`, `C10` recipe, early-stopped at `650` iterations) to Hugging Face (`UFACTORY-Developer/ufactory_genesis_rl`): `100%` dual-holdout (`64/64` on seed `17000`, `128/128` on seed `17500`), `100%` (`64/64`) blind evaluation on seed `18007` (`max_press = 0.477 mm`, mean/median target error `6.98 / 6.14 mm`), and `GLB B=1` replay PASS; across the 10-seed `C10` benchmark (`seeds 1..10`), `8/10` seeds passed strict blind evaluation and `GLB` replay (`508/512 = 99.22%` combined blind success across passing seeds, `0.00` IK rejects). Updated bilingual RL docs with Hugging Face download and inference instructions.

- Added full `vacuum_gripper` (5-cup xArm/UF850) integration to `ufactory-pick-place` (`assets/configs/runtime/grippers/vacuum_gripper.yaml`, `assets/manifest.json`, `VacuumProfileAdapter` with midpoint binary edge deduplication and `shutdown_real`, `--gripper vacuum_gripper` and `--vacuum-hardware-version {1,2}`, 0-DOF `SafetyGate` collision handling), verified end-to-end on real `xArm5` (firmware `v2.8.2`, plug-in hardware version 1, `tcp_offset=[0, 0, 126, 0, 0, 0] mm`, `tcp_load=[0.61 kg, [0, 0, 53] mm]`): 3-cycle IO test (`0.38–0.76 ms` send, `21–22 ms` TGPIO output flip, zero arm drift), `dry-run` / `sdk-sim`, and real empty-grasp `servo_j` (`max_lateness=0.321 ms`) + `servo_cartesian` (`max_lateness=0.596 ms`) with zero deadline misses and zero errors.
- **Breaking (config `sha256`):** Added 6D `gripper.tcp_offset` (`[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]`, matching `xarm-python-sdk` default and UFACTORY Studio) to all runtime robot/gripper YAMLs (`assets/configs/runtime/{robots,grippers}/*.yaml`, refreshed `assets/manifest.json`), unified planning TCP-to-flange conversion and fail-closed real-mode controller TCP consistency validation (`10 mm / 2°`, `ufactory.manipulation.tcp`), decoupled headless `servo_j` compilation in `ufactory-pick-place` and `ufactory-packaging-showcase` from Genesis/`build_scene` via pure-NumPy `ArmIKContext` / `solve_arm_home_q`, and generalized `build_scene` / `TrajKinematicMirror` / `KinematicCarryTracker` to support 0-DOF end effectors (`vacuum_gripper`, `lite6_vacuum_gripper`, and `bare` arm without finger links or gripper DOFs).
- Enabled `--executor servo_j` (`dry-run` / `sdk-sim` / `real`) and real-mode `--visual` kinematic mirror support for `bio_gripper_g2` in `ufactory-pick-place` via generic scene support (`_robot_urdf_for_visual_model`, `gripper_dof_multipliers`, `build_scene(..., home_xy_base=...)`, `drive_for_gap_m`), symmetric mirror multiplier handling (`_set_kinematic_pose`, `gap_m_from_drive`), and empty-grasp carry opt-out (`_mirror_attach_dist_m`) on `xarm6`.
- Added the UFACTORY AI1500 six-axis force/torque sensor asset (`assets/urdf/accessories/ft_sensor_ai1500/`, `+58.6 mm` flange lift, `0.6 kg`, CoM `(0, 0, 22) mm`, multi-material Draco GLB, visual STL, watertight convex hull, and exporter `dev/accessories/ai1500/export_ft_sensor_ai1500.py`), upgraded `assets/urdf/assembly.yaml` to `schema_version: 6` with `ft_sensors` stacking (`xarm5/6/7` and `uf850` flange below optional camera stand, adapter, and end effector), added `--ft-sensor` to `examples/visualization/view_robot.py` and `ft_sensor_ai1500` to `examples/visualization/view_tool.py`, and updated `assets/manifest.json`.
- Added real-robot six-axis F/T sensor control wrapper `ufactory.hardware.ft_sensor` (`XArmFTSensor`, `XArmTransport.ft_sensor()`, validated `FTAdmittanceParams` / `FTForceControlParams` / `FTLoadOffset` / `FTCollisionConfig` / `FTSensorConfigSnapshot` / `FTSensorReading`, fail-closed safety gates with `--confirm-real`, `set_state(0)` mode-activation sequencing, `xarm-python-sdk 1.18.4` SN/version fallback, and guaranteed `mode=0` teardown contexts) and post-install diagnostic CLI `scripts/ft_sensor_check.py` (`enable` / `disable` / `status` / `zero` / `identify-load` / `admittance-test` / `force-test`).
- Added real-controller support for `bio_gripper_g2` in `ufactory-pick-place` (`--mode dry-run / sdk-sim / real --executor servo_cartesian`, gated to `xarm6` via `bio_g2_controller_mode_error` with `servo_j` / `--visual` blocked until generic scene support is added), including runtime overlay [bio_gripper_g2.yaml](assets/configs/runtime/grippers/bio_gripper_g2.yaml), `BIO_GRIPPER_G2_TCP_IN_FLANGE_M`, and `BIO_GRIPPER_G2_GRIPPER_PARAMS`.
- Added `ufactory.grippers.vacuum` (`VacuumGripperAdapter`, `vacuum_io_pins` for hardware versions 1 and 2) and hardware test scripts under `dev/end_effectors/bio_gripper_g2/hardware/` and `dev/end_effectors/vacuum_gripper/hardware/`.

### Fixed

- Fixed two real-hardware `xArm v2.8.2` vacuum-gripper issues discovered on `xArm5`: (1) keep SDK default `sync=True` on `set_vacuum_gripper` because `sync=False` in `MODE_SERVO` drops one of the two back-to-back TGPIO writes (leaving `[1, 1]` energized), while `sync=True` completes in `< 0.8 ms` with 100% reliability; (2) avoid calling `@xarm_wait_until_not_pause`-decorated `set_vacuum_gripper` in `VacuumProfileAdapter.shutdown_real` after `execute_real` enters `state=3` (paused), checking live `get_tgpio_output_digital` first and falling back to raw `arm_cmd.tgpio_set_digital` if suction is still active while paused/stopped.
- Fixed `_update_mirror_entities` in `ufactory/trajectory/mirror_executor.py` for Genesis 1.4.7+ (which replaced `RigidSolver._vgeoms_render_T` / `_geoms_render_T` with `RasterizerContext.rigid_geoms_T(solver, is_visual)`) and Genesis 1.5+ (falling back to `context.update(force_render=True)` when `rigid_nodes` is absent), restoring live `--visual` real-robot mirror rendering.
- Hardened `BioG2Adapter` (`speed_rpm` / `force_percent` validation, `wait=False` and `wait_motion=False` on `set_bio_gripper_g2_position`, sub-0.05 mm command deduplication, and `get_bio_gripper_g2_position` pre-caching in `prepare_real`).
- Added a runtime `<mimic>` fallback in `PinocchioCollisionBackend` (`ufactory/safety/adapters/pinocchio.py`) when Pinocchio `mimic=True` fails on URDFs where a mimic joint precedes its parent joint (such as `bio_gripper_g2`), keeping collision finger symmetry without modifying URDF assets.
- Added `err_warn` and `state` diagnostics when `sdk_sim_feedback` fails before stopping the virtual controller.
- Split the Lite6 `link6` collision mesh into three exact watertight convex hulls (`lite6_link6_col_00..02.stl`: flange body, recessed neck, and side aviation connector; `0.000 mm` surface bloat / `0.000 mm` leak vs `visual/link6.stl`) and updated `lite6.urdf`, `lite6_visual.glb.urdf`, and `assets/manifest.json`. Previously, the single 66-vertex hull bridged across the concave neck and connector steps by up to 1.08 mm, pushing calibrated Lite6 `link4`/`link6` clearance below the 5 mm preflight margin (`4.990 mm` vs `5.539 mm` visual surface) in pick-place and packaging while near-limit contact at `|q5| ≈ 2.16 rad` remains detected.
- `scripts/gen_kinematics_params.py` now identifies the per-unit joint origins from the controller's own forward kinematics instead of copying the register-8 export. The register-8 values were wrong on three models: the xArm5 export uses different frames (its YAML was 0.55–1.15 m off), and UF850 / Lite6 do not compensate the joint-1 tilt in joint 2 (1.92–3.06 mm off). The script reads the zero pose and single-joint sweeps (31–43 read-only `get_forward_kinematics` queries, plus 100 for verification; nothing is enabled or moved), removes the controller TCP offset, and writes the file only if 100 random held-out configurations match within the FK validation limits (1 mm, 0.5°). A non-zero controller world offset is refused. Measured on five arms (2026-11-26): held-out max error 0.07 mm (UF850), 0.42 mm (xArm5, xArm7), 0.43 mm (xArm6), 0.45 mm (Lite6); Pinocchio and Genesis reproduce the same values. The remaining error is the flange centre sitting 38–240 µm off the last joint axis, which joint origins cannot express; the model is exact whenever the last joint is at 0, like the register-8 form. New module `ufactory.kinematics.controller_fk`.

### Changed

- Upgraded `examples/rl/pick_place` to the `C10` seed-stability pure-PPO recipe (`examples/rl/pick_place/{env.py,recipe.yaml,train.py}`, `ufactory/training/pick_place_config.py`): pad-derived flange height limits (`PRE_LIFT_PAD_FLOOR_Z`, `TOUCHDOWN_REF_MARGIN_Z`), finite-horizon timeout handling (`time_outs=False`), zero-penalty outer-margin linear spring envelope (`alpha=0.16`), target-table unclamping ratchet (`unclamping_at_table`), single-episode `touchdown_rewarded` latch, `pre_lift` lift-drive / stall-penalty / `< 15 mm` XY-damping fixes, `std_range: [0.16, 0.65]` guard, and 192-episode dual-validation early stopping (`--eval-start-iteration`), keeping `env_version=3` (70 obs / 4 actions) unchanged.
- Updated the material of the three mounting plates (`assets/urdf/mounts/{xarm,uf850,lite6}_mounting_plate`) in both GLBs (`plate_anodized_aluminum`) and URDFs (`PlateAluminum`) to match the arm end-flange `FLANGE_METAL` (`[0.952941, 0.952941, 0.949020, 1.0]`, `metallic = 0.80`, `roughness = 0.640131`) and refreshed `assets/manifest.json` hashes.
- **Breaking:** Categorized `assets/urdf/` into `robots/`, `end_effectors/`, `cameras/`, `mounts/`, `objects/`, and `accessories/` (created for upcoming linear rails and sensors), keeping `assets/urdf/assembly.yaml` at the root. Updated `ufactory.robots.{registry,assembly,paths}`, `ufactory.grippers.lite6`, `ufactory.simulation.{bio_g2_microplate,bio_g2_model}`, `scripts/gen_kinematics_params.py`, `assets/urdf/assembly.yaml`, `assets/configs/runtime/robots/*.yaml`, `assets/manifest.json`, `.gitignore`, tests, and README links. Source URDF contents and `sha256` digests are unchanged, while composed URDF mesh paths and `sha256` digests change (downstream composed-URDF hash bindings such as safety allowlists, RL checkpoint manifests, and trajectory reports must be regenerated).
- Updated the `link_base` inertial parameters in both UF850 URDFs (`assets/urdf/uf850/uf850.urdf` and `uf850_visual.glb.urdf`) using the SolidWorks mass-properties evaluation of the `Arm850_P01` base assembly (`5.869631 kg`, CoM `(-0.762, -0.044, 117.610) mm`, `Ixx/Iyy/Izz = 0.032711870245 / 0.03295126767 / 0.013458380527 kg·m²`, `Ixy/Ixz/Iyz = 8.0733473e-05 / -0.000343329636 / -1.0328638e-05 kg·m²` in standard URDF negative product-of-inertia convention) and refreshed `assets/manifest.json`. Fixed-base arm joint dynamics are unchanged, while the bare-arm total mass (`16.2434 → 19.844631 kg`) and moving-base inertia match the CAD assembly; `urdf_sha256` bindings of UF850 and composed UF850 URDFs change accordingly.
- Updated `uf850_mounting_plate` (`0.9142 → 1.056 kg`) and `robotiq_mounting` (`0.1097 → 0.118 kg`) URDF inertials to physical measured masses (uniformly scaled over each part's CAD volume with unchanged CoM and geometry) and refreshed `assets/manifest.json`. Measured `lite6_mounting_plate` (`0.2431 kg`) and `xarm_mounting_plate` (`0.3554 kg`) matched simulation and remain unchanged.
- SDK simulation evidence (`schema_version` 2) compares a redundant arm (more than six joints, i.e. xArm7) by end-effector pose instead of joint by joint, because its firmware may resolve the elbow differently from the host IK. Every arm must now also match end-effector rotation within `max_shadow_joint_error_rad`, and the firmware stream must stay inside the joint limits less `joint_limit_margin_rad` (required for a redundant arm, and checked for any caller that passes `joint_lower_rad` / `joint_upper_rad`, as pick-place and packaging do). New evidence fields `max_ee_rotation_error_rad` and `self_motion_allowed`.

## [0.3.10] — 2026-11-25

### Added

- Ported the three official aluminium mounting plates covering all five robot models from `ufactory_mujoco` (`assets/urdf/xarm_mounting_plate/` for `xarm5`/`xarm6`/`xarm7`, `assets/urdf/uf850_mounting_plate/` for `uf850`, and `assets/urdf/lite6_mounting_plate/` for `lite6`).
  - Each plate sits with its top mounting plane at `z = 0`, body spanning `z ∈ [-thickness, 0]` (`8 / 10 / 5 mm`), long edge along `Y`, uniform 6061 aluminium inertials (`0.3554 / 0.9142 / 0.2431 kg`), full-precision Draco GLB under 120 KB, prefixed watertight convex collision prism STLs (`17 / 1 / 1`), and mounting-hole reference frames.
  - Upgraded `assets/urdf/assembly.yaml` to `schema_version: 4` with a `mounting_plates` section; `ufactory.robots.assembly` (`compose_robot_urdf(..., mounting_plate=True)`, `assembly:<ee|bare>[+<accessory>]+mounting_plate[:<visual>]`, `mounting_plates`, `mounting_plate_for`, `compose_standalone_mounting_plate_urdf`) attaches the plate below `link_base` without changing kinematics.
  - Added `--mounting-plate` to `examples/visualization/view_robot.py` (automatically placing the floor plane at `-thickness`) and registered `xarm_mounting_plate`, `uf850_mounting_plate`, and `lite6_mounting_plate` in `examples/visualization/view_tool.py`.
- Real-robot entry points verify the controller model before sending any command: `RealRobotSession` (`dynamics-hardware-check`, `dynamics-sim-collision-check`, `observe-hold-current`), FK/IK verification, and pick-place/packaging `sdk-sim`/`real` (`validate_robot_identity`, which previously compared only the axis count and could not tell xArm6, Lite6 and UF850 apart). A different model is refused; an unreadable or unknown identity prints a warning and trusts `--robot`.
  - New `RobotModelSpec.controller_device_type` (xArm5/6/7 = `5`/`6`/`7`, Lite6 = `9`, UF850 = `12`, as reported by firmware v2.8.x), `ufactory.robots.registry.robot_name_for_controller()`, and `ufactory.hardware.controller_robot_name()` / `verify_controller_robot()`. `robot_name_from_firmware()` keeps its `xarm<dof>` fallback.
- Robotiq 2F-85 and 2F-140 adaptive grippers on the xArm flange (`xarm5`/`xarm6`/`xarm7`/`uf850`, not `lite6`), aligned with Gripper G2.
  - Added the UFACTORY 11 mm xArm-to-Robotiq flange adapter (`assets/urdf/robotiq_mounting/`, OD Ø75 mm, Ø31.5 × 5.6 mm centring boss, B-Rep 6061 aluminium mass `109.7 g`, Draco GLB `33.5 KB` matching the arm end-flange `FLANGE_METAL` PBR, watertight visual STL, 2 convex collision hulls, and xArm/Robotiq mounting-hole reference frames).
  - Rebuilt the outer Ø75 mm cylindrical collar (`z ∈ [3.11, 30] mm`) of `assets/urdf/robotiq_2f_{85,140}/meshes/visual/visual_glb/base.glb` with analytic radial normals (`< 0.03°` error), 30° sharp-edge splitting, zero degenerate triangles (`8,079 / 9,192 → 0`), and uniform satin coated dark metal PBR (`rgba=[0.11, 0.11, 0.12, 1.0]`, `M=0.45`, `R=0.48`), eliminating cylinder shading wrinkles and reducing each `base.glb` to ~49 KB.
  - Upgraded `assets/urdf/assembly.yaml` to `schema_version: 5` with an `adapters` section (`robotiq_mounting`, `flange: xarm`, `tool_lift_m: 0.011`) automatically inserted for `robotiq_2f_85` and `robotiq_2f_140`, and extended `camera_stand.end_effectors` to include both Robotiq grippers (`+3 mm` stand + `+11 mm` adapter = `+14 mm` flange offset; TCPs `173.253` / `245.466 mm` bare, `176.253` / `248.466 mm` with camera stand). Exported `adapters`, `get_adapter`, `compose_standalone_adapter_urdf`, `robotiq_mounting_urdf`, and registered `view_tool.py --tool robotiq_mounting`.
  - Assets `assets/urdf/robotiq_2f_85/` and `assets/urdf/robotiq_2f_140/` (from [Robotiq/robotiq-ros](https://github.com/Robotiq/robotiq-ros) `49167c4`, BSD-3-Clause): movable URDFs with a single drive joint and five mimic joints, Draco GLB visuals, and split convex collision STLs. Both are registered as `end_effectors` in `assets/urdf/assembly.yaml` and compose with camera assemblies and mounting plates (`assembly:robotiq_2f_85+d435+mounting_plate`).
  - Runtime gripper configs `assets/configs/runtime/grippers/robotiq_2f_{85,140}.yaml` (updated `tool_tip_offset_z_m` to `0.1093` / `0.1403` m for the 11 mm adapter); `ufactory.grippers.robotiq` (gap ↔ drive ↔ register mapping), `RobotiqAdapter` (`prepare_real` activates only a fault-free gripper and never calls `robotiq_reset`; `send_real_gap` sends `robotiq_set_position`), and the simulation model, controller and contact-collision backend (`ufactory.simulation.robotiq_*`).
  - Robotiq on a real controller (`--mode sdk-sim` / `real`) is allowed only where it was validated on hardware: pick-place with `robotiq_2f_85` on `xarm6` (`ufactory.grippers.robotiq.ROBOTIQ_CONTROLLER_VALIDATED`). Validation on 2026-11-25 used a real xArm6, firmware v2.8.2, the 11 mm adapter, controller `tcp_offset` (0, 0, 174) mm and `tcp_load` 1.035 kg at (0, 0, 52.3) mm. `sdk-sim` passed, then a real empty-grasp run passed (651 samples, 0 timing misses, max lateness 0.3 ms, lowest gripper point 10 mm above the base plane). Every other combination (packaging, other arms, `robotiq_2f_140`) is refused before connecting (`sim` / `dry-run` only); `sdk-sim` is included because `--confirm-real` lets it physically preposition the arm.
  - `RobotiqAdapter.prepare_real` re-reads the status up to 3 times when it sees `gFLT = 0x09` (no communication for at least 1 s). A real 2F-85 on an xArm6 reported 0x09 on the first poll after idling and 0 from the next poll, so a single read refused every real run. A persistent 0x09, and any other fault on the first read, is still refused.
  - `--gripper robotiq_2f_85|robotiq_2f_140` in pick-place and packaging; `--robotiq-2f-85` / `--robotiq-2f-140` in `examples/visualization/view_robot.py`; standalone `view_tool.py` entries.

### Changed

- Updated the aluminium PBR material of `assets/urdf/{camera_stand,d405,d435,gemini_305}/` (GLBs and URDFs) to match the arm end-flange `FLANGE_METAL` (`[0.952941, 0.952941, 0.949020, 1.0]`, `M=0.80`, `R=0.640131`), keeping front optical glass and `zed_x_nano` unchanged.
- Aligned `assets/urdf/lite6/meshes/lite6/visual_glb/link_base.glb` along `+Z` by `+1.7173 mm` so its bottom mounting plane sits flush at `z = 0` matching `link_base.stl`, collision hulls, and `lite6_mounting_plate`.
- Unified the `link_base` inertial parameters across all six `xArm5`/`xArm6`/`xArm7` URDFs (`xarm*_1305.urdf` and `xarm*_1305_visual.glb.urdf`) using the SolidWorks mass-properties evaluation of the shared `Xarm+_P01` production base assembly (`2.788411 kg`, CoM `(-2.587, -0.269, 103.569) mm`, `Ixx/Iyy/Izz = 0.008738440348 / 0.008801398397 / 0.003241739845 kg·m²`, `Ixy/Ixz/Iyz = -1.7243198e-05 / -0.000169824247 / -4.797104e-06 kg·m²` in standard URDF negative product-of-inertia convention) and updated `assets/manifest.json`. Fixed-base arm joint dynamics are unchanged, while total arm masses (`xArm5`: `10.945211 kg`, `xArm6`: `12.140051 kg`, `xArm7`: `13.219911 kg`) and moving-base inertia are now physically consistent; `urdf_sha256` bindings of xArm5/6/7 and composed URDFs change accordingly.
- Safety preflight no longer checks collision pairs inside the flange subtree: the flange link, camera stand, cameras, and end effector (`PinocchioCollisionBackend(tool_root_link=config.robot.ee_link)` in `build_manipulation_backends`). Their relative poses depend only on the gripper drive, not on the arm trajectory, so checking them against the 5 mm margin at every sample protected nothing and rejected every Robotiq 2F-85 program (open outer/inner knuckles are 4.06 / 4.34 mm apart). A closed gripper's touching fingers would likewise have been flagged. Pairs between these parts and the arm or the environment are still checked. The new `tests/robots/test_tool_internal_clearance.py` sweeps the full stroke of every end-effector / accessory combination and allows only the designed contacts: the four-bar finger pins and fingers touching when closed. The configured pair lists this made redundant are gone (see Removed).
- The Lite6 finger-root pair `[uflite_finger1_0, uflite_finger2_0]` moved from `safety.excluded_geometry_pairs` (`assets/configs/runtime/safety/robots/lite6.yaml`, deleted) to `gripper.excluded_geometry_pairs` in `assets/configs/runtime/robots/lite6.yaml` (`GripperProfile.excluded_geometry_pairs`). Its only remaining consumer is Genesis physics (`apply_collision_geometry_filters` in the pick-place and packaging scenes and the viewers): the two root boxes touch when the gripper closes fully. Safety preflight no longer reads it.
- `RealRobotSession(ip, robot_key=..., home_qpos=...)` now requires `robot_key` and derives `dof` from the robot profile; the `dof` argument is removed.
- `tests/hardware/` is model-agnostic. `test_xarm6_real.py` is now `test_real_robot.py`: it reads the robot model from the controller at `XARM_IP` and uses `XARM_ROBOT` only as a manual fallback. Shared mocks live in `tests/hardware/conftest.py`, DOF slicing is covered for 5/6/7 axes against the SDK's 7-slot joint readback, and `test_hold_observe.py` uses explicit synthetic limits instead of the Lite6 profile.
- Test modules no longer import the root `conftest` as a module (`from conftest import PROJECT_ROOT`); each computes `PROJECT_ROOT` locally, so a nested `conftest.py` can no longer shadow it.
- Fast coverage now measures `ufactory/hardware/*`.
- `ufactory.hardware.xarm` error messages refer to UFACTORY Studio.

### Removed

- `robot.adjacent_collision_pairs` (`RobotSpec.adjacent_collision_pairs`; finger / inner-knuckle four-bar pins of Gripper G2 on xArm5 / xArm6 / xArm7 / UF850 and of the Robotiq 2F-85 / 2F-140 overlays), `SafetyPolicy.excluded_geometry_pairs`, and the `adjacent_link_pairs` / `excluded_geometry_pairs` arguments of `PinocchioCollisionBackend`. Every configured pair lay below the flange, which preflight already skips: across the 13 robot x gripper runtime configurations, bare and with the camera stand + D435, preflight checks the same 26,974 geometry pairs before and after. Runtime configuration hashes of all robots change; RL artifacts recorded before 2026-11-23 already no longer match (`278d178` changed the robot `urdf` fields).
- `ufactory.hardware.prepare_gripper_g2_for_motion` (no callers; real Gripper G2 preparation is `G2Adapter.prepare_real`), `ufactory.hardware.xarm.prime_servo_cartesian` (no callers), and the ignored `retries` argument of `prepare_arm_for_motion`.

### Fixed

- Simulation start poses are solved to micrometres (`ufactory.kinematics.genesis.solve_home_ik`, used by the pick-place `build_scene` and the packaging showcase). Genesis IK stops inside its default tolerances (0.5 mm, 5 mrad), and the pick-place home of the Robotiq 2F-140 came out 0.445 mm off on xArm5 / xArm6. The program's first MoveL starts from the exact home point, so preflight read the step as 1.40 m/s² against the 0.8 m/s² Cartesian limit and refused `--mode sim --executor servo_cartesian`. The default solve still picks the joint branch; a second single-sample solve from its result refines it to 1 µm / 0.01 mrad and fails if the position residual stays above 10 µm (orientation keeps Genesis's default 5 mrad bound: a calibrated 5-axis xArm5 cannot always reach exactly gripper-down). Start joint angles move by at most 1.85e-3 rad (xArm6 + 2F-85 / G2: 1.4e-4 rad). `dry-run`, `sdk-sim` and `real` `servo_cartesian` runs were unaffected: they take the start pose from Pinocchio IK. The Genesis compatibility check now also requires `max_samples`, `pos_tol` and `rot_tol` on `RigidEntity.inverse_kinematics`.
- Gripper gap interpolation (`ufactory.trajectory.profile.gap_lspb_samples`) is clipped to the segment's own endpoints. Float round-off could overshoot them (0.022 + 0.063 = 0.08500000000000005), above the Robotiq 2F-85 open gap of 0.085 m, and the real gripper adapter's range check aborted a real pick-place run on its release command, leaving the arm at the place pose without retreat or return-home.
- IK verification (`examples/kinematics/verify_ik.py`) drew target joint angles from ±0.8 rad on every joint, beyond xArm5's J3 upper limit (0.192 rad). Controller FK still returned those poses, which no in-limit IK solution reaches, so 7 of 10 samples failed on a real xArm5. Targets now stay within both the joint limits and ±0.8 rad (`ufactory.kinematics.validation.sample_ik_case()`).

## [0.3.9] — 2026-11-24

### Added

- Added the UFACTORY 3 mm camera stand (`assets/urdf/camera_stand/`, 48 g) and four depth cameras that mount on it: Intel RealSense D405 (`d405`, 58 g) and D435 (`d435`, 75 g), Orbbec Gemini 305 (`gemini_305`, 68 g) and Stereolabs ZED X Nano (`zed_x_nano`, 75 g).
  - Each part has a Draco GLB under 0.5 MB with housing and glass PBR materials, an inertial, box collisions (stand: 45 convex 2D prisms), mount and hole frames, and an uncalibrated OpenCV `<camera>_optical_frame`.
  - On the stand every camera looks along flange +Z with its top towards flange +X. The ZED X Nano uses its rear 20 × 20 mm 4 × M3 pattern, and its GMSL2 connector passes through the stand opening.
- `assets/urdf/assembly.yaml` schema 3 adds `spacers` (`camera_stand`: `flanges: [xarm, lite6]`, `tool_lift_m: 0.003`, fits bare arm, `gripper_g2`, `vacuum_gripper`, `lite6_gripper`, `lite6_vacuum_gripper`) and `cameras`.
  - `compose_robot_urdf(robot, end_effector, accessory=...)` mounts the stand (and camera) on the flange. The end effector, or the arm's `link_eef` when present, moves 3 mm along flange +Z, so tool TCPs move 3 mm. `end_effector=None` composes a bare arm with an accessory.
  - Assembly references take `assembly:<end_effector>+<accessory>[:visual]` and `assembly:bare+<accessory>`.
  - New exports: `accessories`, `spacers`, `cameras`, `resolve_accessory`, `supported_accessories`, `supports_accessory`, plus `RobotModelSpec.supports_accessory()` / `supports_camera_stand`.
- `robot_visual_glb_urdf(..., accessory=...)` and `view_robot.py --camera {camera_stand,d405,d435,gemini_305,zed_x_nano}`.

### Changed

- Rebuilt the Gripper G2 locating pin in `assets/urdf/gripper_g2/meshes/visual/visual_glb/base.glb` and `visual/base_link.stl` as a watertight analytic rounded cylinder (`r = 2.98 mm`, 2.00 mm dome fillet to `z = -4.50 mm`) with a 1.00 mm × 2.00 mm flathead slot at the STEP orientation (`-7.04°`), and rebuilt the centring boss, mounting flange, and +Y connector cover as analytic OpenCASCADE B-Rep solids (`OCP`).
- Split the Gripper G2 motor bearing cover between the fingers (`机械手轴承盖 A1`) and its four M3×8 countersunk screws in `visual_glb/base.glb` from the white housing into a matte black anodized aluminium material (`baseColor = [0.12, 0.12, 0.125, 1.0]`, `metallic = 0.80`, `roughness = 0.62`).
- Split the inner finger pads in `assets/urdf/gripper_g2/meshes/visual/visual_glb/{left,right}_finger.glb` (320 triangles each, geometry unchanged) into a separate white translucent silicone PBR primitive (`baseColor = [0.92, 0.92, 0.90, 0.75]`, `alphaMode = "BLEND"`, `metallic = 0.0`, `roughness = 0.30`).
- Consolidated the three standalone gripper viewers (`view_gripper_g2.py`, `view_bio_gripper_g2.py`, `view_lite6_gripper.py`) into `examples/visualization/view_tool.py --tool {gripper_g2,bio_gripper_g2,lite6_gripper,vacuum_gripper,lite6_vacuum_gripper}` (all mounted with the flange up and tool tip down; `compose_standalone_end_effector_urdf()` resolves standalone visuals such as `lite6_vacuum_gripper`).
- Simplified `ufactory.robots.assembly` and `robot_visual_glb_urdf()` to always compose per-link movable gripper visuals (`assembly:<end_effector>[+<accessory>][:<visual>]`, dropping the `gripper_visual="static"` overlay mode). In `examples/visualization/view_robot.py`, `--gripper-demo` no longer requires `--movable` (kept as a compatibility no-op).
- Composed URDFs without an accessory are byte-identical to 0.3.8. `validate_assembly()` now returns `EndEffector | None`. `AssemblyRef.end_effector` may be `None` and gains an `accessory` field.

### Removed

- Deleted the three separate standalone gripper viewers (`examples/visualization/view_gripper_g2.py`, `view_bio_gripper_g2.py`, `view_lite6_gripper.py`), replaced by `examples/visualization/view_tool.py`.
- Moved the three redundant whole-gripper static overlay GLBs (`gripper_g2/meshes/visual/gripper_g2_static.glb`, `bio_gripper_g2/meshes/visual/bio_gripper_g2_visual.glb`, and `lite6_gripper/meshes/visual/lite6_gripper_static_link6.glb`, 855 KB total) out of the public `assets/urdf/` tree into Git-ignored `dev/end_effectors/legacy_static_glbs/`, and removed `static_visual` entries from `assets/urdf/assembly.yaml` and `assets/manifest.json`.

## [0.3.8] — 2026-11-24

### Added

- Added runtime URDF assembly (`ufactory.robots.assembly`): `compose_robot_urdf(robot, end_effector, visual="glb"|"stl", gripper_visual="movable"|"static")` composes the arm URDF, an end-effector part URDF, and the mount table in `assets/urdf/assembly.yaml` into one deterministic URDF under the Git-ignored `.cache/ufactory/urdf/composed/` (relative mesh paths, content-addressed names, atomic writes). Also exports `supported_end_effectors`, `parse_assembly_ref`, `resolve_robot_urdf`, and `validate_robot_urdf`.
- Runtime configurations and `robot_urdf()` accept assembly references `assembly:<end_effector>[:<visual>[:<gripper_visual>]]` in place of a URDF file name.

### Changed

- Robot runtime configurations now reference assemblies: xArm5/6/7 and UF850 use `assembly:gripper_g2`, Lite6 uses `assembly:lite6_gripper:stl`. `PICK_PLACE_URDF` is `assembly:gripper_g2:stl`. Composed URDFs are physically identical to the removed static files (Genesis link poses, mass matrices and self-collision pairs, Pinocchio frames and CRBA). Their bytes, and therefore `urdf_sha256` bindings in safety approvals, reports and pick-place evaluations, differ from the old files.
- `robot_visual_glb_urdf()` keeps its flags but composes at runtime. `RobotModelSpec` drops the per-combination file name fields; `supports_*` are now properties backed by `assembly.yaml`.
- The Lite6 vacuum gripper GLB assembly now carries the real part (`0.14 kg`, `link_tcp`) instead of a massless overlay link.
- `assets/urdf/assembly.yaml` schema 2 adds a `flanges` table: `xarm` (xArm5/6/7, UF850; PCD 50 mm, 4 × M6, Ø6 locating pin at −Y) and `lite6`. Each end effector names its `flange`, which decides the compatible robots, and has one optional `mount` shared by every robot on that flange. `EndEffector.mounts` is replaced by `flange` and `mount`.
- `stl_materials` in `assembly.yaml` now also colours `stl_visuals` that carry no material. It used to apply only where the collision geometry stands in for the visual.
- xArm meshes are unified on the xArm6 files.
  - xArm5 is an xArm6 with the J4 module replaced by a fixed aluminium key, so every xArm5 link now references xArm6 meshes. link3 carries xArm6 link3 plus link4, placed at J4 = 0. link4 and link5 use xArm6 link5 and link6.
  - xArm7 references the xArm6 base and flange link.
  - Kinematics, inertials, and link and joint names are unchanged. xArm5 now has 22 collision hulls (was 19). Its self-collision pairs match xArm6's with J4 locked.
  - The bytes of the xArm5 and xArm7 URDFs change, and with them the `urdf_sha256` bindings of every model built from them. The xArm6 URDF bytes do not change.
- `view_bio_gripper_g2.py` shows the gripper as mounted on an arm at home: adapter flange up, TCP down (base link turned 180° about X). It used to stand on the adapter flange with the fingers up. `run_standalone_gripper_viewer` takes `base_pos` / `base_quat` for this. The Gripper G2 and Lite6 gripper viewers keep their orientation.

### Fixed

- Bio Gripper G2 mount: the four per-robot mounts came from a fit that paired the adapter's M6 screw tips with the flange locating-pin hole and the tool connector. They left the adapter 2.2–4.6 mm off-centre and 2.5–3.3 mm inside the flange face. A single yaw-only mount now centres the adapter on the flange face, with the adapter's M6 through-holes over the 135°/225° M6 holes (< 0.04 mm). The GLB's 0.25° tilt is not compensated, because it would make TCP-down poses unreachable on xArm5 and near-singular on xArm6. This moves the TCP in the flange frame from (159.7–162.0, −1.9–0, 54.2–55.0) mm to (157.6, 0.0, 57.5) mm. The visual fingertips land 157.9/158.5 mm from the flange axis (CAD 157.5 mm).
- Bio Gripper G2 collision hulls are rebuilt from the G2 visual GLBs.
  - Fingers: the old hulls came from the G1 template finger, a 6 mm wedge rod. Its gripping face ran from finger x −9 to 85 mm, and its tip reached about 169 mm from the flange axis, 11 mm past the G2 fingertip.
  - Each finger now has five hulls: pad inner layer, pad outer walls, rod, knuckle plate and knuckle block. The gripping face (`convex_0`, still the first collision element) stays on the 71 mm closed-gap plane and covers the G2 pad (finger x 33–76 mm, z 11–29 mm). The hull tip matches the visual fingertip.
  - Base: the hull sat 2.5 mm toward the flange. It is rebuilt from the GLB above the adapter face.
- The Bio G2 home pose is now defined as a grasp-point pose: `HOME_GRASP_XYZ_M = (0.36, 0, 0.148)`, rpy (180°, 0, 0). The flange home is derived from the mount. This replaces `HOME_FLANGE_XYZ_M` / `HOME_FLANGE_RPY_DEG`, whose −0.404582° yaw compensated only the old xArm6 mount.
- xArm bases now all use the production base (version A: flat top at 150.35 mm, body Ø95.4). The xArm6/xArm7 GLB visuals, and the xArm5 STL visual and collision hulls, used to show a prototype base (version B: body Ø98.0, a Ø57.8 disc rising to 152.55 mm into link1).
- The xArm5 flange link (link5) GLB was a copy of the xArm6 link6 GLB shifted 1.0 mm off the flange axis, and its STL had no holes. It now uses the xArm6 link6 meshes.
- The Bio G2 collision audit (`ufactory.simulation.bio_g2_collision.audit_collisions`) now detects self-collisions. Before, it never reported a self-penetration, and its `min_distance_mm["self"]` was always 0. Two defects caused this:
  - It removed collision pairs while iterating over them, which skipped a pair after each removal and left 36–52 joint-neighbour pairs per robot.
  - It measured robot hulls as triangle meshes, and Coal reports two intersecting meshes as 0 rather than a negative depth.
  - Pairs are now selected up front, and robot hulls, which are all convex, are checked as convex shapes with signed distances. As a side effect, table and nest penetration depths now cover the whole hull (16.1 mm where 14.8 mm was reported before).
- The standalone gripper viewers (`view_bio_gripper_g2.py`, `view_gripper_g2.py`, `view_lite6_gripper.py`) no longer flicker at startup. They opened the window when the scene was built, so black or undefined frames reached the screen. They now warm up for three steps and open it through the deferred viewer, as `view_robot.py` does, which presents only complete frames. Headless runs are unchanged.
- The Bio Gripper G2 adapter plate in `bio_gripper_g2_base.glb` and `bio_gripper_g2_visual.glb`:
  - It showed two 5 mm studs on its face. The export included the two M6 countersunk mounting screws in the 135°/225° holes, with their tips past the contact face. The real part has through-holes there, and the screws are removed (2 × 6592 triangles). When the gripper is on an arm, the screw tips sat inside the flange, so only the empty countersinks under the plate's overhang show the change.
  - It looked faceted. Its curved faces were exported as twisted flat facets, with normals up to 25–85° off:
    - the Ø75.2 mm rim (1 mm chamfers on both edges), up to 1.1 mm off the circle;
    - the two lugs on the rim: an R 8 mm arc around the lug screw, a straight flank and two concave fillets (R 13.3 and R 4.7 mm) into the rim, with the same chamfers, up to 1.2 mm off;
    - the Ø31.9 mm centre bore (1 mm chamfers on both edges), up to 1.1 mm off;
    - the four Ø6.26 mm countersunk M6 holes, up to 0.5 mm off;
    - the two countersunk holes in the lugs (Ø14.0 mm at the contact face) and the Phillips screws in them (head Ø11.4 mm), up to 0.8 and 1.1 mm off;
    - the stepped locating-pin hole at −90°: a 0.2 mm entry chamfer, a Ø5.09 mm counterbore to a step 3 mm deep, and a Ø2.08 mm hole through to the top, up to 0.95 mm off. Its export was so coarse that the small hole showed as a slit, so its walls are regenerated from the profile.
  - These faces now lie on their analytic shapes within 0.015 mm, with analytic normals.
  - The contact face and the plate top now stop at each hole's round edge. Once the holes were round, sliver triangles that filled seams at the old polygonal edges reached up to 0.16 mm into them. On the contact face, one cut straight across 37° of the +45° M6 hole's edge. These triangles are cut back to the edge.
  - All other vertices are unchanged. Triangle counts drop by about 1.5k further after the screw removal, because the pin-hole walls need fewer triangles. The base collision hull is not rebuilt; the rounded rim lies up to 0.25 mm outside it.
- The Gripper G2 base, synced from ufactory_mujoco 0.1.3 (commit `183e1b7`):
  - Collision: the base collided as its visual mesh, 420 open shells, which Genesis wraps in a single convex hull of 638.7 cm³. It now collides as ufactory_mujoco's 10 convex hulls (`base_link_col_00`–`09`, byte-identical, 353.2 cm³ together). Below the flange face only the centring boss and the locating pin have hulls. As before, no finger or knuckle touches the base over the full stroke.
  - Visual: the Ø6 locating pin at (0, −25) mm was a coarse prism reaching r = 3.32 mm, and 148 vertices sat 4.8–11.5 µm below the flange face. In `visual_glb/base.glb` and the base STL, 42 pin vertices are moved in to r = 2.98 mm and the 148 vertices onto the face. Topology is unchanged, and the GLB keeps its Draco settings (`-qp 16 -qn 10 -cl 10`). `gripper_g2_static.glb` has no pin and is unchanged.
  - The base STL moves from `meshes/collision/base_link.stl` to `meshes/visual/base_link.stl`. `visual="stl"` shows it through a new `stl_visuals` entry instead of the collision hulls.
  - The bytes of the part URDF change, and with them the `urdf_sha256` bindings of every composed Gripper G2 model.
- The Gripper G2 flange showed in the housing's white, because `visual_glb/base.glb` was one white primitive. The GLB is now split by CAD body into three primitives:
  - the flange, centring boss and locating pin use the xArm / UF850 flange material (anodised aluminium);
  - the +Y connector cover is black like the fingers (UFACTORY's contact-type cover for XX1305 and UF850 arm ends);
  - the housing stays white.
  - Geometry is unchanged: points move by less than 1 µm, from the per-part Draco quantization. `visual="stl"` still shows the base in one colour.

### Removed

- Removed the 27 static arm + end-effector URDFs (`*_g2_visual.urdf`, `*_g2_movable_visual.urdf`, `*_bio_gripper_g2_*visual.glb.urdf`, `*_vacuum_gripper_visual.glb.urdf`, `xarm6_with_gripper.urdf`, and the six Lite6 combinations including the duplicate `lite6_gripper_reversed_movable_visual.glb.urdf`) and the unused templates `gripper_g2.urdf`, `lite6_gripper.urdf`, `vacuum_gripper_stl.urdf`, and `lite6_vacuum_gripper_collision.urdf` (48 → 17 URDF files). The vacuum gripper's raw visual STL is used by `visual="stl"`.
- Removed 38 duplicate xArm mesh files: all of `assets/urdf/xarm5/meshes/` (31), and the xArm7 `link_base`/`link7` visuals and hulls (7).
- Removed the unused nominal calibration files `assets/urdf/{lite6,uf850,xarm5,xarm7}/kinematics/default/*_default_kinematics.yaml`. They repeated the URDF joint origins exactly, and nothing loaded them. Per-unit calibration is still read from `kinematics/user/`.

## [0.3.7] — 2026-11-18

### Changed

- Moved the trajectory-controlled pick-place and box-packing examples under `examples/simulation/` (`examples/simulation/pick_place` and `examples/simulation/packaging`) with bilingual simulation index guides, keeping `examples/visualization` and `examples/kinematics` as independent top-level entries.
- Raised the Genesis World reference baseline and `[sim]` extra upper bound to **1.4.7** (with Quadrants **1.4.0**, `coacd` **1.0.14**, `pygel3d` **0.8.2**, `mujoco` **4.0.0**, and `pip` **26.3** in `uv.lock`; minimum stays **1.4.2**, with `1.4.2` to `1.4.6` emitting one unvalidated-baseline warning).
- Moved `BioG2PickPlaceSimulation` `set_sol_params()` calls after `scene.build()` for Genesis 1.4.7 compatibility, and changed `CONSTRAINT_TOLERANCE` to `None`.
- Refactored Bio Gripper G2 simulation to symmetric split-finger actuation and symmetric modal feedback (`0.5 * (qr - ql)`) with mild mimic impedance `(0.95, 0.98)`, aligned `finger_force_n()` with the official 5-point linear force curve (`4–20 N`), switched default precision to `precision="32"`, and decoupled the IK solver target (`10 μm`) from the hard acceptance limit (`0.1 mm`).
- Replaced `ufactory.simulation._support_field_fix` (`patch_support_field_direction_cell`) with the read-only `require_gpu_fp64_support` guard in `ufactory.simulation.compat`, keeping `cpu + "64"` enabled while rejecting `gpu + "64"` until upstream Genesis restores the lower-bound SupportField azimuth wrap near `-π`.
- Updated `PIP_AUDIT_IGNORED_VULNS` in `ufactory.quality.project_check` with three `pillow 11.3.0` advisories (`CVE-2026-128066`, `CVE-2026-128067`, `PYSEC-2026-4363`) blocked by Genesis/MoviePy's `pillow<12.0` constraint.

### Removed

- Removed `ufactory/simulation/_support_field_fix.py` and `tests/simulation/test_support_field_wrap_gpu.py`.

## [0.3.6] — 2026-10-29

### Changed

- Updated `examples/rl/pick_place` to sample initial cube positions uniformly at random in `x ∈ [300, 500] mm`, `y ∈ [-200, 200] mm` (`SPAWN_XY_LOWER = (0.300, -0.200)`, `SPAWN_XY_UPPER = (0.500, 0.200)`) with a fixed target at `(300, 300) mm`, added `spawn_xy_lower` / `spawn_xy_upper` to the pick-place runtime environment contract, computed horizontal drag and transport potential shaping relative to each episode's actual spawn `init_obj_pos`, updated `PickPlaceExpert` and `evaluate.py`'s CPU-deterministic `make_spawns()` generator across the full workspace envelope, and refreshed the bilingual guides (`examples/rl/pick_place/README.md`, `README_zh.md`).
- Decoupled bare-arm `reach` runtime configurations and checkpoint contract validation from gripper parameters: `load_runtime_config(..., task="reach")` sets `gripper = None`, and `_REACH_RUNTIME_ENV_CONTRACT_KEYS` validates the 21 Reach-specific environment and solver parameters without coupling to the global `runtime_config_sha256`.
- Upgraded transitive `msgpack` from `1.2.1` to `1.2.4` in `uv.lock` (resolving `CVE-2026-114613`) and added two new `pillow 11.3.0` advisory aliases (`PYSEC-2026-4327`, `PYSEC-2026-4332`) to `PIP_AUDIT_IGNORED_VULNS`.

### Fixed

- Recalibrated Gripper G2 meshes, URDF kinematics, and runtime TCP offsets against the official SolidWorks STEP assembly (`Gripper G2 AG1200 20250710.STEP`):
  - Rebuilt all 8 Draco-compressed visual GLBs (`501.0 KB` total across 7 movable links, `386.8 KB` static assembly) and 7 collision STLs under `assets/urdf/gripper_g2/meshes/` directly in their canonical flange/joint reference frames, eliminating legacy G1 housing mix-ups and centroid-fit visual offsets (`0.00000 mm` axial error and `<= 0.00044 mm` opening error across all 85 poses `0–84 mm`).
  - Updated all 11 standard Gripper G2 URDFs (`drive_joint` and `right_outer_knuckle_joint` Z `0.059098` → `0.0606 m`, `left/right_inner_knuckle_joint` Z `0.074098` → `0.075602 m`, `joint_tcp` Z `0.172` → `0.1735 m`) and zeroed residual `<visual><origin>` offsets on `xarm5` and `xarm7` G2 combo URDFs.
  - Updated `gripper.tool_tip_offset_z_m` from `0.1011` to `0.1026` across `assets/configs/runtime/robots/{xarm5_1305,xarm6_1305,xarm7_1305,uf850}.yaml`.

## [0.3.5] — 2026-10-27

### Added

- Extended `examples/rl/reach` across all five bare-arm models (`xarm5`, `xarm6`, `xarm7`, `uf850`, and `lite6` via `REACH_RL_ROBOTS`), with per-robot runtime overlays (`assets/configs/runtime/tasks/robots/*_reach.yaml`), dynamic `3 * dof + 6` observation and `dof` action dimensions in `ReachEnv` (`XArm6ReachEnv` kept as a compatibility alias), `--robot` CLI selection, automatic robot inference from saved checkpoint `config.yaml`, and subprocess peak GPU memory sampling (`process_memory_mib`) in `run_experiments.py`.
- Published pretrained Reach checkpoints (`model_299.pt` with SHA-256 manifests and repo-relative `robot.urdf_path`) for all five robots to Hugging Face (`UFACTORY-Developer/ufactory_genesis_rl`) and documented one-command `hf download` instructions and RTX 4060 Ti (8 GB) benchmark tables (`num_envs = 4096`, peak VRAM `1.82–2.60 GB`, training time, and dual held-out evaluation pass rates).

### Changed

- Unified the default initial joint configuration (`arm.default_qpos_rad`) across all five Reach robot configs to the analytical IK solution for flange TCP `(0.30, 0.00, 0.30) m`, `RPY = (180°, 0°, 0°)`.
- `examples/rl/reach` realtime viewer now auto-detects screen resolution via `try_get_display_size()` when `ViewerOptions.res` is unset instead of hardcoding `1280x720`.
- Upgraded six transitive dependencies in `uv.lock` to resolve 15 vulnerability advisories: `certifi` (`2026.7.22` → `2026.10.23`), `filelock` (`3.29.7` → `4.2.4`), `gitpython` (`3.1.59` → `3.2.1`), `setuptools` (`83.0.0` → `84.2.1`), `urllib3` (`2.7.0` → `2.8.0`), and `werkzeug` (`3.1.8` → `3.1.9`).
- Updated `PIP_AUDIT_IGNORED_VULNS` in `ufactory.quality.project_check`: added 36 `pillow 11.3.0` advisories whose upstream fix requires `pillow>=13.0.0` (blocked by `genesis-world 1.4.5` → `moviepy 2.2.1` requiring `pillow<12.0`; `ufactory` does not import `PIL` or parse untrusted images/PDFs) and removed three stale ignore IDs (`PYSEC-2026-196`, `PYSEC-2026-3447`, `PYSEC-2026-2689`) already resolved by locked versions.

## [0.3.4] — 2026-10-26

### Changed

- Set the Genesis World reference baseline to **1.4.5** (minimum stays **1.4.2**; 1.4.2 to 1.4.4 emit one unvalidated-baseline warning). The lock file pins Genesis 1.4.5, trimesh 5.2.0, and zstandard 0.25.0.
- Capped Genesis World at **1.4.5**: the `[sim]` extra requires `genesis-world>=1.4.2,<=1.4.5`, and `require_genesis_version` rejects newer releases (including post and dev builds) with `GenesisCompatibilityError` instead of warning.
- The `[sim]` extra keeps `trimesh>=4.8.2`, matching the minimum supported Genesis 1.4.2; Genesis 1.4.5 itself requires `trimesh>=5.0.0`.
- The `[rl]` extra now requires `rsl-rl-lib>=5.4.2,<6` and declares `tensordict>=0.7.0`, which `examples/rl` imports directly.
- Bio Gripper G2 microplate simulation now uses the shared `require_genesis_runtime` check instead of requiring exactly `genesis-world==1.4.4`.
- Documented why `torch==2.10.0` is pinned (validated baseline; last PyPI default CUDA 12.x build) and how to install another build of the same version (`+cu126`, `+cu130`, `+cpu`) before `.[sim]`.
- `project-check` lock audit also ignores `PYSEC-2025-194`, the alias of the already ignored `CVE-2025-3000` (torch 2.10.0, `torch.jit.script`, not used).
- GitHub Actions CI (`project-check fast`) now runs across a Python `3.12` and `3.13` matrix.
- Rechecked three Genesis 1.4.4 behavior notes under 1.4.5 and updated them to `1.4.4/1.4.5`: Reach default-pose hold error (max 4.5 mrad), packaging showcase one-tick G2 release (`test_packaging_physics_grasp_and_drop_regression` passes), and xArm 5 pose `[90, -90, -60, 160, -90]°` (no false self-collision, J4 not saturated).

### Fixed

- `packaging` moved from the `[sim]` extra to the core dependencies. `ufactory.simulation.compat` imports it at module level, so `dynamics-hardware-check`, `dynamics-sim-check`, and `ufactory.visualization` failed with `ModuleNotFoundError` in a clean environment installed with only `.[real]` or no extras.
- Worked around a Genesis 1.4.5 SupportField regression (commit `375fd7eb`): for directions with azimuth just above -π the cell index underflows to -1 and reads the previous geom's support table or the wrong chart, producing false penetrations (the Bio G2 microplate was launched off the nest during reset). `require_genesis_runtime` replaces `_func_direction_cell` with a copy that restores the lower-bound wrap, only when the installed source matches the known 1.4.5 implementation; 1.4.4 and older are untouched.
- Worked around a Genesis `Mesh.decimate` ordering bug (`patch_mesh_decimate` in `ufactory.simulation.compat`): `Mesh.decimate` checked `len(faces) > decimate_face_num` before calling `process(validate=True)`, so when degenerate-face removal dropped a mesh from just above 500 faces to below 500 (e.g. `vacuum_gripper` `hull_012_cup_01.stl` going from 504 to 499 faces with SciPy 1.18.1), `fast_simplification.simplify` raised `ValueError: target_count must be less than the number of faces`.
- `tests/simulation/test_support_field_wrap_gpu.py` now writes its subprocess probe script to a temporary `.py` file instead of passing `-c`, because Python 3.12 does not populate `linecache` for `<string>` and `@qd.kernel` requires `inspect.getsourcelines`.

### Removed

- Removed `requirements.txt`; `pyproject.toml` extras (`pip install -e ".[sim]"`) are the only dependency declaration.

## [0.3.3] — 2026-10-23

### Added

- Added calibrated Bio Gripper G2 dynamics (`0.79 kg` total mass and link inertias, 5 watertight convex collision meshes, virtual-work drive conversion `F_drive = 2 * F_finger`, and a ramp-limited conditional-integral controller with `41.67–333.33 mm/s` per-finger speed and `40 N` drive limit), the SBS 96-well microplate asset (`assets/urdf/microplate/`, BSD-3-Clause attribution in `NOTICE`), and multi-robot microplate pick-and-place simulation (`xarm5`, `xarm6`, `xarm7`, `uf850`) supporting both `servo_cartesian` (default) and `servo_j` with a shared flange home pose and 0.4 s quintic/SLERP transitions.
- Added static Vacuum Gripper assets for the xArm series (`xarm5`, `xarm6`, `xarm7`) and `uf850` under `assets/urdf/vacuum_gripper/` (`0.61 kg` mass, CoM `[0, 0, 0.053] m`, TCP `[0, 0, 0.126] m`, Draco visual GLB, and 33 region-split watertight convex collision hulls), combo URDFs (`*_vacuum_gripper_visual.glb.urdf`), `vacuum_gripper_urdf()`, `robot_visual_glb_urdf(..., with_vacuum_gripper=True)`, and `view_robot.py --vacuum-gripper`.
- Added dedicated bilingual task guides under `examples/pick_place/` (`README.md`, `README_zh.md`) and `examples/packaging/` (`README.md`, `README_zh.md`).

### Changed

- Updated Lite6 Gripper pneumatic binary open/close dynamics and runtime configuration (`arm.kv: [300.0, 300.0, 200.0, 4.0, 8.0, 4.0]`, gripper `kp: 700.0, kv: 20.0, force_lower_n: -3.0, force_upper_n: 3.0`), driving only the active `finger_joint1` via `configure_lite6_gripper_drive` while `finger_joint2` follows passively, and setting `LITE6_GRIPPER_CONTACT_HOLD_BIAS_GAP_M = 0.018 m`.
- Updated gripper open/close viewer demos (`view_robot.py --gripper-demo`, `view_gripper_g2.py`, `view_bio_gripper_g2.py`, `view_lite6_gripper.py`) to close immediately on start and hold for 0.5 s after reaching each endpoint before toggling, and removed the hardcoded `1280x720` viewer resolution in `bio_g2_replay.py`.
- Standardized all Chinese documentation filenames to `README_zh.md` (`README_zh.md`, `examples/rl/**/README_zh.md`) and streamlined the top-level `examples/README*.md` guides.

### Fixed

- Fixed 7 kinematics and trajectory replay bugs: `matrix_to_rpy` gimbal-lock sign at `+π/2`, `preposition_cartesian` RPY `±π` wrap-around via `wrap_rpy_diff_rad`, `solve_link6_ik` world-frame naming and 2.0 mm FK residual check, `SafetyGate._build_timeline` `movel` sample-index offset after failed segments, `retime_ik_joint_stream` unconstrained `v_max <= 0` handling and `1_000_000` sample cap, `run_ik_validation` solver signature and multi-DOF `arm_dof_idx` slicing, and `mirror_executor` / `sim_executor` / `g2_replay` chained `init_qpos` seeding.
- Fixed 1D force-control tensor shapes in `configure_lite6_gripper_drive` and `set_lite6_gripper_pose` for single-environment viewers, and enabled headless open/close demo cycling for non-calibrated grippers in `robot_viewer.py`.
- Fixed `RealRobotSession.configure_for_dynamics` (`set_gravity_direction` state reset before `set_tcp_load`, plus `wait_for_simulation_robot` polling before `motion_enable` in `dynamics-sim-collision-check`), added a controller `tcp_offset` `z > 0` precheck in `dynamics-hardware-check` that aborts before any hardware configuration or motion when an attached tool would collide with the mounting surface, and added flange-to-TCP `tcp_offset` conversion in `XArmTransport` / `sdk_sim_feedback` for `sdk-sim` and real `servo_cartesian` execution.

## [0.3.2] — 2026-10-21

### Changed

- Share RL metrics, checkpoint manifests and cache setup in `ufactory.training`; reuse Reach state, action and episode accounting in its realtime environment while retaining independent success holds.
- Limit pick-place configuration to active v3 settings, centralize fixed scene constants, and reject unsupported overrides. Remove unused runtime YAML fields (`object_spawn_*`, `target_spawn_*`, `table_*`, `place_height_offset_m`, `arm.home_qpos_rad`) and legacy checkpoint compatibility shims (`allow_physics_transfer`, `allowed_runtime_env_mismatches`, `_PICK_PLACE_V3_UNUSED_KEYS`).
- Packaging and pick-place share manipulation backend construction, paced start holds, initial MoveJ priming, real G2 gripper sender setup, and execution summary formatting in `ufactory.manipulation.commands`.
- Consolidate G2 linkage geometry into `ufactory.grippers.g2` and inline Torch gap/drive conversions into `ufactory.simulation.g2_controller`; remove `scipy` from `ufactory.grippers.lite6` and drop the `[project.optional-dependencies].showcase` extra.
- Remove unused legacy modules (`ufactory/grippers/g2_torch.py`, `ufactory/visualization/bio_gripper_g2_viewer.py`, `ufactory/dynamics/poses_config.py`, `ufactory/dynamics/validation_service.py`, `ufactory/trajectory/real_executor.py`, `ufactory/manipulation/frames.py`, `ufactory/manipulation/packaging/safety.py`) and one-off scripts (`scripts/generate_showcase_textures.py`, `scripts/observe_hold_current.py`), and merge 9 redundant test modules into their canonical suites.
- GitHub Actions uses `project-check fast` as the single quality definition. Refresh bilingual guides, URDF package READMEs, and the asset manifest.
- Simplified the Gripper G2 simulation modules. `ufactory/simulation/g2.py` was merged into `g2_adapter.py`, and the task-level `g2_confirmation.py` and `g2_replay.py` moved to `ufactory/trajectory/`. Package-level exports from `ufactory.simulation` are unchanged.
- Pad contact forces now come from a single `object_finger_contact_forces_n`. Pass `left_normal`/`right_normal` to get the pad-normal clamping force used by the grasp gates; without them it returns the net force magnitude used by RL observations. Both values are unchanged.
- `G2Controller` is now the single Torch implementation of the calibrated servo (formerly `G2BatchController`); states and outputs are `(num_envs,)` tensors and `num_envs` is keyword-only. Single scenes run it on the CPU in float64 with `num_envs=1`; `force_lookup()` is a method returning the calibration lookup of one environment. A recorded 521-step trajectory from the former scalar controller is kept as a regression reference (float64 within 1e-10).
- Unified anti-slip rigid contact configuration across deterministic G2 pick-and-place, packaging, and RL training/inference using `DEFAULT_IMPRATIO = 100.0` in `ufactory/simulation/physics.py` and `G2_NOSLIP_ITERATIONS = 0` in `ufactory/config/models.py`, eliminating pyramidal friction creep without the 3x throughput penalty of post-solve no-slip iterations.
- Refactored `examples/rl/pick_place` (`env_version=3`) to pure end-to-end PPO with 70 observations and 4 continuous Cartesian and G2 opening increments (`cartesian_and_g2_gap_increment`), strict tabletop pressing (`press_mm <= 1.0 mm`), low-release (`0–3 mm` clearance), and collision-free hold acceptance criteria, plus `visualize.py` and `run_seeds.py` entry points.
- Training provenance in `examples/rl/pick_place` hashes `g2_adapter.py`, `contacts.py`, `metrics.py`, `runtime.py`, and `pick_place_config.py`; a test checks that every listed source exists.

### Removed

- The standalone Gripper G2 cube grasp and 33-case acceptance suite are no longer a public example. Calibrated G2 dynamics remain in `ufactory/simulation`, and visualization, pick-place, packaging, and RL examples are unchanged.
- Remove unused historical pick-place logic, custom policy/transfer, scenario-bank, acceptance-profile and Hugging Face modules with their dedicated tests; drop Hugging Face and Robotics Toolbox dependencies and synchronize the lock file.
- Remove the unused trajectory compiler/backend stubs, package-embedded asset backend, and 40 unreferenced assets (35 arm collision STL files, two Lite6 finger GLBs, and three textures; 3.80 MB). Current URDF variants and scalar/Torch geometry remain supported.
- Module paths `ufactory.simulation.g2`, `ufactory.simulation.g2_batch`, `ufactory.simulation.g2_confirmation`, `ufactory.simulation.g2_replay`, `ufactory.simulation.g2_scene` and `ufactory.simulation.g2_acceptance`, the class `G2BatchController`, and the helper `g2_adapter.normal_contact_forces`.
- Legacy `examples/rl/pick_place` bundled `g2_stable_v1_3_3` weights (`pretrained/`), scenario banks (`scenarios/`), and behavior-cloning/campaign helpers (`bc_gate.py`, `pretrain_bc.py`, `overnight.py`, `make_scenario_bank.py`, `monitor_utils.py`, `trace_utils.py`).

### Fixed

- Packaging GPU regressions accept natural high-release drops and rebound by checking that the final object collision bounds lie inside the box (1 mm contact tolerance). Remove the unused 25 mm center-distance setting; retain grasp, transport, release and return-home checks.
- Replaced single-hull arm `<collision>` meshes across all 33 registered URDF variants for `xarm5`, `xarm6`, `xarm7`, `lite6`, and `uf850` with 111 selective structure-aware watertight convex-hull STL meshes (`meshes/<prefix>/collision/<robot>_link*_col_*.stl`, `19 / 22 / 26 / 17 / 27` hulls per arm, `<= 128` faces per hull). This eliminates single-hull bridging across curved links (reducing outward P95 envelope inflation from `27–53 mm` to `2.3–7.2 mm`), resolves spurious `xarm5` pose-4 (`link3↔link5`), `xarm6` J5 `175°` (`link4↔link6`), and `lite6` `qpos0` (`link_base↔link6`) self-collisions and torque saturation, and preserves Genesis's purely convex `SupportField` + MPR fast path without significant GPU or RL overhead.

## [0.3.1] — 2026-10-15

### Added

- Added the `g2_calibrated_v1` Gripper G2 model: rated motor torque 0.22 N·m, peak 0.5 N·m, and holding force from the official current/speed curve. Commands are a 0–84 mm pad gap, speed 0–100%, and force 1–100%. `examples/gripper_g2` provides the free-cube grasp and the 33-case acceptance suite.
- Added a simulation-only bare-arm xArm 6 reach example under `examples/rl/reach`: a fixed 5 mm success threshold, joint-position increments, random end-effector targets, PPO training, checkpoint selection and evaluation. No trained weights are bundled, and there is no real-robot policy executor.

### Changed

- Updated joint torque limits for xArm5, xArm6, xArm7, UF850, and Lite6 so each runtime `effort_limits_nm` matches the default URDF. Lite6 joints 4–6 are 1.364505, 3.274812, and 1.364505 N·m. Those joints use PD gains `kp` 40/80/40 and `kv` 8/16/8; URDF damping and friction are 0 on joints 4 and 6 and 0.1 on joint 5.
- Pick-and-place, packaging, the dynamic viewers, and pick-and-place RL now drive `drive_joint` with the calibrated controller (`kp=40`, `kv=5`, `ki=40`, 0.01 kg·m² added inertia). Grasp and release continue on the next control cycle after two confirming frames; a timeout stops the following arm motion. All 11 standard G2 URDFs encode the nominal 0–84 mm stroke directly; six linkage joints use limits `0.057210812728026743–0.86509464599328212 rad` and velocity `2.608067454724 rad/s`. Scalar, Torch, adapter, preflight and mirror conversions use actual joint geometry. The `derive_urdf()` / `derive_g2_urdf` interfaces were removed.
- Bundled pick-and-place weights stay on `g2_stable_v1_3_3`. Evaluating them on the calibrated model requires `--allow-physics-transfer`.
- Set the Genesis World reference baseline to **1.4.4** while keeping the minimum at **1.4.2** (`genesis-world>=1.4.2`). Genesis 1.4.2 and 1.4.3 still run and emit one unvalidated-baseline warning. Genesis 1.4.1 and older fail closed. Private hook signatures used by forward kinematics, inverse kinematics, GLB PBR, and the deferred viewer are unchanged. The lock file pins Genesis 1.4.4 and Quadrants 1.3.3 (Genesis 1.4.2 still brings Quadrants 1.3.0). Contact-solver internals changed in 1.4.4, so simulation checks were re-run on 1.4.4; contact numbers are not claimed identical to 1.4.2.

### Fixed

- Importing the reach viewer no longer selects the GLX platform. That selection stays on the viewer command, so headless simulation checks can release the offscreen context.
- G2 pick-place and packaging commands now return failure when transport acceptance fails, even if timing and the final pose pass.
- Reach now accumulates position commands within URDF limits, maps the full action range linearly, and uses 24 observations with command tracking error. PPO uses a bounded Beta distribution and a one-time success bonus. Evaluation runs each fixed target once through success or timeout and can enforce success-rate and distance thresholds. The `visualize` entry provides real-time GLB inference with an independent 1-second hold after each successful reach; `evaluate --vis` prints its replacement command. Reach configurations and checkpoints with other success thresholds are rejected.
- A stationary joint seed whose forward pose sat a few micrometres off the Cartesian home is re-solved onto that home before preflight. The xArm7 `servo_cartesian` pick-and-place stream stays within the configured 0.8 m/s² Cartesian acceleration limit.
- Updated the asset manifest hash for `assets/configs/runtime/robots/lite6.yaml` so it matches the committed file.
- Replaced Lite6's link-wide, stage-specific collision exemptions with one finger-root geometry-pair exclusion shared by Genesis and Coal. Finger pads and external collisions retain the 5 mm safety margin. The filtering API supports Genesis 1.4.2 and later.
- Deterministic G2 runtime configurations now default to `simulation.noslip_iterations = 5` (`G2_NOSLIP_ITERATIONS`), eliminating pyramidal friction creep during grasp transport with the existing 5 mm slip and pick-and-place 10 mm placement gates. The CPU transport regression requires slip ≤1 mm. G2 tests now occupy seven files with a 22-case GPU suite (9 pick-place, 4 faults, 5 packaging, 2 RL, 2 demos). Batched `pick_place` RL keeps `simulation.noslip_iterations = 0` via `load_pick_place_rl_runtime_config` to preserve training throughput.

## [0.3.0] — 2026-09-24

### Changed

- Moved the official repository to [xArm-Developer/ufactory_genesis](https://github.com/xArm-Developer/ufactory_genesis). README, contributing guide, roadmap, security policy, and package URLs now point there. The personal-account preview wording is retired.
- Documented the v0.3.0 entry points without a compatibility promise. 0.x may rename or remove them before 1.0.0. Genesis World stays validated at 1.4.2 only.
- Packaging repetition is `--cycles` only. `--loop` and `--no-loop` are removed.

## [0.2.15] — 2026-09-24

### Changed

- Raised the minimum and reference Genesis World baseline to **1.4.2** (`genesis-world>=1.4.2`). Genesis 1.4.1 and older now fail closed with `GenesisCompatibilityError`. Private hook signatures used by forward kinematics, inverse kinematics, GLB PBR, and the deferred viewer are unchanged on 1.4.2. `RigidOptions.use_hibernation` stays off by default, and scenes still pass `iterations=100`, so the Gripper G2 contact profile is unchanged.

## [0.2.14] — 2026-09-20

### Added

- Added `ufactory.simulation.forward_kinematics(robot, qpos, envs_idx=None)` helper function wrapping `solver.forward_kinematics_query` to provide unified forward kinematics evaluation across all robot models.

### Changed

- Raised the minimum and reference Genesis World baseline to **1.4.1** (`genesis-world>=1.4.1`). Genesis versions below 1.4.1 now fail closed with `GenesisCompatibilityError`.
- Migrated forward kinematics call sites across verification, visualization, and validation modules to the unified `forward_kinematics` helper, adapting to Genesis 1.4.1's deprecation of `RigidEntity.forward_kinematics`.
- Derived rigid solver substeps dynamically via `SimOptions` instead of passing `dt` to `RigidOptions`, preventing substep count conflicts under Genesis 1.4.1 solver validation.
- Updated rigid link mass modification to use `set_links_mass` with backward-compatible fallback across packaging and RL environments.
- Ensured PyTorch default device resets cleanly upon Genesis runtime exit and after test fixtures.

### Removed

- Removed obsolete `ensure_ik_scratch` helper and associated private scratch memory allocation hooks, as kinematics scratch storage is now managed natively inside Genesis solvers.

## [0.2.13] — 2026-08-25

### Added

- Bundled the fixed-layout seed-7 `model_299_g2stable.pt` (SHA-256 `f2142a63…f783f2`), trained end to end under the `g2_stable_v1_3_3` profile, with a sanitized Genesis 1.3.3 configuration, regenerated SHA-256 manifest, and machine-readable release summary. Public evaluation uses this read-only bundle by default.
- Added fixed-layout behavior-cloning gate and unattended campaign helpers. Release evaluation now applies all nine seed/batch combinations to one selected checkpoint before running the fixed-bank and action-noise gates.

### Changed

- Raised the minimum, reference, and locked Genesis World baseline to **1.3.3** and locked its Quadrants runtime to **1.3.0**. Genesis 1.3.2 and older now fail closed; later versions still run the private-hook capability checks and emit the existing unvalidated-version warning.
- Added the `g2_stable_v1_3_3` physical-contact profile: Newton/100, pyramidal friction, convex contact resolution, GJK collision, and 32 rigid substeps. The 32-substep setting is a conservative project safety margin, not a universal Genesis 1.3.3 requirement; the primary NaN fix is the compliant five-equality G2 mimic tuple `(0.02, 1.0, 0.9, 0.95, 0.001, 0.5, 2.0)`, which also passed the 128-environment perturbed-contact check at 8 substeps.
- Extended RL checkpoint compatibility with the named physics profile. Checkpoints saved under earlier contact physics are rejected by the current evaluator and must be retrained.
- Raised the pick-place release-intent hysteresis `release_command_margin_m` from **0.5 mm to 18 mm** in the RL recipe. Under the integrated gripper command (`gripper_delta_mm: 4`) and sigma-0.02 evaluation noise, the old margin latched phantom releases at the pickup in effectively every noisy episode; a genuine release ramps the commanded gap to 45-84 mm, so detection now only lags about 0.3 s while the pads are still on the cube. Evaluation accepts `--release-command-margin-m` to score checkpoints saved with the previous margin.
- Made `simulation.substeps` the only rigid-step-count setting and raised its default to **32**. Removed the pick-place task's `substeps` and packaging task's `simulation_substeps`; strict configuration loading rejects both legacy fields instead of migrating them.
- Restored the packaging placement acceptance distance to **25 mm** for the 32-substep physics baseline.
- Reset the RL provenance chain to new Genesis 1.3.3 expert demonstrations, behavior cloning, and independent 300-iteration PPO runs for seeds 1, 7, and 17. Older-physics policies are forbidden, and the selected nonzero checkpoint must pass every fixed-layout and action-noise gate.
- Extended new RL run provenance with the Quadrants version and hashes for the shared simulation, artifact, model, transfer, and imported training-entry sources.

### Fixed

- Replaced open-loop G2 over-closing with object-only bilateral pad-force confirmation and a bounded, anti-windup physical hold controller targeting `10 +/- 2 N`; release keeps priority and every physics tick now fails closed on NaN or Inf.
- The scripted expert passed 128/128 uniform-random and 128/128 edge-start episodes with zero numerical, action, IK, or post-release-recontact faults. The xArm6 trajectory example placed within 3.734 mm and the one-cycle packaging example within 2.2 mm.
- Centralized the Gripper G2 mimic-equality solver parameters across trajectory, packaging, and RL scenes. G2 contact scenes now reject rigid substeps longer than **0.625 ms** before scene construction, preventing the Genesis 1.3.3 constraint-force NaN failure mode.
- Removed the gradual G2 packaging preload-relax phase at the 32-substep baseline. The one-tick full-open target now establishes finger clearance before gravity starts the drop while preserving the restored 25 mm placement gate.
- Pinned the development Ruff formatter to the lock-validated 0.15.21 release so the Torch/Genesis-free CPU CI cannot silently resolve a new formatter contract (0.16.1 began reformatting fenced Python in previously unchanged Markdown files).
- Excluded the new Torch/RSL-RL transfer test module from collection in the dev-only CPU CI environment, matching the existing handling for other simulation-stack training tests.
- Excluded Torch/RSL-RL-only model, transfer, and ignored legacy-migration modules from the dev-only coverage denominator; their dedicated tests continue to run in the maintainer's simulation/RL environment.

### Removed

- Retired the Genesis 1.3.1 fixed and hierarchical random-start checkpoint bundles, their configs, and their machine-readable summaries. The fixed bundle is replaced by the accepted 1.3.3 artifact; the public random-start example, recipe, documentation, and release contract are removed from v0.2.13 and deferred to a later version.

### Security

- Locked `gitpython` to 3.1.59 (fixes GHSA-9rj7-rf2p-w77r / GHSA-4gmw-gg2m-w46p / GHSA-wvpp-8hx9-p66j / GHSA-jm78-9fvv-mhgr / CVE-2026-76217 on 3.1.57) and `pip` to 26.2.1 (fixes PYSEC-2026-3721 on 26.1.2) so `project-check release` lock audit passes.

## [0.2.12] — 2026-08-03

### Added

- Added a separate xArm6 + Gripper G2 random-object-start, fixed-target pick-place workflow under `examples/rl/pick_place/random_start`, including a canonical recipe, deterministic uniform/boundary scenario banks, a validated checkpoint bundle, and bilingual train/evaluate guidance.
- Added object-only scenario generation and validation. Boundary banks cycle all four object corners, all published positions are unique and runtime-bounded, and target coordinates remain fixed.
- Added explicit `standard` and `robustness` aggregate evaluation gates. The robustness gate requires at least 99% full and quality success, P99 final error ≤10 mm, pre-lift drag ≤5 mm, post-release drift ≤3 mm, and zero action/IK faults.
- Added a central rigid-physics builder and runtime configuration for solver, friction cone, and contact-resolution selection.
- Added a fail-closed 44→54 guided-policy contract: the original 44-value actor is preserved bit-for-bit on the canonical layout, while six immutable layout offsets select four explicitly recorded scripted-guide actions on randomized object starts. The bundled random-start artifact is documented as a hierarchical simulator policy, not as learned PPO generalization, and every inherited actor tensor is frozen and mutation-guarded.
- Added protected 44→50 appended-column and layout-residual transfer paths for continued BC, DAgger, PPO, and curriculum research. These learned variants did not meet the v0.2.12 release gates and are not the bundled random-start solution.
- Added optional phase-balanced behavior-cloning weights and phase-count diagnostics so slow set-down demonstrations cannot silently dominate the supervised dataset.

### Changed

- Raised the minimum, reference, and locked Genesis World baseline to **1.3.1**. Project scenes now default to Newton constraints with the elliptic friction cone and Signorini contact resolution, 100 solver iterations, no no-slip post-pass, and a 5 ms constraint time constant.
- Checkpoint runtime contracts now include every physics field plus layout/target-randomization semantics. Full resume remains exact; actor or actor/critic transfer may explicitly change only `fixed_demo_layout`.
- The fixed-layout release checkpoint keeps its original weights while its published configuration, manifest, scenario binding, and evaluation evidence are rebaselined against Genesis 1.3.1 physics.
- The unchanged fixed-layout checkpoint passes all nine deterministic combinations (219/219 episodes), the independent fixed 64-episode gate, and 512/512 full/quality episodes with action-noise standard deviation 0.02. The noise diagnostic still records 120/512 post-release recontacts; that event is disclosed separately and is not a robustness-gate predicate.

### Fixed

- Curriculum advancement now enforces a per-stage dwell, blocks multiple transitions in one control step, clears circular histories and indices on entry, and excludes late episodes that began in the previous stage, preventing stale successes from skipping or contaminating envelopes.
- Scripted-expert evaluation now mounts and validates the requested scenario bank instead of reporting repeated implicit resets, derives the default episode count from that bank, and pins curriculum state before the constructor's first reset.
- Robustness summaries now require the quality-pass rate as well as full success, and `--require-target` returns a failing process status when the selected immutable gate is missed.
- The scripted expert compensates the repeatable G2 coupled-finger lateral bias, releases stored squeeze energy gradually, and adds near-table measured-velocity braking. The selected policy passed 512/512 final uniform and 256/256 final boundary full/quality episodes with zero action or IK faults and zero post-release recontacts.

## [0.2.11] — 2026-08-03

### Added

- Published the initial Linux/NVIDIA `examples/rl/pick_place` workflow for xArm6 + Gripper G2 in a fixed `+Y` layout: expert reachability evaluation, behavior cloning, PPO training, checkpoint fine-tuning, trace diagnostics, one canonical recipe, and a fixed 512-episode scenario bank.
- Bundled the 2.7 MB `model_199.pt` policy with a sanitized full configuration, regenerated SHA-256 manifest, and machine-readable evaluation summary. Public evaluation locates this bundle by default and explicit checkpoints resolve configuration from their own directory.
- Promoted fixed scenario generation/loading, the immutable `contact_v1` acceptance profile, run provenance, runtime-config body validation, and safe validated RSL checkpoint loading through `ufactory.training`.
- Added bilingual RL guides covering installation, GPU memory boundaries, viewer/headless/formal evaluation, training and fine-tuning, output locations, metric definitions, and scope limitations.

### Performance

- Viewer evaluation defaults to Genesis dynamic arrays, avoiding the former roughly 39-second static-array compilation wait; headless training and evaluation retain the saved performance-mode contract unless explicitly overridden.
- The release checkpoint passes all nine deterministic seed/batch combinations and the fixed 64-episode gate (64/64).

### Changed

- Raised both the minimum and reference Genesis World version to **1.3.0** and locked it at 1.3.0. Raised the RSL-RL minimum to **5.3.0** and locked the training reference at 5.4.2.
- Training and behavior-cloning outputs now default to ignored `outputs/rl/pick_place/` directories. The public evaluator is read-only with respect to the bundled checkpoint directory.
- The root `/rl/` ignore protects the private experiment archive; public RL code is tracked only under `examples/rl/`. Historical recipes, migration/action-head experiments, large logs, and server orchestration remain private.

### Fixed

- Public RL modules now run as `python -m examples.rl.pick_place.<entry>` without `sys.path` mutation or dependence on the private root `/rl/` tree.
- Checkpoint configuration and file hashes are verified before PyTorch deserialization; public entries use `weights_only=True` and do not call RSL-RL's unsafe default loader.
- Documented the fixed action-noise result honestly: standard deviation 0.02 yields **442/512 (86.3%)** with 512/512 grasp/lift. The 99% robustness goal remains unmet, so v0.2.11 makes no random-layout or high-robustness claim.

### Security

- Locked `gitpython` to 3.1.57 (fixes GHSA-94p4-4cq8-9g67 on 3.1.54) so `project-check release` lock audit passes.

## [0.2.10] — 2026-07-22

### Changed

- Raised the simulation baseline to Genesis World **1.2.3** (`genesis-world>=1.2.3`, lock pin, runtime `MIN`/`VALIDATED` versions, README badges, and hook-contract tests).
- Raised the optional `[rl]` extra to **`rsl-rl-lib>=5.0.0`**. Training recipe fixtures moved to the rsl-rl 5.x `actor` / `critic` / `obs_groups` schema; the previous 2.x `policy` / `ActorCritic` shape is not compatible.

### Fixed

- Release evidence summary fixture examples updated to the 1.2.3 Genesis baseline string.

### Security

- Locked `gitpython` to 3.1.54 (fixes GHSA-2f96-g7mh-g2hx / GHSA-v396-v7q4-x2qj / GHSA-956x-8gvw-wg5v on 3.1.50) and refreshed transitive pins so `project-check release` lock audit and installed-match pass.

## [0.2.9] — 2026-07-21

### Added

- Windows / CPU-only simulation path for pick-place and packaging: `--backend cpu|gpu`, packaging sim uses `GenesisRuntimeManager`, and bilingual install notes for CPU torch + unsupported GPUs.
- `AssetStore` protocol with `RepositoryAssetStore` (default) and `PackageAssetStore` extension point for a future wheel layout; discovery remains fail-closed on a source checkout. PyPI upload is not part of this release.

### Fixed

- Public CI mypy `--strict` failures in `ufactory/safety/gate.py` (joint-bound annotations and orientation-step index typing).
- `test_frac_down_on_grasp_forgetting` no longer depends on a local RL recipe's `place_phase_reset_frac` value.
- Packaging simulation no longer opens a deferred viewer or hangs in `_hold_final_view` unless `--visual` is set (headless CPU/Windows runs can exit after cycles).
- Public CI pytest collection skips Torch/Genesis-dependent modules (and the local-only RL next-params helper) when those stacks are not installed.

### Security

- `project-check release` continues to ignore pillow advisories on the validated Genesis stack pin `11.3.0` (adds CVE-2026-54058 / 59197 / 59198 / 59200 / 59204; fix line is 12.3.0).

## [0.2.8] — 2026-07-17

### Added

- Public GitHub Actions workflow (`.github/workflows/ci.yml`) runs the CPU `fast` check without installing Genesis/Torch.
- Root `NOTICE` for upstream xArm / UFACTORY URDF–mesh attribution; `ROADMAP.md` for the 0.2 preview → 0.3 official-org plan.
- `scripts/export_release_evidence_summary.py` builds a sanitized Release attachment from local `project-check` JSON reports.
- `ufactory.kinematics.tcp_offset` helpers read the controller TCP offset and convert flange ↔ tool-frame poses for FK/IK validation.

### Changed

- End-effector visual GLBs for Bio Gripper G2, Gripper G2, Lite6 Gripper, and Lite6 Vacuum Gripper are recompressed with native `draco_encoder` (same triangle counts) so each package stays under 1 MB of GLB; collision/visual STLs are unchanged. Gripper G2 also canonicalizes link5/6/7 visuals onto link6 meshes with URDF visual-origin offsets. Asset-integrity budget tests lock the GLB totals; the Lite6 accessory collision demo now imports `ufactory.visualization.lite6_gripper_viewer` instead of a removed examples shim.
- Robot-arm body visual GLBs for xArm5, xArm6, xArm7, UF850, and Lite6 are recompressed with native `draco_encoder` (no STL changes; only zero-area faces dropped where Draco requires it) so per-arm `visual_glb` totals land around 0.7–1.0 MB (from ~19–29 MB uncompressed). Budget tests and `dev/assets/restore_arm_body_native_draco.py` lock the pipeline.
- Local quality checks now use `project-check` as the single entry (`fast` / `sim` / `sdk-sim` / `hardware` / `release` / optional `deep`). Default `sim` runs `gpu and not slow` (xArm6 representative matrices). `deep` collects only `gpu or integration or display or slow` (not the full unmarked suite); packaging deep matrix is five robots × one `servo_j` cycle plus one xArm6 cartesian sample; five-robot CLI smoke belongs to parallel `sdk-sim`, not `deep`. Release reuses same-commit fast reports, can carry evidence across docs-only commits, reads the version from `pyproject.toml`, and runs sdk-sim/hardware inventory commands per robot in parallel.
- Documentation honesty pass: README/CONTRIBUTING replace “validated / hardware-validated” with reference baseline and maintainer-verified wording; Project status states 0.2.x Alpha on a personal GitHub account with a planned 0.3.x move to a UFACTORY organization repository; verification-boundary table clarifies public CI vs local sim vs hardware.
- Package metadata authors/maintainers and Citation use the maintainer name; LICENSE copyright aligned; asset READMEs add Source/License pointers to `NOTICE`.
- Fast-tier Genesis imports in compatibility/PBR tests use `importorskip` so CPU CI can collect and skip without a sim stack.
- `ufactory.quality.evidence_summary` powers `scripts/export_release_evidence_summary.py` for sanitized Release attachments.
- `scripts/README.md` splits user helpers from maintainer tools; root README/CONTRIBUTING point at that index. Local `rl_*` experiment scripts remain uncatalogued and gitignored.
- Fast-tier demotion: `test_default_pick_place_program_preflight_passes_servo_j` is marked `gpu` (Genesis compile); `test_servo_cartesian_packaging_preflight_passes_for_all_robots` is marked `slow` (Pinocchio multi-robot, not in-process GPU).
- Test module filenames drop historical `_v025` / `_v026` / `_v027` suffixes (no compatibility aliases); CONTRIBUTING examples updated.
- Integration example smoke is consolidated into `tests/robots/test_representative_example_smoke.py` (xArm6 representative + strong pick-place assertions); duplicate weak `verify_robot` / exit-only pick-place paths removed. Ad-hoc real FK/IK/dynamics stay in `tests/hardware/test_xarm6_real.py`.
- `project-check release` audits the frozen `uv export` set with `pip-audit --no-deps --disable-pip` (no temp-venv wheel downloads), runs that audit in parallel with `snapshot_fast`, and adds `lock-installed-match` (installed version drift fails; lock-only missing extras are reported but do not fail).

### Removed

- Reach RL task end-to-end: local `examples/rl/reach/`, `ufactory.training.logic.reach`, `ufactory.training.actions`, `build_reach_task_configs`, `assets/configs/runtime/tasks/reach.yaml`, and related fixtures/tests. Pick-place keeps its `reward_reach` approach term.
- `scripts/migrate_legacy_checkpoint.py` (one-shot trusted `cfgs.pkl` migration); no longer part of the public helper surface.
- `tests/robots/test_xarm5_collision_mesh_equivalence.py` (historical OBJ↔STL Hausdorff lock from the 0.2.0 mesh migration); public trees still forbid collision OBJ via asset-integrity tests.

### Fixed

- FK/IK verification scripts now read the controller `tcp_offset` and compare Genesis flange FK against the SDK tool pose (and convert IK targets back to flange) so non-zero TCP offsets no longer fail validation spuriously.
- Representative example smoke runs `dynamics-sim-check` / `dynamics-hardware-check --dry-run` in subprocesses so consecutive cases no longer hit `Genesis already initialized` in one pytest process.

## [0.2.7] — 2026-07-15

### Added

- Task-oriented public examples under `visualization/`, `kinematics/`, `pick_place/`, and `packaging/`, with strict runtime overlays beside their entry points. Local RL training lives under gitignored `/rl/` (not under `examples/`) until the fixed-layout goal succeeds.
- `ufactory.manipulation.packaging` as the reusable packaging geometry, planning, scene, simulation, and natural-drop diagnostics package.
- Shared `ufactory.visualization` viewer implementations, package-level RL configuration builders in `ufactory.training`, overwrite-safe training directories, and complete checkpoint/config inventories.
- Architecture tests that reject production imports from `examples`, public `sys.path` mutation, legacy bootstrap paths, and Pinocchio/Coal leakage into the simulation/RL extras.
- Runtime compatibility checks for the Genesis version, GLB PBR hooks, deferred Viewer internals, and FK/IK scratch allocation. Versions newer than the validated 1.2.2 baseline emit a one-time warning and fail early when required hooks have changed.
- YAML-driven packaging profiles for xArm5, xArm6, xArm7, UF850, and Lite6, including strict box/table/target/gripper validation, robot-specific gripper geometry, effective scene hashing, and a Lite6 task overlay.
- Full real-packaging capability for Lite6 with its binary open/close gripper adapter; xArm6 + Gripper G2 remains enabled.

### Changed

- **Breaking:** public examples are organized by task rather than robot; the old per-robot wrappers and root underscore modules are removed without compatibility shims. See the English and Chinese example indexes for migration commands.
- **Breaking:** the shared trajectory task identity, CLI, and example paths are renamed from `grasp_place` to `pick_place` (`ufactory-pick-place`, `task.name: pick_place`, `examples/pick_place/`) with no compatibility aliases. Packaging remains `packaging_showcase` / `examples/packaging/`. Public RL example paths are deferred; library APIs stay under `ufactory.training`.
- Pick-place RL accepts only xArm6 + Gripper G2 and binds `env.runtime_config_sha256`; recipes contain only RL environment/reward/PPO/run settings and physical values resolve from `ResolvedRuntimeConfig`.
- Packaging release and post-release motion remains entirely Genesis contact-driven. The isolated drop report records impact, post-impact velocity, rebound peak, and settle time without imposing a minimum visible bounce.
- Pinocchio 4/Coal remain optional public backends: absent from `.[sim,rl]`, present in `.[real]` for safety preflight and `.[dynamics]` for reference dynamics.
- The simulation extra now requires `genesis-world>=1.2.2` and `packaging>=24`; the reproducible lock remains on the validated Genesis World 1.2.2 and PyTorch 2.10.0 stack.
- Existing manipulation physics settings remain unchanged while inheriting Genesis 1.2.2 contact-pruning, non-convex collision, thin-shell, and no-slip solver fixes.
- Packaging scene construction and physical execution are robot-generic and now exposed through the task-oriented packaging example and unchanged console command.
- Packaging CLI, report names, calibrated URDF selection, SDK simulation, and isolated real-time mirrors now preserve the selected robot key. xArm5, xArm7, and UF850 real packaging fails before controller connection while their simulation and SDK-simulation paths remain available.
- `box_floor_top_z_m` is consumed as the actual floor top, placement uses `fixed_target_position_m`, and grasp/release link heights derive from configured gripper geometry instead of G2-only constants.
- Packaging showcase `simulation_substeps` is restored from 32 to 8 to cut per-step physics cost during the motion phase (about 4× less work per control step on the measured packaging scene). The GPU three-cycle place-success threshold is softened to 150 mm to match that tradeoff.
- Lite6 gripper finger collision uses dual convex boxes (inner pad + outer boss) that preserve the L-shaped concavity. Trajectory and packaging scenes no longer disable Genesis `convexify`/`decimate`/`watertighten` for Lite6 whole-robot URDFs. Safety exemptions for opposing-finger pairs are bound to both the nominal and SN-calibrated Lite6 URDF hashes; the Lite6 packaging box center is moved to Y=0.280 so calibrated preflight clears the near wall.

### Removed

- The disabled `ufactory.deploy` package, xArm6 reach deployment entry point, online policy/session/action adapters, legacy `SafetyGuard`, random-action execution, and their tests.
- Duplicate reach/grasp RL defaults from `TaskProfile`, the legacy `_grasp_place_traj.py`, all `_bootstrap.py` files, and per-robot public example wrappers.

### Fixed

- Removed the obsolete exact-1.2.1 runtime version check that rejected the validated Genesis 1.2.2 environment before scene initialization.
- Lite6 packaging no longer fails the two prior inverse-kinematics points or reports the gripper-stage collision set; its collision exemptions are limited to the two verified settle stages and bound to the current URDF hash.
- `project-check release` snapshot now uses a detached git worktree so asset tests that call `git ls-files`/`git show` still work, and `pip-audit --strict` audits the frozen `uv export` dependency set while skipping the editable local install and known advisories on the validated torch/pillow pins.

### Security

- The public package no longer ships online real-policy execution code. Real robot motion continues to require predictive safety checks, exact calibration binding, and explicit confirmation.

## [0.2.5] — 2026-07-14

### Added

- Versioned immutable YAML configuration with strict validation, deterministic source precedence, canonical hashes, `--print-config`, and source-tree asset integrity checks.
- `SafetyGate`, structured violations/reports, hash-bound `ApprovedProgram`, calibrated Pinocchio 4/Coal full-sample collision prediction, and injected kinematics/collision/clock/transport ports.
- Unified `ufactory-grasp-place` entry point, monotonic fail-closed real executor, same-run SDK simulation evidence for `servo_cartesian`, strict calibration manifests, and capability-driven G2/Lite6 adapters.
- Safe checkpoint YAML/manifests, scoped Genesis 1.2.1 PBR integration, `project-check` local quality reports, and a reproducible `uv.lock`.

### Changed

- **Breaking:** v0.2.5 supports cloned source repositories installed with `pip install -e .` only; wheel/sdist installation is unsupported.
- **Breaking:** configuration, trajectory and safety APIs are replaced by `ResolvedRuntimeConfig`, `preflight_program()`, `ApprovedProgram`, `execute_sim()` and `execute_real()`; no compatibility shim is promised.
- Maintainer technical notes live under the local gitignored `dev/docs/` workspace and are not published with the repository; breaking API changes are recorded in this CHANGELOG.
- Whole-program motion statistics now use signed velocity, vector acceleration, wrapped orientation differences and static endpoint velocities. Genesis initialization has a single runtime owner.
- Dynamics reports write schema v4 while readers retain v1-v3 support. Genesis and Torch are pinned to the validated 1.2.1 / 2.10.0 environment.
- Grasp-place trajectory, training/evaluation, and packaging examples now resolve one runtime-configured 30 mm, 17 g reference block; its table-resting base-frame center is consistently 15 mm in Genesis and predictive collision scenes.
- Pinocchio Cartesian shadow IK now enforces the shared gripper-down full pose with nominal `1e-6` damping and bounded near-singularity regularization. Offline Cartesian simulation uses a simulation-only approval while hardware approval still requires same-run, hash-bound SDK evidence no older than five minutes.

### Fixed

- Fixed Lite6 grasp-place preflight failures caused by a 5 mm object-height mismatch and non-existent collision-exemption stage names. Failure output now groups the complete violation set instead of silently showing only the first 20 samples.
- Simulation final metrics now hold the last approved target for two physics ticks before observation, eliminating end-of-tick tracking-lag false failures without changing the grasp-place command stream.

### Security

- Online real policy deployment and random-action real modes are hard-disabled. Runtime pickle loading is removed; checkpoints use `weights_only=True` and integrity manifests.
- Real execution never automatically clears errors, resets, resumes or catches up missed servo deadlines. Real mode requires exact serial/calibration binding and `--confirm-real`.

## [0.2.4] — 2026-07-09

### Changed

- Moved maintainer-only diagnose and legacy dynamics/demo scripts from `examples/` into the local gitignored workspace `dev/diagnostics/` (`manipulation/`, `dynamics/`); public docs and CI now point at `dynamics-sim-check` / `dynamics-hardware-check` instead of the old example wrappers.
- Gripper G2 grasp-place examples now insert a 0.5 s closed-gap `grip-settle` segment before lift so xArm5/6/7 and UF850 wait for the grasp to settle before raising the arm.
- Lite6 grasp-place `grip` and `release` segments now use 0.5 s durations, making the Lite6 gripper open/close four times faster while keeping the 0.18 s `place-settle`.
- Real gripper execution treats same-gap gripper hold segments as paced no-ops, so `grip-settle` and `place-settle` do not resend SDK gripper commands.
- Grasp-place MoveL source timing is now controlled by `--speed-mm-s` / `--mvacc-mm-s2` for sim, dry-run, `servo_cartesian`, and `servo_j`; defaults are 150 mm/s and 800 mm/s².
- Host-side IK `servo_j` now preserves the source Cartesian tick count and duration instead of silently retiming, so unsafe custom speeds fail through the real executor's finite-difference safety checks.
- UF850 host-side IK uses higher damping during `servo_j` compilation to keep a calibrated unit's wrist solution continuous near singular poses.
- Root README (EN/ZH): simplified GLB preview and trajectory grasp-place sections; added English Showcase section; aligned dynamics CLI examples.

## [0.2.3] — 2026-07-09

### Added

- Host-side IK `servo_j` path for shared grasp-place trajectory examples: MoveL samples are compiled with Genesis IK into explicit `set_servo_angle_j` joint streams.
- `--kinematics-yaml`, `--kinematics-yaml-dir`, and `--force-kinematics` options on grasp-place real paths; `--ip` still auto-resolves the SN-derived kinematics suffix.
- `compile_cartesian_program_to_joint_stream()` trajectory API and explicit `q_samples` MoveJ segments.

### Changed

- Grasp-place `--executor` values renamed to underscores: `servo_j` and `servo_cartesian` (hyphen forms removed).
- Grasp-place `--executor servo_j` is now supported for dry-run, SDK simulation validation, real streaming, mirror mode, and optional physical gripper commands.
- Host-side IK joint streams are plateau-collapsed and LSPB-retimed after Genesis IK so 100 Hz `servo_j` finite-difference acceleration stays within servo limits.
- Real-path mirror/carry tracking now handles compiled `movej` arm segments by label, preserving existing grasp/release behavior.
- Shared grasp-place cube physics unified across robots: 30 mm painted wood block at 17 g with friction 1.0; silicone fingertip pads at friction 1.2; contact stiffness left at Genesis rigid defaults (no per-object sol_params).
- Lite6 default sim hold bias raised from 0.8 mm to 2.0 mm so contact friction still carries the unified 17 g cube after lowering material μ.

### Fixed

- `servo_j` SDK feedback comparison now respects the program DOF instead of assuming six joints.

## [0.2.2] — 2026-07-08

### Added

- Contact-friction grasp diagnostics for Gripper G2 (`g2_contact_grasp_diagnose.py`), Lite6 reversed gripper (`lite6_contact_grasp_diagnose.py`), and standalone Lite6 gripper+cube collision (`lite6_gripper_cube_diagnose.py`).
- Lite6 `place-settle` segment: a 0.18 s closed-gripper hold before release so the block opens at table height.
- `gap_lspb_samples` support for holding an identical gripper gap over a requested duration (used by `place-settle`).

### Changed

- Grasp-place simulation now defaults to rigid-body contact and friction (`sim_grasp_weld=False`); distance weld, geometric snap, block freeze, and forced block motion are removed from the default path.
- Gripper G2 default grasp gap is now 22 mm for contact preload on the 30 mm cube.
- Lite6 grasp-place uses raw STL finger collision (no Genesis convex proxy), contact-latched close after bilateral finger contact, and a 0.8 mm default sim hold bias.
- Lite6 finger visual/collision origins are reset to zero so the flat pad grips the cube instead of the finger root/limit area.

### Fixed

- Lite6 grasping on the finger limit area instead of the fingertip pad.
- Lite6 premature top-surface contact from processed convex collision proxies.
- Lite6 block sliding during lift/transit and pressing into the table during place.
- Lite6 place bounce and mid-air release after removing `place-standoff`.
- Gripper G2 over-tight preload causing visible carry jitter; default gap tuned to 22 mm.
- Lite6 headless real dry-run now includes `place-settle` because `dry_heights()` exposes gripper metadata.

## [0.2.1] — 2026-07-08

### Added

- Robot-aware LSPB trajectory planning APIs for joint, Cartesian, and mixed waypoint programs.
- Shared five-robot grasp-place trajectory examples for xArm5, xArm6, xArm7, UF850, and Lite6, with Genesis sim, dry-run, real `servo_cartesian`, and kinematic mirror paths.
- Lite6 gripper command conversion and tests for its 20-38 mm physical opening range.

### Changed

- Grasp-place scenes now use 30 mm default cubes, calibrated grasp gaps, and shared trajectory scene defaults across supported robots.
- Registered arm links for xArm5/6/7 1305, Lite6, and UF850 now use `visual/*.stl` meshes for collision to better match the physical curved link surfaces.
- Collision visualization tooling can now load arm+accessory combo URDFs with raw STL collision meshes, including Gripper G2, Bio Gripper G2, Lite6 Gripper, and Lite6 Vacuum.
- Gripper G2 and Lite6 Gripper keep their packaged STL paths because they match upstream xarm_ros2 visual STL assets; Bio Gripper G2 already uses visual STL collision, and Lite6 Vacuum now uses upstream visual STL collision.
- Asset integrity tests now assert registered arm collision references point to visual STL, validate accessory STL collision references, and still reject OBJ collision meshes.

### Fixed

- Grasp-place viewers now start from the planned home/pregrasp pose instead of briefly showing zero-position arms with grippers inside the table.
- Lite6 grasp-place now keeps finger collision/visual gaps aligned with the 30 mm cube and freezes release/place transitions to avoid pushing the cube into the table.
- Simulation final place-error reporting now handles mixed CPU/CUDA tensor devices in test doubles and Genesis contexts.

## [0.2.0] — 2026-07-03

### Added

- **Five-robot dynamics validation**: xArm5, xArm6, xArm7, Lite6, and UF850 hardware-verified against Genesis PD hold (20 calibration poses each).
- **xArm5/6/7 collision meshes**: vendor simplified collision hulls converted from OBJ to STL (geometry-equivalent; aligns with firmware STL collision format).
- **Tests reorganized by module**: `tests/robots/`, `tests/dynamics/`, `tests/hardware/`, `tests/trajectory/`, `tests/deploy/`, `tests/manipulation/`.
- **`test_public_api_layout.py`**: asserts canonical subpackage imports and that legacy root modules raise `ModuleNotFoundError`.
- **`test_xarm5_collision_mesh_equivalence.py`**: git OBJ vs working-tree STL Hausdorff/volume equivalence.
- **`test_xarm5_pose4_stl_collision.py`**: documents link3↔link5 Genesis self-contact and `pd_tracking_saturation` check bypass.
- **`assets/urdf/xarm{5,6,7}/README.md`**: collision/visual mesh layout notes.

### Changed

- **Breaking package layout**: public Python modules are now grouped by function domain: `ufactory.robots`, `ufactory.kinematics`, `ufactory.dynamics`, `ufactory.hardware`, `ufactory.grippers`, `ufactory.trajectory`, `ufactory.manipulation`, `ufactory.visualization`, and `ufactory.deploy`.
- The root `ufactory` namespace now exposes only core robot convenience APIs: profile lookup, generic URDF/asset paths, and runtime profile lookup.
- Five-robot arm dynamics URDFs now reference `collision/*.stl` instead of `collision/*.obj`.
- `observe-hold-current` console entry point targets `ufactory.hardware.observe`; dynamics CLI entry points remain under `ufactory.dynamics.cli`.
- Dynamics report schema v3: explicit per-joint torque units (`*_nm`), `status_reason`, `worst_joint`, `worst_abs_err_nm`; reports archived under `reports/dyn_ver_<SN>/`.

### Removed

- Legacy root modules were removed with no compatibility wrappers: `ufactory.paths`, `ufactory.robot_registry`, `ufactory.robot_params`, `ufactory.kinematics_validation`, `ufactory.real_robot_session`, `ufactory.xarm_control`, `ufactory.gripper_g2`, `ufactory.bio_gripper_g2`, `ufactory.glb_visual`, `ufactory.dynamics_validation`, `ufactory.dynamics_static_analysis`, and `ufactory.dynamics_verify`.
- xArm5/6/7 `collision/*.obj` meshes (replaced by equivalent STL).

### Known Issues

- **xArm5 pose 4 (Genesis)**: link3↔link5 self-contact persists in kinematic and PD-hold modes (mesh geometry overlap in simulation). Real robot and SDK collision checks pass; `pd_tracking_saturation` check allows hardware validation when Pinocchio gravity at the target is nominal.

## [0.1.6] — 2026-07-02

### Added

- **Asset integrity tests**: public URDF mesh references must resolve, dynamics URDF collision meshes must use `collision/*.stl` (not visual or OBJ), and raw/source GLB intermediates must stay out of the public file set.
- Optional dependency extras: `real` for xArm SDK, `rl` for rsl-rl training/evaluation, and `showcase` for the packaging showcase scipy dependency.

### Changed

- Public source tree slimmed for GitHub release: final GLB visual assets remain bundled, while raw/source GLBs and relocalize metrics are no longer part of the public surface.
- Default `requirements.txt` now contains only baseline simulation/viewer dependencies; advanced real-robot and RL dependencies are opt-in extras.
- xArm6 1305 URDF collision entries now reference `meshes/xarm6_1305/collision/*.obj` instead of reusing visual STL meshes.
- Standalone Gripper G2 and Bio Gripper G2 URDFs now point to repository-local mesh paths so all public URDF mesh references resolve.

### Removed

- Public asset-regeneration scripts (`vendor_*`, `relocalize_*`, `generate_*_combo_urdf.py`, `verify_*_assets.py`) from `scripts/`; generated final URDF/GLB assets remain available.
- `ufactory.dynamics_pose_selection`, `scripts/select_dynamics_calib_poses.py`, and their tests; default validation poses now live in `assets/configs/dynamics_validation_pose.yaml` and are loaded through `ufactory.dynamics.poses_config`.

## [0.1.5] — 2026-06-29

### Added

- **Runtime profiles**: typed runtime profiles (joint PD, torque limits, dynamics poses, task capabilities)
- **Dynamics validation**: Genesis PD hold vs real-robot static torque validation; CLIs `dynamics-sim-check`, `dynamics-hardware-check`, `dynamics-sim-collision-check`, `dynamics-report-compare`
- **Real-robot helpers**: real-robot connection, rad/rad/s motion, hold sampling
- **`ufactory.dynamics_pose_selection`** and **`scripts/select_dynamics_calib_poses.py`**: EE y hemisphere stratified calibration pose selection
- **`ufactory.kinematics.validation`**: shared FK/IK verification CLI for generic robot examples
- Generic examples: `packaging_showcase.py`, `fk_verify_robot.py`, `ik_verify_robot.py`, `arm_reach_env.py`, `grasp_place_env.py`; expanded test suite

### Changed

- **xArm6 dynamics poses**: `home` + 20 `calib_*` points (10 y+ / 10 y−) from absolute-accuracy calibration file, replacing legacy `config_*` presets
- **Real-robot motion units**: unified **rad / rad/s**; default speed ≈0.698 rad/s (40°/s equivalent)
- **Default move strategy**: `direct` (axis-sequential caused self-collision on several calibration poses)
- Multi-robot examples slimmed to profile-driven thin wrappers

### Removed

- Public **`docs/`** directory (content moved to local `dev/` workspace)
- Two misnamed xarm6 cached calibration URDFs under `assets/urdf/xarm6/`

### Fixed

- **`speed=40` with `is_radian=True`** was interpreted as 40 rad/s and clamped to π rad/s (~180°/s); default now correctly uses `math.radians(40.0)`

## [0.1.3] — 2026-06-25

### Changed

- **Minimum Genesis World version** raised to 1.2.0 (`ViewerOptions.max_FPS` → `refresh_rate`)

### Fixed

- **Bio Gripper G2 on xArm7 (link7)**: reject mirrored pin-hole solution that sank the static GLB into the flange in Genesis preview
- **Regenerated** link5/6/7 Bio G2 visual GLBs and `relocalize_metrics.json`; updated uf850 movable attach origin

## [0.1.2] — 2026-06-22

### Added

- **`BioGripperG2` controller module** for reusable open/close control across all supported arms
- **Per-robot `bio_gripper_g2_attach` origins** computed during relocalize and written into combo URDFs
- **`robot_cli_choices()`** and short-name aliases: `xarm5` / `xarm6` / `xarm7` resolve to `*_1305` profiles
- **`tests/test_robot_registry.py`** for profile resolution and default URDF paths

### Changed

- **Bio Gripper G2 movable mount** uses canonical EE pin-hole alignment (fixes UF850 flange inversion and finger +X orientation)
- **Regenerated** Bio Gripper G2 combo URDFs, per-link GLBs, and `relocalize_metrics.json`
- **Default xArm URDF** paths now point to `*_1305.urdf` (`xarm6_urdf()` and friends); CLI/docs recommend short names `xarm6` etc.

### Fixed

- UF850 Bio Gripper G2 movable attach (`ring_gap_mm=0`, fingers toward base +X)
- `verify_bio_gripper_g2_assets.py` world-frame finger-direction checks for movable combos

## [0.1.1] — 2026-06-18

### Changed

- **Rename `bio_gripper` → `bio_gripper_g2`** across all assets, URDFs, examples, and scripts
- **Fix Bio Gripper G2 flange orientation** when mounted on robot arm (link5/link6/link7)

### Fixed

- `xarm6_1305_visual_glb_urdf()` now accepts `with_bio_gripper_g2` parameter (consistent with xarm5/xarm7/uf850)
- README `--gripper-demo` flag table now includes Bio Gripper G2

### Removed

- Diagnostic and keyframe-capture scripts moved from `scripts/` and `examples/xarm6/` to `dev/diagnostics/` (gitignored)

## [0.1.0] — 2026-06-18

### Added

- **Robot profiles:** xArm 5/6/7 (1305 variant), UF850, Lite6 with `RobotModelSpec` registry
- **End-effector support:** Gripper G2, Bio Gripper G2 (xArm/UF850), Lite6 Gripper, Lite6 Vacuum
- **GLB visual rendering** with PBR material preservation (metallic/roughness) via Genesis monkey-patching
- **Unified GLB viewer** (`examples/view_robot_glb.py`) supporting all robots and accessories
- **xArm6 reference verification:** FK/IK comparison with real robot, dynamics validation
- **Kinematic calibration:** Per-unit URDF patching from firmware YAML (SN-based eligibility)
- **RL environments:** Reach and grasp-place tasks for xArm6 (rsl-rl-lib)
- **Showcase scene:** Physical pick-place demo (xArm6 + Gripper G2 + cardboard box)
- **Multi-robot smoke tests** (headless, no hardware required)
