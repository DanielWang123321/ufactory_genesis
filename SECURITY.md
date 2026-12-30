# Security policy

## Supported version

Only the current `0.4.1` development line receives security fixes. This is Alpha robotics software and is not safety-certified.

## Reporting

Do not disclose a suspected vulnerability in a public issue when it could enable unintended robot motion, code execution, calibration/checkpoint-metadata bypass, or credential exposure. Use GitHub's private security advisory workflow for this repository and include a minimal reproduction, affected revision and impact. Do not include real robot IP addresses, serial numbers or proprietary calibration data.

## Trust boundaries

- Treat YAML, URDF, external checkpoints, SDK feedback and `--devices` command lists as untrusted.
- Public RL entries require a `config.yaml` and `*.checkpoint_meta.json` (plus any declared `*.vec_normalize.json`) and validate format, task name, robot key, DOF, observation/action dimensions, `executor_action_contract`, and `expected_runtime_env` contract fields before deserialization. **RSL-RL** (`.pt`) loads weights via `torch.load(..., weights_only=True)`; **Stable-Baselines3** (`.zip`) loads allowlisted algorithms (`PPO`, `SAC`, `TD3`, `A2C`, `DDPG`) via SB3's native `algo_cls.load()` (normalization stats use pickle-free JSON, while `.zip` metadata deserialization can invoke `cloudpickle`). Checkpoint metadata catches config/contract mismatch, not a malicious checkpoint file from an untrusted source — load SB3 `.zip` checkpoints only from trusted sources and never bypass metadata contract checks.
- The public tree does not ship a legacy pickle migration CLI. If a private checkout still contains one, use it only when `--trusted-input` truthfully applies.
- Never weaken `CheckedProgram` execution bindings, collision checks, complete-serial calibration binding, or explicit real-motion confirmation.
- `project-check fast` (`config-assets`) calls `AssetLocator.validate_index()` to check required path existence under `assets/asset_index.json` and verifies all five default robot configs load cleanly. At runtime, fail-closed checks validate strict YAML configuration types and finite values, complete-serial calibration bindings, `SafetyLimits`, `SafetyChecker` / `CheckedProgram` checks, and `ExecutionBindings` (`robot_key`, `serial_number`, plus fresh `SdkSimReport` for `servo_cartesian`).
- Collision filtering has two distinct scopes: (1) in **Genesis simulation and viewers**, Lite6 excludes only its two finger-root collision boxes (`uflite_finger1_0` and `uflite_finger2_0`) from each other via `excluded_geometry_pairs`; (2) in **MuJoCo trajectory collision checks**, `MujocoCollisionBackend(tool_root_link=...)` skips internal pairs within the flange subtree uniformly across assemblies using that backend, while retaining all checks against the rest of the arm and external obstacles with the normal 5 mm margin; (3) **standalone asset clearance tests** (`tests/robots/test_tool_internal_clearance.py`) run `MujocoCollisionBackend` without `tool_root_link` across the full stroke to verify internal tool clearances.
- RL checkpoints are simulation-only files stored under `outputs/rl/` (trained locally or downloaded from `UFACTORY-Developer/ufactory_genesis_rl`); `ufactory.training` enforces checkpoint metadata contract fields and optional caller-supplied `expected_action_contract`, `runtime_env_keys`, `expected_runtime_env`, and pre-deserialization `task_validator` hooks (RSL-RL `.pt` via `weights_only=True`; SB3 `.zip` via native `algo_cls.load()`). Task-specific RL contracts (Reach 5 mm, Pick & Place `g2_calibrated_v1`) live in `ufactory_genesis_examples`. Checkpoints trained under earlier contact physics or incompatible environment contracts fail that binding by design; never bypass the mismatch for evaluation or real use. The public package contains no online real-policy execution, random-action deployment, policy session, or SDK policy-action adapter. `ufactory.deploy` was removed in v0.2.7.

Operators remain responsible for physical guarding, payload/tool validation, emergency-stop access, speed limits and site-specific risk assessment.
