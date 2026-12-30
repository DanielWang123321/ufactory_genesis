# Security policy

## Supported version

Only the current `0.4.1` development line receives security fixes. This is Alpha robotics software and is not safety-certified.

## Reporting

Do not disclose a suspected vulnerability in a public issue when it could enable unintended robot motion, code execution, calibration/manifest bypass, or credential exposure. Use GitHub's private security advisory workflow for this repository and include a minimal reproduction, affected revision and impact. Do not include real robot IP addresses, serial numbers or proprietary calibration data.

## Trust boundaries

- Treat YAML, URDF, external checkpoints, SDK feedback and inventory commands as untrusted.
- Public RL entries require a hashed `config.yaml` and `*.checkpoint_manifest.json` (plus any declared `*.vec_normalize.json`) and validate format, hashes, and task contracts before deserialization. **RSL-RL** (`.pt`) loads weights via `torch.load(..., weights_only=True)`; **Stable-Baselines3** (`.zip`) loads allowlisted algorithms (`PPO`, `SAC`, `TD3`, `A2C`, `DDPG`) via SB3's native `algo_cls.load()` (normalization stats use pickle-free JSON, while `.zip` metadata deserialization can invoke `cloudpickle`). Manifest hashes catch corruption, config mismatch, and post-export tampering, not a malicious checkpoint paired with a forged manifest from an untrusted source — load SB3 `.zip` checkpoints only from trusted sources and never bypass manifest checks.
- The public tree does not ship a legacy pickle migration CLI. If a private checkout still contains one, use it only when `--trusted-input` truthfully applies.
- Never weaken `ApprovedProgram` binding, collision checks, complete-serial calibration binding, or explicit real-motion confirmation.
- `project-check fast` (`config-assets`) checks SHA-256 integrity of `assets/manifest.json` (38 tracked config, URDF, and assembly files; `AssetStore.validate_manifest()` checks required path existence only). At runtime, fail-closed checks validate configuration formats and deterministic `config.sha256`, URDF file hashes, complete-serial calibration bindings, `CollisionExemption.urdf_sha256` bindings, and `ApprovedProgram` bindings (`program_sha256`, `config_sha256`, `urdf_sha256`, `calibration_sha256`, `scene_sha256`, robot identity, and fresh `sdk_evidence` for `servo_cartesian`).
- Collision filtering has three distinct scopes: (1) in **Genesis simulation and viewers**, Lite6 excludes only its two finger-root collision boxes (`uflite_finger1_0` and `uflite_finger2_0`) from each other via `excluded_geometry_pairs`; (2) in **MuJoCo trajectory collision checks**, `MujocoCollisionBackend(tool_root_link=...)` skips internal pairs within the flange subtree uniformly across assemblies using that backend, while retaining all checks against the rest of the arm and external obstacles with the normal 5 mm margin (`SafetyPolicy.exemptions` is currently empty — no link-wide Lite6 exemption applies); (3) **standalone asset clearance tests** (`tests/robots/test_tool_internal_clearance.py`) run `MujocoCollisionBackend` without `tool_root_link` across the full stroke to verify internal tool clearances.
- RL checkpoints are simulation-only artifacts stored under `outputs/rl/` (trained locally or downloaded from `UFACTORY-Developer/ufactory_genesis_rl`); `ufactory.training` enforces generic manifest integrity, config hashes, and optional caller-supplied `expected_action_contract`, `runtime_env_keys`, and pre-deserialization `task_validator` hooks (RSL-RL `.pt` via `weights_only=True`; SB3 `.zip` via native `algo_cls.load()`). Task-specific RL contracts (Reach 5 mm, Pick & Place `g2_calibrated_v1`) live in `ufactory_genesis_examples`. Checkpoints trained under earlier contact physics or incompatible environment contracts fail that binding by design; never bypass the mismatch for evaluation or real use. The public package contains no online real-policy execution, random-action deployment, policy session, or SDK policy-action adapter. `ufactory.deploy` was removed in v0.2.7.

Operators remain responsible for physical guarding, payload/tool validation, emergency-stop access, speed limits and site-specific risk assessment.
