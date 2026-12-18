# 2. Pick & Place: tabletop pick and place

An xArm6 with Gripper G2 grasps a randomly spawned cube in simulation, transfers it to a fixed target, and sets it down. The policy is trained from scratch with PPO.

[中文说明](README_zh.md) · [RL examples](../README.md) · [Previous: Reach](../reach/README.md)

## Setup

Run the following commands from the repository root. Pre-install `torch>=2.8` (Python 3.14 requires `>=2.9`; validated `2.15.0`) before `.[sim,rl]` (see the [examples overview](../../README.md)).

- **Optional backend (`--backend`)**: `train`, `evaluate`, `visualize`, and `run_seeds` accept `--backend {gpu,cpu}` (default `gpu`, which requires CUDA with no silent CPU fallback; pass `--backend cpu` explicitly for CPU debugging or small evaluations).
- **Validated platform & hardware recommendation**: full-scale training and benchmarks were validated on **Linux + NVIDIA GPU** (Linux + NVIDIA GPU is still recommended for full-scale `-B 2048` training at `250 Hz` / `substeps = 2`; interactive inference also requires a desktop display).

```bash
pip install -e ".[sim,rl]"
```

## Task overview

- Each episode starts at end-effector TCP `(300, 0, 300) mm` with a `50 mm` gripper gap. The `30 mm` cube spawn is sampled uniformly in `x ∈ [300, 500] mm`, `y ∈ [-200, 200] mm`, and the target is at `(300, 300) mm`.
- Control period `20 ms`, up to `400` steps. The policy takes a `70`-dimensional observation and outputs `4`-dimensional increment actions for end-effector XYZ and gripper gap, with per-step maximum increments of `5 mm` and `3 mm`.
- Success requirements: pre-lift drag ≤10 mm and tilt ≤15°; lift the cube's lowest point to ≥65 mm above the table; landing error ≤20 mm and placement tilt ≤15°; detach both fingers at 0–3 mm table clearance with gripper gap ≥35 mm, ≤1 mm additional end-effector pressing after touchdown, and hold stably for 0.2 s. Any robot-table collision counts as failure.

## Training

Training outputs are saved under `outputs/rl/pick_place/`. Run all commands below from the repository root.

### One-command training and validation

```bash
python -m examples.rl.pick_place.run_seeds \
  --seeds 1 2 3 -B 2048 --max-iterations 2000
```

Trains three seeds sequentially, runs an independent 64-episode evaluation, and records a single-environment replay. Evaluates every 50 iterations (with dual-set holdout validation on seeds `17000` + `17500` totaling 192 episodes, requiring combined success rate ≥99.4%, max pressing ≤0.8 mm, and recent training stability) and updates `model_best.pt`; stops early after two consecutive passing evaluations. Outputs are saved under each `pick_place_e2e_s<seed>/` directory, with the overall summary in `e2e_validation/summary.json`. Exits with a non-zero code if validation fails.

### Single-seed training or resume

```bash
python -m examples.rl.pick_place.train \
  -e pick_place_e2e_s1 --seed 1 -B 2048 --max-iterations 2000
```

To resume training, specify the source checkpoint and a new experiment name (`-B` must match the original run):

```bash
python -m examples.rl.pick_place.train \
  --resume outputs/rl/pick_place/pick_place_e2e_s1/model_best.pt \
  -e pick_place_e2e_s1_resume --seed 1 -B 2048 --max-iterations 200
```

`-B` is the number of parallel environments; reduce it if VRAM is insufficient. `--max-iterations` caps the training iterations; `--eval-start-iteration` defers periodic strict evaluations until that iteration; `--early-stop-evaluations 0` disables early stopping. Existing experiment directories are not overwritten; pass `-e` to use a new directory for standalone runs.

### Stable-Baselines3 training and evaluation (optional)

```bash
python -m examples.rl.pick_place.train \
  --framework sb3 -e pick_place_sb3_s1 --seed 1 -B 2048 --max-iterations 2000

python -m examples.rl.pick_place.evaluate \
  --checkpoint outputs/rl/pick_place/pick_place_sb3_s1/model_best.zip \
  -B 32 --episodes 64 --seed 18001 --min-success-rate 0.98 --max-press-mm 1.0 --quiet-episodes
```

`run_seeds.py` also accepts `--framework {rsl_rl,sb3}` (default `rsl_rl`). `--framework sb3` defaults to Stable-Baselines3 PPO and also supports SAC via `train.sb3.algorithm: SAC` (with optional `train.sb3.sac` hyperparameters) in a custom `--recipe`; other SB3 algorithms (`TD3`/`A2C`/`DDPG`) are rejected by built-in training entry points and can be driven directly via `Sb3VecEnvWrapper`. `evaluate.py`, `visualize.py`, and `train.py --resume` auto-detect the framework in strict order: **checkpoint manifest (`*.checkpoint_manifest.json`) → `config.yaml` in the same directory → file extension (`.pt` / `.zip`)**. Formal checkpoint loading still enforces manifest verification, and explicit `--framework` checks consistency rather than overriding detection (resuming also requires a matching `--recipe` algorithm).

## Benchmark

Across a 10-seed `C10` benchmark (`seeds 1..10`, `-B 2048`, up to `1200` iterations, `v0.4.0` with `JointServoDrive`, `250 Hz` firmware stepping / `substeps = 2`, `env_version = 5` native `ContactForce`, on Genesis `1.6.0` RTX 5090), **`5/10 (50.0%)`** seeds passed strict blind evaluation (`seed = 18000 + s`, 64 episodes, ≥98% success rate, ≤1.0 mm max pressing) and single-environment `GLB` replay (`7/10` reached ≥95% blind success; passing seeds: `s4`, `s6`, `s7`, `s9`, `s10`), achieving **`316/320 (98.75%)`** combined blind success across passing seeds with **`0.00`** `ik_rejects` across all seeds.

The pretrained checkpoint hosted on Hugging Face (`pick_place/xarm6-pick-place/seed-10/model_best.pt`, `1200` iterations) passes dual holdout (`191/192 = 99.48%`, max press `0.666 mm`), blind evaluation on RTX 5090 (`64/64 = 100%`) and local **NVIDIA GeForce RTX 4060 Ti (8 GB)** (`63/64 = 98.44%`), and single-environment `GLB B=1` replay (`1/1`):

| Robot + Gripper | Obs / Act Dim | Checkpoint | Dual Holdout (`17000` / `17500`) | Blind Eval (`18010`, 64 eps) | Max Press (`18010`) | Mean / Median Target Err (`18010`) | GLB `B=1` Replay |
|---|---:|---|---|---|---|---|---|
| `xarm6` + `gripper_g2` | 70 / 4 | `seed-10/model_best.pt` | **100%** (64/64) / **99.22%** (127/128) | **100%** (`64/64` RTX 5090) · **98.44%** (`63/64` RTX 4060 Ti) | `0.594 mm` (5090) · `0.646 mm` (4060 Ti) | `4.20` / `3.82 mm` (5090) · `4.46` / `4.18 mm` (4060 Ti) | **PASS** |

## Evaluation and inference

If you do not need to train from scratch locally, download the pretrained checkpoint from Hugging Face ([`UFACTORY-Developer/ufactory_genesis_rl`](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)) into `outputs/rl/pick_place/`:

```bash
# Install the Hugging Face CLI if not already available: pip install huggingface_hub
hf download UFACTORY-Developer/ufactory_genesis_rl --include "pick_place/**" --local-dir outputs/rl
```

The examples below use the downloaded checkpoint `outputs/rl/pick_place/xarm6-pick-place/seed-10/model_best.pt` (for a locally trained run, replace `--checkpoint` with `outputs/rl/pick_place/pick_place_e2e_s1/model_best.pt`). Note that `evaluate.py` accepts `--checkpoint` (`--ckpt`) only, while `-e` applies to `train.py` and `visualize.py`. Evaluate the checkpoint before running inference.

### Evaluation

The example below evaluates the hosted seed-10 checkpoint, requiring ≥98% success rate and ≤1 mm maximum pressing over 64 episodes:

```bash
python -m examples.rl.pick_place.evaluate \
  --checkpoint outputs/rl/pick_place/xarm6-pick-place/seed-10/model_best.pt \
  -B 32 --episodes 64 --seed 18010 \
  --min-success-rate 0.98 --max-press-mm 1.0 \
  --quiet-episodes --out outputs/rl/pick_place/xarm6-pick-place/seed-10/test.json
```

`--out` writes both a JSON summary and a per-episode CSV table; exits with code `1` if the thresholds are not met.

### Real-time inference and recording

```bash
# Open interactive viewer
python -m examples.rl.pick_place.visualize \
  --checkpoint outputs/rl/pick_place/xarm6-pick-place/seed-10/model_best.pt -B 1

# Record a single-episode headless video
python -m examples.rl.pick_place.visualize \
  --checkpoint outputs/rl/pick_place/xarm6-pick-place/seed-10/model_best.pt \
  -B 1 --episodes 1 --headless \
  --record outputs/rl/pick_place/xarm6-pick-place/seed-10/replay.mp4
```

`-e` specifies an experiment name under `outputs/rl/pick_place/` (`train.py` and `visualize.py` only; `visualize.py` resolves `model_best` → `model_final` → latest `model_*` for `.pt` or SB3 `.zip`); use `--checkpoint` to specify any checkpoint path explicitly. `--headless` runs without a desktop window, and `--record` specifies the MP4 output path. Keep the checkpoint, `config.yaml`, and corresponding `*.checkpoint_manifest.json` in the same directory; whenever the manifest declares normalization stats (`vec_normalize_file`), the matching `*.vec_normalize.json` must also reside in that directory and pass SHA-256 verification (disabled by the default Pick & Place recipe unless enabled via custom `--recipe`).

When running `train`, `evaluate`, or `visualize` directly, use `--recipe` and `--runtime-config` to specify custom training recipes and scene configurations. Checkpoints verify the configuration on load; retrain after modifying the task configuration.
