# ACT From Scratch

A clean, from-scratch PyTorch re-implementation of **Action Chunking with Transformers (ACT)** from *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (Zhao et al., 2023), trained and evaluated in the `gym-aloha` MuJoCo simulator across all four ALOHA simulation datasets (`transfer_cube` and `insertion`, scripted and human).

## Overview

- **Model (`act/model/`):** ResNet18 visual backbone (ImageNet pretrained, frozen BatchNorm) + `1x1` Conv projection (`512` channels), 2D/1D sinusoidal positional embeddings, 4-layer CVAE style encoder (`latent_dim=32`), and DETR-style 4-layer Transformer encoder + 1-layer Transformer decoder (`hidden_dim=512`, `8` heads, `dim_feedforward=3200`, `chunk_size=100`). Total parameters: **51.6M** (`51,613,582` with CVAE; `34,232,142` with `--no-use-cvae`).
- **Data (`act/data/`):** Downloads Hugging Face LeRobot v3.0 datasets (`50` demos each), decodes MP4 observations into lazy-loaded compressed HDF5 caches (`data/*.h5`), and normalizes `qpos` and `action` using training-set statistics (`std >= 0.01`) saved inside every checkpoint.
- **Training (`act/train/`):** Masked L1 action loss + weighted KL divergence (`kl_weight=10.0`), AdamW (`lr=1e-5`), bf16 autocast, TensorBoard logging, and periodic closed-loop simulator evaluation (Gate G4) every `10,000` steps.
- **Evaluation (`act/sim/`):** Unified evaluation harness comparing **Mode A (`chunk`)** open-loop chunk execution against **Mode B (`ensemble`)** temporal ensembling (`w_i = exp(-0.01 * i)`, `i=0` oldest prediction) over `50` fixed seeds (`1000..1049`) with Wilson 95% confidence intervals and stage `1..4` breakdowns.

## Main Results (All 50 Demos, Seeds 1000–1049)

All main policies below were trained on all `50` demonstrations (`val_episodes=0`) and evaluated on `best.pt` (selected by Gate G4 simulator success rate). Approximate paper targets (`~90%`, `~50%`, `~50%`, `~20%`) reflect the targets in the architecture plan; LeRobot reference numbers were measured by running `scripts/eval_reference.py` through our identical evaluation harness.

| Dataset | Task | Mode | Success | 95% Wilson CI | Stages 1 / 2 / 3 / 4 | ms/step | Paper ACT (approx.) | LeRobot Reference (our harness) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `aloha_sim_transfer_cube_scripted` | `transfer_cube` | `chunk` | **90.0%** | [78.6%, 95.7%] | 100% / 94% / 90% / 90% | 0.10 | ~90% | — |
| `aloha_sim_transfer_cube_scripted` | `transfer_cube` | `ensemble` | **94.0%** | [83.8%, 97.9%] | 100% / 94% / 94% / 94% | 6.70 | ~90% | — |
| `aloha_sim_transfer_cube_human` | `transfer_cube` | `chunk` | **72.0%** | [58.3%, 82.5%] | 94% / 88% / 72% / 72% | 0.11 | ~50% | 72.0% [58.3%, 82.5%] |
| `aloha_sim_transfer_cube_human` | `transfer_cube` | `ensemble` | **60.0%** | [46.2%, 72.4%] | 90% / 74% / 60% / 60% | 6.91 | ~50% | 74.0% [60.4%, 84.1%] |
| `aloha_sim_insertion_scripted` | `insertion` | `chunk` | **84.0%** | [71.5%, 91.7%] | 100% / 100% / 96% / 84% | 0.11 | ~50% | — |
| `aloha_sim_insertion_scripted` | `insertion` | `ensemble` | **78.0%** | [64.8%, 87.2%] | 100% / 100% / 96% / 78% | 8.62 | ~50% | — |
| `aloha_sim_insertion_human` (`max_steps=500`) | `insertion` | `chunk` | **16.0%** | [8.3%, 28.5%] | 82% / 48% / 46% / 16% | 0.11 | ~20% | 16.0% [8.3%, 28.5%] |
| `aloha_sim_insertion_human` (`max_steps=500`) | `insertion` | `ensemble` | **14.0%** | [7.0%, 26.2%] | 82% / 58% / 54% / 14% | 6.18 | ~20% | 20.0% [11.2%, 33.0%] |

> **Note:** On `45/5` train/val splits (`*_val5`), `best.pt` reached `92.0%` (`transfer_cube_scripted` ensemble), `72.0%` (`transfer_cube_human` ensemble), `82.0%` (`insertion_scripted` chunk & ensemble), and `18.0%` (`insertion_human` ensemble). `aloha_sim_insertion_human` demos are `500` frames long (vs. `400` for the other three), so `max_steps=500` is used for both G4 checks and G5 evaluation.

## Ablation Results (Step 10 / Gate G7)

Single-factor ablations on `aloha_sim_transfer_cube_scripted` (50k steps, all 50 demos, evaluated on `best.pt` over 50 episodes in `ensemble` mode unless noted) and `aloha_sim_transfer_cube_human` (80k steps, `no_cvae`):

| Run | Dataset | Change | Mode | Success | 95% CI | Stages 1 / 2 / 3 / 4 | ms/step |
| --- | --- | --- | --- | ---: | --- | --- | ---: |
| `cube_scripted_full` | `transfer_cube_scripted` | Baseline (`k=100`, CVAE, `dec_layers=1`) | `ensemble` | **94.0%** | [83.8%, 97.9%] | 100% / 94% / 94% / 94% | 6.70 |
| `ablation_chunk_1` | `transfer_cube_scripted` | `chunk_size=1` | `ensemble` | **0.0%** | [0.0%, 7.1%] | 0% / 0% / 0% / 0% | 7.84 |
| `ablation_chunk_10` | `transfer_cube_scripted` | `chunk_size=10` | `ensemble` | **50.0%** | [36.6%, 63.4%] | 86% / 68% / 50% / 50% | 8.73 |
| `ablation_chunk_50` | `transfer_cube_scripted` | `chunk_size=50` | `ensemble` | **96.0%** | [86.5%, 98.9%] | 100% / 96% / 96% / 96% | 8.94 |
| `no_ensemble` (`cube_scripted_full`) | `transfer_cube_scripted` | Mode A (`chunk`, no retraining) | `chunk` | **90.0%** | [78.6%, 95.7%] | 100% / 94% / 90% / 90% | 0.10 |
| `ablation_no_cvae_scripted` | `transfer_cube_scripted` | `--no-use-cvae --kl-weight 0` | `ensemble` | **92.0%** | [81.2%, 96.8%] | 98% / 98% / 92% / 92% | 8.52 |
| `ablation_dec7` | `transfer_cube_scripted` | `--dec-layers 7` | `ensemble` | **92.0%** | [81.2%, 96.8%] | 100% / 94% / 92% / 92% | 12.21 |
| `cube_human_full` | `transfer_cube_human` | Baseline (`k=100`, CVAE) | `ensemble` | **60.0%** | [46.2%, 72.4%] | 90% / 74% / 60% / 60% | 6.91 |
| `ablation_no_cvae_human` | `transfer_cube_human` | `--no-use-cvae --kl-weight 0` | `ensemble` | **56.0%** | [42.3%, 68.8%] | 94% / 68% / 56% / 56% | 8.47 |

## Example Rollout Videos (Success & Failure per Task)

Videos are generated locally under `outputs/` (git-ignored) during evaluation with reward stage overlays (`1..4`):

- **Transfer Cube (`transfer_cube`):**
  - Success (`cube_scripted_full`, ensemble, seed 1000, stage 4 in 285 steps): [ep_000.mp4](./outputs/runs/cube_scripted_full/eval_ensemble_best/videos/ep_000.mp4)
  - Success (`cube_human_full`, ensemble, seed 1001, stage 4 in 266 steps): [ep_001.mp4](./outputs/runs/cube_human_full/eval_ensemble_best/videos/ep_001.mp4)
  - Failure (`cube_human_full`, ensemble, seed 1002, max stage 1 in 400 steps): [ep_002.mp4](./outputs/runs/cube_human_full/eval_ensemble_best/videos/ep_002.mp4)
- **Bimanual Insertion (`insertion`):**
  - Success (`insertion_scripted_full`, chunk, seed 1000, stage 4 in 344 steps): [ep_000.mp4](./outputs/runs/insertion_scripted_full/eval_chunk_best/videos/ep_000.mp4)
  - Success (`insertion_human_full`, ensemble, seed 1001, stage 4 in 379 steps): [ep_001.mp4](./outputs/runs/insertion_human_full/eval_ensemble_best/videos/ep_001.mp4)
  - Failure (`insertion_human_full`, ensemble, seed 1000, max stage 3 in 500 steps): [ep_000.mp4](./outputs/runs/insertion_human_full/eval_ensemble_best/videos/ep_000.mp4)

## Gate Reports

- [G0.md](./reports/G0.md) — Environment smoke test
- [G1.md](./reports/G1.md) — Data download, HDF5 caching, and open-loop replay consistency
- [G2.md](./reports/G2.md) — Untrained policy pipeline test (`chunk` & `ensemble`)
- [G3.md](./reports/G3.md) — 1-episode overfit check (offline L1 & simulator rollout)
- [G4.md](./reports/G4.md) — Training-time simulator curves (`cube_scripted_val5`)
- [G5.md](./reports/G5.md) — Final 50-episode evaluations on all 4 datasets
- [G6.md](./reports/G6.md) — LeRobot pretrained reference comparison
- [G7.md](./reports/G7.md) — Step 10 ablations

## Reproduction From a Clean Environment

### 1. Environment Setup

```bash
conda create -n act python=3.11 -y
conda activate act

# PyTorch CUDA 12.8 build (required for Blackwell sm_120 GPUs)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install gym-aloha==0.1.5 h5py huggingface_hub pyyaml tqdm matplotlib "imageio[ffmpeg]" av pandas pyarrow pytest tensorboard
pip install -e . --no-deps
```

> **Platform notes:**
> - **Linux/WSL2:** set `export MUJOCO_GL=egl` (or `osmesa` if EGL is unavailable).
> - **Windows:** if Windows Application Control blocks newer `mujoco` / `lxml` DLLs (`WinError 4551`), pin `mujoco==3.3.7 dm-control==1.0.34 lxml==5.3.0`.
> - **Optional (Step 9 reference check only):** install `lerobot` in a separate environment if its pinned dependencies conflict with your PyTorch CUDA build.

Verify CUDA, `gym-aloha`, and unit tests:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
python -c "import gymnasium as gym, gym_aloha; env = gym.make('gym_aloha/AlohaTransferCube-v0', obs_type='pixels_agent_pos'); o, _ = env.reset(seed=0); print(o['pixels']['top'].shape, o['agent_pos'].shape)"
pytest -v
```

### 2. Gate G0 — Environment Smoke Test

```bash
python scripts/g0_env_smoke.py
```

### 3. Step 1 & Gate G1 — Download Data and Verify Replay

```bash
python -m act.data.download
python scripts/g1_replay_demo.py --h5 data/aloha_sim_transfer_cube_scripted.h5 --task transfer_cube --episode 0
python scripts/g1_replay_demo.py --h5 data/aloha_sim_insertion_scripted.h5 --task insertion --episode 0
```

### 4. Gate G2 & Gate G3 — Pipeline and Overfit Checks

```bash
# Gate G2: untrained policy end-to-end check
python scripts/eval_sim.py --random-init --task transfer_cube --episodes 2 --seed-start 1000 --mode chunk --videos 2 --out-dir outputs/g2/eval_chunk
python scripts/eval_sim.py --random-init --task transfer_cube --episodes 2 --seed-start 1000 --mode ensemble --videos 2 --out-dir outputs/g2/eval_ensemble

# Gate G3: overfit single episode
python scripts/train.py --run-name g3_overfit_ep0 --task transfer_cube --train-episodes 0 --dropout 0.0 --total-steps 5000 --ckpt-every 5000 --during-training-every 0 --num-workers 2
python scripts/g3_check.py --ckpt outputs/runs/g3_overfit_ep0/ckpt/last.pt --h5 data/aloha_sim_transfer_cube_scripted.h5 --episode 0 --out outputs/g3/ep0_pred_vs_true.png
python scripts/eval_sim.py --ckpt outputs/runs/g3_overfit_ep0/ckpt/last.pt --task transfer_cube --episodes 5 --seed-start 1000 --mode chunk --videos 5 --out-dir outputs/g3/eval_chunk
```

### 5. Gates G4 & G5 — Train and Evaluate All 4 Datasets

Validation-split (`45/5`) sanity check (`cube_scripted_val5`, default config `100k` steps):

```bash
python scripts/train.py --run-name cube_scripted_val5 --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_scripted
python scripts/plot_curves.py --run-dir outputs/runs/cube_scripted_val5
```

Full 50-demo runs (`--val-episodes 0`) and 50-episode evaluations (`chunk` and `ensemble`):

```bash
# 1. Transfer Cube Scripted (50k steps)
python scripts/train.py --run-name cube_scripted_full --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_scripted --val-episodes 0 --total-steps 50000 --num-workers 4
python scripts/plot_curves.py --run-dir outputs/runs/cube_scripted_full
python scripts/eval_sim.py --ckpt outputs/runs/cube_scripted_full/ckpt/best.pt --task transfer_cube --episodes 50 --seed-start 1000 --mode chunk --videos 5 --out-dir outputs/runs/cube_scripted_full/eval_chunk_best
python scripts/eval_sim.py --ckpt outputs/runs/cube_scripted_full/ckpt/best.pt --task transfer_cube --episodes 50 --seed-start 1000 --mode ensemble --videos 5 --out-dir outputs/runs/cube_scripted_full/eval_ensemble_best

# 2. Transfer Cube Human (80k steps)
python scripts/train.py --run-name cube_human_full --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_human --val-episodes 0 --total-steps 80000 --num-workers 4
python scripts/plot_curves.py --run-dir outputs/runs/cube_human_full
python scripts/eval_sim.py --ckpt outputs/runs/cube_human_full/ckpt/best.pt --task transfer_cube --episodes 50 --seed-start 1000 --mode chunk --videos 5 --out-dir outputs/runs/cube_human_full/eval_chunk_best
python scripts/eval_sim.py --ckpt outputs/runs/cube_human_full/ckpt/best.pt --task transfer_cube --episodes 50 --seed-start 1000 --mode ensemble --videos 5 --out-dir outputs/runs/cube_human_full/eval_ensemble_best

# 3. Insertion Scripted (50k steps)
python scripts/train.py --run-name insertion_scripted_full --task insertion --dataset lerobot/aloha_sim_insertion_scripted --val-episodes 0 --total-steps 50000 --num-workers 4
python scripts/plot_curves.py --run-dir outputs/runs/insertion_scripted_full
python scripts/eval_sim.py --ckpt outputs/runs/insertion_scripted_full/ckpt/best.pt --task insertion --episodes 50 --seed-start 1000 --mode chunk --videos 5 --out-dir outputs/runs/insertion_scripted_full/eval_chunk_best
python scripts/eval_sim.py --ckpt outputs/runs/insertion_scripted_full/ckpt/best.pt --task insertion --episodes 50 --seed-start 1000 --mode ensemble --videos 5 --out-dir outputs/runs/insertion_scripted_full/eval_ensemble_best

# 4. Insertion Human (80k steps, max_steps=500 to match 500-frame demos)
python scripts/train.py --run-name insertion_human_full --task insertion --dataset lerobot/aloha_sim_insertion_human --val-episodes 0 --total-steps 80000 --max-steps 500 --num-workers 4
python scripts/plot_curves.py --run-dir outputs/runs/insertion_human_full
python scripts/eval_sim.py --ckpt outputs/runs/insertion_human_full/ckpt/best.pt --task insertion --episodes 50 --seed-start 1000 --mode chunk --max-steps 500 --videos 5 --out-dir outputs/runs/insertion_human_full/eval_chunk_best
python scripts/eval_sim.py --ckpt outputs/runs/insertion_human_full/ckpt/best.pt --task insertion --episodes 50 --seed-start 1000 --mode ensemble --max-steps 500 --videos 5 --out-dir outputs/runs/insertion_human_full/eval_ensemble_best
```

### 6. Gate G6 — LeRobot Pretrained Reference Check

```bash
python scripts/eval_reference.py --model-id lerobot/act_aloha_sim_transfer_cube_human --task transfer_cube --episodes 50 --seed-start 1000 --mode chunk --videos 5 --out-dir outputs/reference/act_aloha_sim_transfer_cube_human/eval_chunk
python scripts/eval_reference.py --model-id lerobot/act_aloha_sim_transfer_cube_human --task transfer_cube --episodes 50 --seed-start 1000 --mode ensemble --videos 5 --out-dir outputs/reference/act_aloha_sim_transfer_cube_human/eval_ensemble
python scripts/eval_reference.py --model-id lerobot/act_aloha_sim_insertion_human --task insertion --episodes 50 --seed-start 1000 --mode chunk --max-steps 500 --videos 5 --out-dir outputs/reference/act_aloha_sim_insertion_human/eval_chunk
python scripts/eval_reference.py --model-id lerobot/act_aloha_sim_insertion_human --task insertion --episodes 50 --seed-start 1000 --mode ensemble --max-steps 500 --videos 5 --out-dir outputs/reference/act_aloha_sim_insertion_human/eval_ensemble
```

### 7. Gate G7 — Step 10 Ablations

```bash
python scripts/train.py --run-name ablation_chunk_1 --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_scripted --val-episodes 0 --chunk-size 1 --total-steps 50000 --num-workers 4
python scripts/train.py --run-name ablation_chunk_10 --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_scripted --val-episodes 0 --chunk-size 10 --total-steps 50000 --num-workers 4
python scripts/train.py --run-name ablation_chunk_50 --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_scripted --val-episodes 0 --chunk-size 50 --total-steps 50000 --num-workers 4
python scripts/train.py --run-name ablation_no_cvae_scripted --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_scripted --val-episodes 0 --no-use-cvae --kl-weight 0 --total-steps 50000 --num-workers 4
python scripts/train.py --run-name ablation_no_cvae_human --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_human --val-episodes 0 --no-use-cvae --kl-weight 0 --total-steps 80000 --num-workers 4
python scripts/train.py --run-name ablation_dec7 --task transfer_cube --dataset lerobot/aloha_sim_transfer_cube_scripted --val-episodes 0 --dec-layers 7 --total-steps 50000 --num-workers 4

# Evaluate each ablation run (example for <run>):
python scripts/plot_curves.py --run-dir outputs/runs/<run>
python scripts/eval_sim.py --ckpt outputs/runs/<run>/ckpt/best.pt --task transfer_cube --episodes 50 --seed-start 1000 --mode ensemble --videos 5 --out-dir outputs/runs/<run>/eval_ensemble_best

# Summarize all 50-episode evaluations into a Markdown table
python scripts/summarize_results.py
```
