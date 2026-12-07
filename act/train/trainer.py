"""Training loop, optimizer setup, checkpointing, and periodic simulator eval (G4)."""

from __future__ import annotations

import csv
from pathlib import Path
import random
import time
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from act.data.dataset import ChunkDataset
from act.data.normalize import compute_stats, save_stats
from act.model.act_policy import ACTPolicy
from act.sim.evaluate import evaluate
from act.train.losses import compute_act_loss


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_optimizer(policy: ACTPolicy, cfg_train: dict[str, Any]) -> torch.optim.AdamW:
    backbone_params = [p for p in policy.backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [
        p for p in policy.parameters() if p.requires_grad and id(p) not in backbone_ids
    ]
    param_groups = [
        {"params": other_params, "lr": float(cfg_train["lr"])},
        {"params": backbone_params, "lr": float(cfg_train["lr_backbone"])},
    ]
    use_fused = bool(backbone_params and backbone_params[0].is_cuda) or bool(
        other_params and other_params[0].is_cuda
    )
    return torch.optim.AdamW(
        param_groups,
        weight_decay=float(cfg_train["weight_decay"]),
        fused=use_fused,
    )


@torch.no_grad()
def evaluate_offline(
    policy: ACTPolicy,
    val_loader: DataLoader,
    device: torch.device,
    kl_weight: float,
    amp_bf16: bool,
) -> dict[str, float]:
    """Compute average offline L1, KL, and total loss over the validation loader."""
    was_training = policy.training
    policy.eval()
    totals, l1s, kls = [], [], []
    use_amp = amp_bf16 and device.type == "cuda"

    for batch in val_loader:
        image = batch["image"].to(device, non_blocking=True)
        qpos = batch["qpos"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True)
        is_pad = batch["is_pad"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            a_hat, mu, logvar = policy(image, qpos, actions, is_pad)
            total, l1, kl = compute_act_loss(
                a_hat, actions, is_pad, mu, logvar, kl_weight=kl_weight
            )
        totals.append(float(total.item()))
        l1s.append(float(l1.item()))
        kls.append(float(kl.item()))

    if was_training:
        policy.train()

    return {
        "val_total": float(np.mean(totals)) if totals else 0.0,
        "val_l1": float(np.mean(l1s)) if l1s else 0.0,
        "val_kl": float(np.mean(kls)) if kls else 0.0,
    }


def _save_checkpoint(
    path: Path,
    step: int,
    policy: ACTPolicy,
    optimizer: torch.optim.Optimizer,
    stats: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "stats": stats,
            "config": cfg,
        },
        path,
    )


def train(
    cfg: dict[str, Any],
    h5_path: Path,
    run_dir: Path,
    train_episode_ids: list[int] | None = None,
    val_episode_ids: list[int] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run ACT training with TensorBoard logging, checkpointing, and periodic sim eval."""
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(cfg.get("seed", 0)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    with h5py.File(h5_path, "r") as h5:
        num_episodes = int(h5.attrs["num_episodes"])
        if train_episode_ids is None and val_episode_ids is None:
            val_n = int(cfg["train"].get("val_episodes", 5))
            if val_n >= num_episodes:
                raise ValueError(
                    f"val_episodes={val_n} must be < num_episodes={num_episodes}"
                )
            train_episode_ids = list(range(0, num_episodes - val_n))
            val_episode_ids = list(range(num_episodes - val_n, num_episodes))
        elif train_episode_ids is None:
            val_set = set(val_episode_ids or [])
            train_episode_ids = [i for i in range(num_episodes) if i not in val_set]
        elif val_episode_ids is None:
            val_episode_ids = []

        stats = compute_stats(h5, train_episode_ids)

    save_stats(stats, run_dir / "stats.json")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    chunk_size = int(cfg["model"]["chunk_size"])
    train_ds = ChunkDataset(h5_path, train_episode_ids, chunk_size=chunk_size, stats=stats)
    val_ds = (
        ChunkDataset(h5_path, val_episode_ids, chunk_size=chunk_size, stats=stats)
        if val_episode_ids
        else None
    )

    train_cfg = cfg["train"]
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=num_workers > 0,
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(num_workers, 2),
            pin_memory=pin_mem,
            persistent_workers=min(num_workers, 2) > 0,
        )
        if val_ds is not None
        else None
    )

    policy = ACTPolicy.from_config(cfg).to(device)
    optimizer = _build_optimizer(policy, train_cfg)

    total_steps = int(train_cfg["total_steps"])
    kl_weight = float(train_cfg["kl_weight"])
    grad_clip = float(train_cfg["grad_clip"])
    amp_bf16 = bool(train_cfg.get("amp_bf16", True))
    use_amp = amp_bf16 and device.type == "cuda"
    ckpt_every = int(train_cfg.get("ckpt_every", 10000))

    sim_cfg = cfg["sim_eval"]
    sim_every = int(sim_cfg.get("during_training_every", 10000))
    sim_episodes = int(sim_cfg.get("during_training_episodes", 10))
    seed_start = int(sim_cfg.get("seed_start", 1000))
    max_steps = int(sim_cfg.get("max_steps", 400))
    task = cfg["task"]
    camera = cfg.get("camera", "top")

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    metrics_csv = run_dir / "metrics.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["step", "train_l1", "train_kl", "train_total", "val_l1", "val_kl", "sim_success_rate", "sim_mean_max_stage"]
        )

    best_score: tuple[float, float] = (-1.0, -1.0)
    last_train_metrics = {"l1": 0.0, "kl": 0.0, "total": 0.0}
    last_val_metrics = {"val_l1": 0.0, "val_kl": 0.0, "val_total": 0.0}

    policy.train()
    data_iter = iter(train_loader)
    t_start = time.perf_counter()
    log_window_l1: list[float] = []
    log_window_kl: list[float] = []
    log_window_tot: list[float] = []

    for step in range(1, total_steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        image = batch["image"].to(device, non_blocking=True)
        qpos = batch["qpos"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True)
        is_pad = batch["is_pad"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            a_hat, mu, logvar = policy(image, qpos, actions, is_pad)
            total_loss, l1_loss, kl_loss = compute_act_loss(
                a_hat, actions, is_pad, mu, logvar, kl_weight=kl_weight
            )

        total_loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        optimizer.step()

        l1_val = float(l1_loss.item())
        kl_val = float(kl_loss.item())
        tot_val = float(total_loss.item())
        log_window_l1.append(l1_val)
        log_window_kl.append(kl_val)
        log_window_tot.append(tot_val)

        if step % 50 == 0 or step == total_steps:
            mean_l1 = float(np.mean(log_window_l1))
            mean_kl = float(np.mean(log_window_kl))
            mean_tot = float(np.mean(log_window_tot))
            last_train_metrics = {"l1": mean_l1, "kl": mean_kl, "total": mean_tot}
            writer.add_scalar("train/l1", mean_l1, step)
            writer.add_scalar("train/kl", mean_kl, step)
            writer.add_scalar("train/total", mean_tot, step)
            log_window_l1.clear()
            log_window_kl.clear()
            log_window_tot.clear()

        if step % 500 == 0 or step == total_steps:
            elapsed = time.perf_counter() - t_start
            steps_per_sec = step / max(elapsed, 1e-6)
            print(
                f"[step {step:6d}/{total_steps}] "
                f"l1={last_train_metrics['l1']:.4f} "
                f"kl={last_train_metrics['kl']:.4f} "
                f"total={last_train_metrics['total']:.4f} "
                f"({steps_per_sec:.1f} step/s)",
                flush=True,
            )

        do_ckpt = ckpt_every > 0 and (step % ckpt_every == 0 or step == total_steps)
        do_sim = sim_every > 0 and (step % sim_every == 0 or step == total_steps)

        if do_ckpt or do_sim:
            if val_loader is not None:
                last_val_metrics = evaluate_offline(
                    policy, val_loader, device, kl_weight=kl_weight, amp_bf16=amp_bf16
                )
                writer.add_scalar("val/l1", last_val_metrics["val_l1"], step)
                writer.add_scalar("val/kl", last_val_metrics["val_kl"], step)
                writer.add_scalar("val/total", last_val_metrics["val_total"], step)

        sim_success = ""
        sim_stage = ""
        if do_sim:
            sim_dir = run_dir / f"g4_eval_step_{step:06d}"
            ckpt_step_path = ckpt_dir / f"step_{step:06d}.pt"
            summary = evaluate(
                policy=policy,
                stats=stats,
                task=task,
                out_dir=sim_dir,
                mode="chunk",
                episodes=sim_episodes,
                seed_start=seed_start,
                max_steps=max_steps,
                save_videos=2,
                camera=camera,
                device=device,
                checkpoint_path=str(ckpt_step_path),
                config=cfg,
                repo_root=repo_root,
            )
            policy.train()
            sr = float(summary["success_rate"])
            ms = float(summary["mean_max_stage"])
            sim_success = f"{sr:.4f}"
            sim_stage = f"{ms:.4f}"
            writer.add_scalar("sim/success_rate", sr, step)
            writer.add_scalar("sim/mean_max_stage", ms, step)
            print(
                f"[G4 step {step:6d}] success_rate={sr:.2%} mean_max_stage={ms:.2f} "
                f"val_l1={last_val_metrics['val_l1']:.4f}",
                flush=True,
            )
            score = (sr, ms)
            if score > best_score:
                best_score = score
                _save_checkpoint(ckpt_dir / "best.pt", step, policy, optimizer, stats, cfg)

        if do_ckpt or do_sim:
            with metrics_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        step,
                        f"{last_train_metrics['l1']:.6f}",
                        f"{last_train_metrics['kl']:.6f}",
                        f"{last_train_metrics['total']:.6f}",
                        f"{last_val_metrics['val_l1']:.6f}",
                        f"{last_val_metrics['val_kl']:.6f}",
                        sim_success,
                        sim_stage,
                    ]
                )

        if do_ckpt:
            _save_checkpoint(ckpt_dir / f"step_{step:06d}.pt", step, policy, optimizer, stats, cfg)
            _save_checkpoint(ckpt_dir / "last.pt", step, policy, optimizer, stats, cfg)

    writer.close()
    if not (ckpt_dir / "best.pt").exists():
        _save_checkpoint(ckpt_dir / "best.pt", total_steps, policy, optimizer, stats, cfg)

    return {
        "run_dir": str(run_dir),
        "best_ckpt": str(ckpt_dir / "best.pt"),
        "last_ckpt": str(ckpt_dir / "last.pt"),
        "last_train_metrics": last_train_metrics,
        "last_val_metrics": last_val_metrics,
        "best_sim_score": best_score,
    }
