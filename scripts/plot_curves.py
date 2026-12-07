"""Plot training/validation loss curves and G4 simulator success from a run directory."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def plot_run_curves(run_dir: Path, out_path: Path) -> None:
    """Plot train/val L1, train/val KL, and G4 sim success rate for a training run."""
    tb_dir = run_dir / "tb"
    metrics_csv = run_dir / "metrics.csv"

    train_steps, train_l1, train_kl = [], [], []
    if tb_dir.exists():
        ea = EventAccumulator(str(tb_dir))
        ea.Reload()
        tags = set(ea.Tags().get("scalars", []))
        if "train/l1" in tags:
            for ev in ea.Scalars("train/l1"):
                train_steps.append(ev.step)
                train_l1.append(ev.value)
        if "train/kl" in tags:
            for ev in ea.Scalars("train/kl"):
                train_kl.append(ev.value)

    eval_steps, val_l1, val_kl, sim_sr, sim_stage = [], [], [], [], []
    if metrics_csv.exists():
        with metrics_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                s = int(row["step"])
                eval_steps.append(s)
                val_l1.append(float(row["val_l1"]))
                val_kl.append(float(row["val_kl"]))
                sim_sr.append(float(row["sim_success_rate"]) if row["sim_success_rate"] else None)
                sim_stage.append(float(row["sim_mean_max_stage"]) if row["sim_mean_max_stage"] else None)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 1. L1 curve
    ax = axes[0]
    if train_steps:
        ax.plot(train_steps, train_l1, label="train L1", alpha=0.85)
    if eval_steps and any(v > 0 for v in val_l1):
        ax.plot(eval_steps, val_l1, "o-", label="val L1")
    ax.set_title("Action L1 (normalized)")
    ax.set_xlabel("step")
    ax.set_ylabel("L1")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. KL curve
    ax = axes[1]
    if train_steps and train_kl:
        ax.plot(train_steps[: len(train_kl)], train_kl, label="train KL", alpha=0.85)
    if eval_steps and any(v > 0 for v in val_kl):
        ax.plot(eval_steps, val_kl, "o-", label="val KL")
    ax.set_title("CVAE KL Divergence")
    ax.set_xlabel("step")
    ax.set_ylabel("KL")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. G4 sim evaluation
    ax = axes[2]
    valid_sim = [(s, sr, st) for s, sr, st in zip(eval_steps, sim_sr, sim_stage) if sr is not None]
    if valid_sim:
        xs = [x[0] for x in valid_sim]
        srs = [x[1] * 100.0 for x in valid_sim]
        sts = [x[2] for x in valid_sim]
        ax.plot(xs, srs, "o-", color="tab:green", label="success %")
        ax2 = ax.twinx()
        ax2.plot(xs, sts, "s--", color="tab:orange", label="mean max stage")
        ax2.set_ylim(0, 4.2)
        ax2.set_ylabel("mean max stage")
    ax.set_ylim(-5, 105)
    ax.set_title("G4 Simulator Eval (10 eps, mode A)")
    ax.set_xlabel("step")
    ax.set_ylabel("success (%)")
    ax.grid(True, alpha=0.3)

    fig.suptitle(run_dir.name)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training curves for an ACT run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_path = args.out or (args.run_dir / "curves.png")
    plot_run_curves(args.run_dir, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
