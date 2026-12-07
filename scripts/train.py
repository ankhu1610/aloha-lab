"""CLI entrypoint for training ACT from scratch."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.train.trainer import train

TASK_DEFAULT_DATASETS: dict[str, str] = {
    "transfer_cube": "lerobot/aloha_sim_transfer_cube_scripted",
    "insertion": "lerobot/aloha_sim_insertion_scripted",
}


def _dataset_to_h5(dataset_repo: str) -> Path:
    name = dataset_repo.split("/")[-1]
    return REPO_ROOT / "data" / f"{name}.h5"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ACT policy.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "act_default.yaml",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--h5", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--kl-weight", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--dec-layers", type=int, default=None)
    parser.add_argument("--use-cvae", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--val-episodes", type=int, default=None)
    parser.add_argument("--train-episodes", type=int, nargs="+", default=None)
    parser.add_argument("--ckpt-every", type=int, default=None)
    parser.add_argument("--during-training-every", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if args.task is not None:
        cfg["task"] = args.task
        if args.dataset is None and args.task in TASK_DEFAULT_DATASETS:
            cfg["dataset"] = TASK_DEFAULT_DATASETS[args.task]
    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.seed is not None:
        cfg["seed"] = args.seed

    m = cfg["model"]
    if args.dropout is not None:
        m["dropout"] = args.dropout
    if args.chunk_size is not None:
        m["chunk_size"] = args.chunk_size
    if args.dec_layers is not None:
        m["dec_layers"] = args.dec_layers
    if args.use_cvae is not None:
        m["use_cvae"] = args.use_cvae

    tr = cfg["train"]
    if args.total_steps is not None:
        tr["total_steps"] = args.total_steps
    if args.batch_size is not None:
        tr["batch_size"] = args.batch_size
    if args.lr is not None:
        tr["lr"] = args.lr
    if args.lr_backbone is not None:
        tr["lr_backbone"] = args.lr_backbone
    if args.kl_weight is not None:
        tr["kl_weight"] = args.kl_weight
    if args.amp_bf16 is not None:
        tr["amp_bf16"] = args.amp_bf16
    if args.num_workers is not None:
        tr["num_workers"] = args.num_workers
    if args.val_episodes is not None:
        tr["val_episodes"] = args.val_episodes
    if args.ckpt_every is not None:
        tr["ckpt_every"] = args.ckpt_every

    se = cfg["sim_eval"]
    if args.during_training_every is not None:
        se["during_training_every"] = args.during_training_every
    if args.max_steps is not None:
        se["max_steps"] = args.max_steps

    h5_path = args.h5 or _dataset_to_h5(cfg["dataset"])
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 dataset not found: {h5_path}")

    run_name = args.run_name or f"{cfg['task']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = REPO_ROOT / "outputs" / "runs" / run_name

    val_ep_ids = [] if args.train_episodes is not None else None
    result = train(
        cfg=cfg,
        h5_path=h5_path,
        run_dir=run_dir,
        train_episode_ids=args.train_episodes,
        val_episode_ids=val_ep_ids,
        repo_root=REPO_ROOT,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
