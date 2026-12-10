"""Download LeRobot ALOHA datasets from Hugging Face and cache to HDF5."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import av
import h5py
from huggingface_hub import snapshot_download
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

DEFAULT_DATASETS: list[str] = [
    "lerobot/aloha_sim_transfer_cube_scripted",
    "lerobot/aloha_sim_transfer_cube_human",
    "lerobot/aloha_sim_insertion_scripted",
    "lerobot/aloha_sim_insertion_human",
]


def dataset_h5_path(repo_id: str, data_dir: Path) -> Path:
    """Return the local HDF5 cache path for a Hugging Face dataset repo ID."""
    name = repo_id.split("/")[-1]
    return data_dir / f"{name}.h5"


def _load_episode_metadata(snapshot_dir: Path) -> list[dict]:
    ep_files = sorted((snapshot_dir / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"No episode parquet metadata found in {snapshot_dir / 'meta' / 'episodes'}")
    rows: list[dict] = []
    for pf in ep_files:
        table = pq.read_table(pf)
        rows.extend(table.to_pylist())
    rows.sort(key=lambda r: int(r["episode_index"]))
    return rows


def _decode_video_file(video_path: Path) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames


def download_and_cache(
    repo_id: str,
    data_dir: Path,
    camera: str = "top",
    force: bool = False,
) -> Path:
    """Download a LeRobot v3.0 dataset and decode videos + states into an HDF5 file.

    Args:
        repo_id: Hugging Face dataset repository ID.
        data_dir: Directory where ``<dataset_name>.h5`` will be written.
        camera: Camera key suffix under ``observation.images.<camera>``.
        force: Re-create the HDF5 file even if it already exists.

    Returns:
        Path to the cached HDF5 file.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    h5_path = dataset_h5_path(repo_id, data_dir)
    if h5_path.exists() and not force:
        return h5_path

    snapshot_dir = Path(snapshot_download(repo_id=repo_id, repo_type="dataset"))
    info = json.loads((snapshot_dir / "meta" / "info.json").read_text(encoding="utf-8"))

    fps = int(info["fps"])
    expected_episodes = int(info["total_episodes"])
    expected_frames = int(info["total_frames"])
    video_key = f"observation.images.{camera}"
    data_path_tpl = info["data_path"]
    video_path_tpl = info["video_path"]

    ep_meta = _load_episode_metadata(snapshot_dir)
    if len(ep_meta) != expected_episodes:
        raise ValueError(
            f"{repo_id}: expected {expected_episodes} episodes in info.json, found {len(ep_meta)}"
        )

    # Group episodes by video file so each MP4 is decoded sequentially once.
    video_groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in ep_meta:
        v_chunk = int(row[f"videos/{video_key}/chunk_index"])
        v_file = int(row[f"videos/{video_key}/file_index"])
        video_groups[(v_chunk, v_file)].append(row)

    parquet_cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    def get_parquet_arrays(d_chunk: int, d_file: int) -> dict[str, np.ndarray]:
        key = (d_chunk, d_file)
        if key not in parquet_cache:
            rel_path = data_path_tpl.format(chunk_index=d_chunk, file_index=d_file)
            tbl = pq.read_table(
                snapshot_dir / rel_path,
                columns=["observation.state", "action", "episode_index", "frame_index"],
            )
            parquet_cache[key] = {
                "qpos": np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32),
                "action": np.asarray(tbl["action"].to_pylist(), dtype=np.float32),
                "episode_index": tbl["episode_index"].to_numpy(zero_copy_only=False),
                "frame_index": tbl["frame_index"].to_numpy(zero_copy_only=False),
            }
        return parquet_cache[key]

    tmp_path = h5_path.with_suffix(".h5.tmp")
    total_written_frames = 0
    episode_lengths: list[int] = [0] * expected_episodes

    try:
        with h5py.File(tmp_path, "w") as h5:
            h5.attrs["fps"] = fps
            h5.attrs["num_episodes"] = expected_episodes
            h5.attrs["source_repo"] = repo_id

            for (v_chunk, v_file), group_rows in sorted(video_groups.items()):
                v_rel = video_path_tpl.format(
                    video_key=video_key, chunk_index=v_chunk, file_index=v_file
                )
                video_frames = _decode_video_file(snapshot_dir / v_rel)

                group_rows.sort(key=lambda r: float(r[f"videos/{video_key}/from_timestamp"]))
                for row in tqdm(
                    group_rows,
                    desc=f"{repo_id.split('/')[-1]} [v{v_chunk:03d}/{v_file:03d}]",
                    unit="ep",
                ):
                    ep_idx = int(row["episode_index"])
                    ep_len = int(row["length"])
                    from_ts = float(row[f"videos/{video_key}/from_timestamp"])
                    to_ts = float(row[f"videos/{video_key}/to_timestamp"])

                    start_frame = int(round(from_ts * fps))
                    end_frame = int(round(to_ts * fps))
                    if end_frame - start_frame != ep_len:
                        raise ValueError(
                            f"Episode {ep_idx} timestamp range [{from_ts}, {to_ts}] at {fps} fps "
                            f"gives {end_frame - start_frame} frames, expected {ep_len}"
                        )
                    if end_frame > len(video_frames):
                        raise ValueError(
                            f"Episode {ep_idx} needs frames up to {end_frame}, "
                            f"but video {v_rel} has {len(video_frames)} frames"
                        )

                    ep_imgs = np.stack(video_frames[start_frame:end_frame], axis=0).astype(np.uint8)
                    if ep_imgs.shape != (ep_len, 480, 640, 3):
                        raise ValueError(
                            f"Episode {ep_idx} unexpected image shape {ep_imgs.shape}"
                        )

                    d_chunk = int(row["data/chunk_index"])
                    d_file = int(row["data/file_index"])
                    ds_from = int(row["dataset_from_index"])
                    ds_to = int(row["dataset_to_index"])
                    arrs = get_parquet_arrays(d_chunk, d_file)

                    # dataset_from_index / dataset_to_index are global indices; if multiple parquet
                    # files exist, offset by the first index in the file if needed.
                    ep_mask_from = ds_from
                    ep_mask_to = ds_to
                    if ep_mask_to > len(arrs["qpos"]):
                        # Fallback: filter by episode_index inside the chunk parquet file
                        mask = arrs["episode_index"] == ep_idx
                        ep_qpos = arrs["qpos"][mask]
                        ep_action = arrs["action"][mask]
                        ep_fidx = arrs["frame_index"][mask]
                    else:
                        ep_qpos = arrs["qpos"][ep_mask_from:ep_mask_to]
                        ep_action = arrs["action"][ep_mask_from:ep_mask_to]
                        ep_fidx = arrs["frame_index"][ep_mask_from:ep_mask_to]
                        ep_eidx = arrs["episode_index"][ep_mask_from:ep_mask_to]
                        if not np.all(ep_eidx == ep_idx):
                            raise ValueError(f"Episode index mismatch in parquet slice for ep {ep_idx}")

                    if len(ep_qpos) != ep_len or not np.array_equal(ep_fidx, np.arange(ep_len)):
                        raise ValueError(
                            f"Episode {ep_idx} state length/frame_index mismatch: len={len(ep_qpos)} vs {ep_len}"
                        )

                    grp = h5.create_group(f"episode_{ep_idx:03d}")
                    grp.create_dataset(
                        "images",
                        data=ep_imgs,
                        dtype=np.uint8,
                        chunks=(1, 480, 640, 3),
                        compression="lzf",
                    )
                    grp.create_dataset("qpos", data=ep_qpos, dtype=np.float32)
                    grp.create_dataset("action", data=ep_action, dtype=np.float32)

                    episode_lengths[ep_idx] = ep_len
                    total_written_frames += ep_len

            if total_written_frames != expected_frames:
                raise ValueError(
                    f"{repo_id}: total frames written {total_written_frames} != info.json {expected_frames}"
                )
            h5.attrs["total_frames"] = total_written_frames
            h5.attrs["episode_lengths"] = np.asarray(episode_lengths, dtype=np.int64)

        tmp_path.replace(h5_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return h5_path


def save_data_check(h5_path: Path, out_dir: Path) -> dict:
    """Verify HDF5 contents and save episode 0 action plots and 5 sample frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "r") as h5:
        num_episodes = int(h5.attrs["num_episodes"])
        fps = int(h5.attrs["fps"])
        lengths = [int(h5[f"episode_{i:03d}"]["action"].shape[0]) for i in range(num_episodes)]
        ep0_actions = h5["episode_000"]["action"][:]
        ep0_imgs = h5["episode_000"]["images"]

        # Plot all 14 action dimensions for episode 0
        fig, axes = plt.subplots(7, 2, figsize=(12, 14), sharex=True)
        t = np.arange(ep0_actions.shape[0])
        for dim in range(14):
            ax = axes[dim % 7, dim // 7]
            ax.plot(t, ep0_actions[:, dim], linewidth=1.2)
            arm = "left" if dim < 7 else "right"
            ax.set_title(f"{arm} dim {dim % 7}", fontsize=9)
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"{h5_path.stem} — Episode 0 Actions (T={ep0_actions.shape[0]})")
        fig.tight_layout()
        plot_path = out_dir / f"{h5_path.stem}_ep0_actions.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

        # Save 5 evenly spaced sample frames from episode 0
        sample_indices = np.linspace(0, ep0_imgs.shape[0] - 1, 5, dtype=int)
        fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
        for ax, idx in zip(axes, sample_indices):
            ax.imshow(ep0_imgs[idx])
            ax.set_title(f"t={idx}")
            ax.axis("off")
        fig.tight_layout()
        frames_path = out_dir / f"{h5_path.stem}_ep0_frames.png"
        fig.savefig(frames_path, dpi=150)
        plt.close(fig)

    return {
        "h5_path": str(h5_path),
        "num_episodes": num_episodes,
        "fps": fps,
        "total_frames": int(sum(lengths)),
        "min_length": int(min(lengths)),
        "max_length": int(max(lengths)),
        "unique_lengths": sorted(set(lengths)),
        "plot_path": str(plot_path),
        "frames_path": str(frames_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and cache ALOHA datasets to HDF5.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--check-dir", type=Path, default=Path("outputs/data_check"))
    parser.add_argument("--camera", type=str, default="top")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    summaries = []
    for repo_id in args.datasets:
        h5_path = download_and_cache(repo_id, args.data_dir, camera=args.camera, force=args.force)
        summary = save_data_check(h5_path, args.check_dir)
        summaries.append(summary)
        print(
            f"[OK] {repo_id}: episodes={summary['num_episodes']}, "
            f"total_frames={summary['total_frames']}, "
            f"lengths={summary['unique_lengths']}, h5={summary['h5_path']}"
        )


if __name__ == "__main__":
    main()
