"""Watch an ACT checkpoint (or hold-pose baseline) act in MuJoCo live or on video."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from act.sim.env import make_env
from act.sim.runners import ChunkRunner, EnsembleRunner
from act.sim.watch import (
    DEFAULT_CAMS,
    HoldRunner,
    annotate_grid,
    apply_cube_xy,
    apply_push_force,
    build_camera_grid,
    default_push_body,
    get_physics,
    parse_push_force,
    patch_mujoco_renderer,
    render_cameras,
    resolve_body_id,
)
from scripts.eval_sim import load_checkpoint_policy


def _build_runner(
    policy_kind: str,
    ckpt_path: Path | None,
    mode: str,
    max_steps: int,
    ensemble_m: float,
    camera: str,
    device: torch.device,
) -> tuple[Any, dict[str, Any], str]:
    if policy_kind == "hold":
        return HoldRunner(), {}, "hold"
    if ckpt_path is None:
        raise ValueError("Provide --ckpt <path> or --policy hold")
    policy, stats, cfg = load_checkpoint_policy(ckpt_path, device)
    if mode == "chunk":
        runner: Any = ChunkRunner(policy=policy, stats=stats, device=device, camera=camera)
    else:
        runner = EnsembleRunner(
            policy=policy,
            stats=stats,
            device=device,
            ensemble_m=ensemble_m,
            max_steps=max_steps,
            camera=camera,
        )
    return runner, cfg, mode


def _capture_viewer_screenshot(
    out_path: Path, physics: Any, viewer: Any, hud_lines: list[str]
) -> None:
    """Render the active viewer.cam perspective with the viewer HUD lines overlaid."""
    import mujoco
    from PIL import ImageDraw, ImageFont

    out_path.parent.mkdir(parents=True, exist_ok=True)
    height = min(480, int(physics.model.vis.global_.offheight))
    width = min(640, int(physics.model.vis.global_.offwidth))
    renderer = mujoco.Renderer(physics.model.ptr, height=height, width=width)
    try:
        renderer.update_scene(physics.data.ptr, camera=viewer.cam)
        frame = renderer.render()
    finally:
        renderer.close()

    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    box_h = 12 + 14 * len(hud_lines)
    draw.rectangle([8, 8, 220, 8 + box_h], fill=(20, 22, 26))
    for i, line in enumerate(hud_lines):
        draw.text((14, 14 + i * 14), line, fill=(240, 244, 248), font=font)
    img.save(out_path)


def _sleep_realtime(step_wall_start: float, target_dt: float) -> None:
    remaining = target_dt - (time.perf_counter() - step_wall_start)
    if remaining > 0.0:
        time.sleep(remaining)


def _setup_episode(
    env: Any,
    runner: Any,
    seed: int,
    cube_xy: list[float] | None,
    push_body_name: str,
    has_push: bool,
) -> tuple[dict[str, Any], int | None]:
    obs, _ = env.reset(seed=seed)
    runner.reset()
    physics = get_physics(env)
    physics.data.xfrc_applied[:] = 0.0
    if cube_xy is not None:
        obs = apply_cube_xy(env, cube_xy[0], cube_xy[1])
    body_id = resolve_body_id(physics, push_body_name) if has_push else None
    return obs, body_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch an ACT policy or hold baseline in MuJoCo (3D viewer, OpenCV window, or MP4)."
    )
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to model checkpoint (.pt).")
    parser.add_argument(
        "--policy",
        choices=["act", "hold"],
        default=None,
        help="Policy type ('act' with --ckpt, or 'hold' with no model).",
    )
    parser.add_argument("--task", type=str, default=None, help="Task name (default: from ckpt or transfer_cube).")
    parser.add_argument(
        "--view",
        choices=["viewer", "window", "record"],
        default="viewer",
        help="Display mode: interactive 3D MuJoCo viewer, live OpenCV grid, or MP4 recording.",
    )
    parser.add_argument("--mode", choices=["chunk", "ensemble"], default="ensemble")
    parser.add_argument("--seed", type=int, default=1000, help="Starting seed (episode i uses seed + i).")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--ensemble-m", type=float, default=None)
    parser.add_argument("--slowmo", type=float, default=1.0, help="Slow-motion factor for live modes (2 = half speed).")
    parser.add_argument(
        "--cams",
        nargs="+",
        default=list(DEFAULT_CAMS),
        help="Cameras to show in window/record grid (policy always uses 'top').",
    )
    parser.add_argument("--cube-xy", nargs=2, type=float, default=None, metavar=("X", "Y"))
    parser.add_argument("--push-step", type=int, default=None)
    parser.add_argument("--push-force", nargs="+", type=float, default=None)
    parser.add_argument("--push-steps", type=int, default=10)
    parser.add_argument("--push-body", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for --view record.")
    parser.add_argument("--out", type=Path, default=None, help="Optional explicit MP4 path when --episodes 1.")
    parser.add_argument("--screenshot", type=Path, default=None, help="Optional PNG path captured during run.")
    parser.add_argument("--screenshot-step", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    policy_kind = args.policy or ("act" if args.ckpt is not None else None)
    if policy_kind is None:
        parser.error("Provide --ckpt <path> or --policy hold")
    if policy_kind == "act" and args.ckpt is None:
        parser.error("--policy act requires --ckpt <path>")
    if args.slowmo <= 0:
        parser.error("--slowmo must be > 0")

    force_vec = parse_push_force(args.push_force)
    has_push = force_vec is not None and args.push_step is not None

    device = torch.device(args.device)
    # Peek config first if --ckpt is used so max_steps / ensemble_m are resolved before runner init.
    peek_cfg: dict[str, Any] = {}
    if policy_kind == "act" and args.ckpt is not None:
        ckpt_meta = torch.load(args.ckpt.resolve(), map_location="cpu", weights_only=False)
        peek_cfg = ckpt_meta.get("config", {})
        del ckpt_meta

    sim_cfg = peek_cfg.get("sim_eval", {})
    task = args.task or peek_cfg.get("task", "transfer_cube")
    max_steps = args.max_steps if args.max_steps is not None else int(sim_cfg.get("max_steps", 400))
    ensemble_m = (
        args.ensemble_m if args.ensemble_m is not None else float(sim_cfg.get("ensemble_m", 0.01))
    )
    policy_cam = peek_cfg.get("camera", "top")

    runner, _, mode_label = _build_runner(
        policy_kind=policy_kind,
        ckpt_path=args.ckpt,
        mode=args.mode,
        max_steps=max_steps,
        ensemble_m=ensemble_m,
        camera=policy_cam,
        device=device,
    )

    push_body_name = args.push_body or default_push_body(task)
    target_dt = 0.02 * float(args.slowmo)

    out_dir: Path | None = None
    if args.view == "record":
        if args.out is not None and args.episodes == 1:
            out_dir = args.out.parent
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            label = "hold" if policy_kind == "hold" else f"{task}_{mode_label}"
            out_dir = args.out_dir or (REPO_ROOT / "outputs" / "watch" / f"{label}_{ts}")
        out_dir.mkdir(parents=True, exist_ok=True)

    cv2_mod = None
    win_name = f"ACT Watch ({task} | {mode_label})"
    if args.view == "window":
        import cv2

        cv2_mod = cv2
        cv2_mod.namedWindow(win_name, cv2_mod.WINDOW_NORMAL)

    viewer_ctx = None
    viewer = None
    env = make_env(task, max_steps=max_steps)
    cleanup_renderers = patch_mujoco_renderer(env) if args.view == "viewer" else None

    episode_rows: list[dict[str, Any]] = []
    screenshot_saved = False

    try:
        if args.view == "viewer":
            import mujoco.viewer

            env.reset(seed=args.seed)
            physics = get_physics(env)
            viewer_ctx = mujoco.viewer.launch_passive(physics.model.ptr, physics.data.ptr)
            viewer = viewer_ctx.__enter__()
            viewer.cam.lookat[:] = [0.0, 0.5, 0.15]
            viewer.cam.distance = 1.1
            viewer.cam.azimuth = 90.0
            viewer.cam.elevation = -30.0
            viewer.sync()

        with torch.no_grad():
            for ep_idx in range(args.episodes):
                if viewer is not None and not viewer.is_running():
                    break

                seed = args.seed + ep_idx
                if viewer is not None:
                    with viewer.lock():
                        obs, body_id = _setup_episode(
                            env, runner, seed, args.cube_xy, push_body_name, has_push
                        )
                    viewer.sync()
                else:
                    obs, body_id = _setup_episode(
                        env, runner, seed, args.cube_xy, push_body_name, has_push
                    )

                physics = get_physics(env)
                max_stage = 0
                stage = 0
                steps_run = 0
                ep_ms: list[float] = []
                frames: list[np.ndarray] = []
                user_aborted = False

                def _render_hud_frame(step_i: int, cur_stage: int, cur_max: int, ms: float, pushing: bool) -> np.ndarray:
                    cams_dict = render_cameras(env, obs, args.cams)
                    grid = build_camera_grid(cams_dict, args.cams)
                    return annotate_grid(
                        grid=grid,
                        step=step_i,
                        max_steps=max_steps,
                        stage=cur_stage,
                        max_stage=cur_max,
                        policy_ms=ms,
                        seed=seed,
                        mode_label=mode_label,
                        push_active=pushing,
                    )

                if args.view in ("window", "record"):
                    hud0 = _render_hud_frame(0, 0, 0, 0.0, False)
                    if args.view == "record":
                        frames.append(hud0)
                    else:
                        assert cv2_mod is not None
                        h0, w0 = hud0.shape[:2]
                        cv2_mod.resizeWindow(win_name, min(1280, w0), min(960, h0))
                        cv2_mod.imshow(win_name, hud0[:, :, ::-1])
                        key = cv2_mod.waitKey(1) & 0xFF
                        if key in (27, ord("q")):
                            user_aborted = True

                for step_idx in range(max_steps):
                    if user_aborted:
                        break
                    if viewer is not None and not viewer.is_running():
                        user_aborted = True
                        break

                    wall_t0 = time.perf_counter()

                    pol_t0 = time.perf_counter()
                    action = runner.act(obs)
                    policy_ms = (time.perf_counter() - pol_t0) * 1000.0
                    ep_ms.append(policy_ms)

                    if viewer is not None:
                        with viewer.lock():
                            pushing = (
                                apply_push_force(
                                    physics, body_id, step_idx, args.push_step, args.push_steps, force_vec
                                )
                                if body_id is not None
                                else False
                            )
                            obs, reward, terminated, truncated, _ = env.step(action)
                    else:
                        pushing = (
                            apply_push_force(
                                physics, body_id, step_idx, args.push_step, args.push_steps, force_vec
                            )
                            if body_id is not None
                            else False
                        )
                        obs, reward, terminated, truncated, _ = env.step(action)

                    stage = int(reward)
                    if stage > max_stage:
                        max_stage = stage
                    steps_run = step_idx + 1

                    if viewer is not None:
                        status = "SUCCESS" if max_stage >= 4 else f"stage {stage}/4"
                        hud_lines = [
                            f"seed={seed} | {mode_label}",
                            f"step={steps_run}/{max_steps}",
                            f"stage={stage} max={max_stage}",
                            f"{status} | policy={policy_ms:.2f} ms",
                        ]
                        viewer.set_texts((None, None, "\n".join(hud_lines), ""))
                        viewer.sync()
                        if (
                            args.screenshot is not None
                            and not screenshot_saved
                            and steps_run >= args.screenshot_step
                        ):
                            _capture_viewer_screenshot(args.screenshot, physics, viewer, hud_lines)
                            screenshot_saved = True
                        _sleep_realtime(wall_t0, target_dt)
                    elif args.view in ("window", "record"):
                        hud = _render_hud_frame(steps_run, stage, max_stage, policy_ms, pushing)
                        if (
                            args.screenshot is not None
                            and not screenshot_saved
                            and steps_run >= args.screenshot_step
                        ):
                            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(hud).save(args.screenshot)
                            screenshot_saved = True

                        if args.view == "record":
                            frames.append(hud)
                        else:
                            assert cv2_mod is not None
                            cv2_mod.imshow(win_name, hud[:, :, ::-1])
                            key = cv2_mod.waitKey(1) & 0xFF
                            if key in (27, ord("q")) or cv2_mod.getWindowProperty(win_name, cv2_mod.WND_PROP_VISIBLE) < 1:
                                user_aborted = True
                                break
                            _sleep_realtime(wall_t0, target_dt)

                    if stage >= 4 or terminated or truncated:
                        break

                if body_id is not None:
                    physics.data.xfrc_applied[body_id, :] = 0.0

                success = int(max_stage >= 4)
                mean_ep_ms = float(np.mean(ep_ms)) if ep_ms else 0.0
                episode_rows.append(
                    {
                        "seed": seed,
                        "success": success,
                        "max_stage": max_stage,
                        "steps": steps_run,
                        "mean_ms_per_step": round(mean_ep_ms, 4),
                    }
                )
                print(
                    f"[ep {ep_idx}] seed={seed} success={success} "
                    f"max_stage={max_stage} steps={steps_run} mean_ms={mean_ep_ms:.2f}",
                    flush=True,
                )

                if args.view == "record":
                    assert out_dir is not None
                    if args.out is not None and args.episodes == 1:
                        video_path = args.out
                    else:
                        video_path = out_dir / f"ep_{ep_idx:03d}_seed_{seed}.mp4"
                    imageio.mimsave(video_path, frames, fps=50, macro_block_size=1)
                    if args.screenshot is not None and not screenshot_saved and frames:
                        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(frames[-1]).save(args.screenshot)
                        screenshot_saved = True

                if user_aborted:
                    break

        n_eps = len(episode_rows)
        n_succ = sum(r["success"] for r in episode_rows)
        sr_pct = (100.0 * n_succ / n_eps) if n_eps > 0 else 0.0
        mean_stage = float(np.mean([r["max_stage"] for r in episode_rows])) if episode_rows else 0.0
        mean_ms = float(np.mean([r["mean_ms_per_step"] for r in episode_rows])) if episode_rows else 0.0
        print(
            f"[SUMMARY] task={task} policy={mode_label} view={args.view} "
            f"episodes={n_eps} success={n_succ}/{n_eps} ({sr_pct:.1f}%) "
            f"mean_max_stage={mean_stage:.2f} mean_ms={mean_ms:.2f}",
            flush=True,
        )

        if args.view == "record" and out_dir is not None and episode_rows:
            csv_path = out_dir / "episodes.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["seed", "success", "max_stage", "steps", "mean_ms_per_step"]
                )
                writer.writeheader()
                writer.writerows(episode_rows)
            summary = {
                "task": task,
                "checkpoint": str(args.ckpt) if args.ckpt else "hold",
                "mode": mode_label,
                "episodes": n_eps,
                "seed_start": args.seed,
                "success_rate": (n_succ / n_eps) if n_eps else 0.0,
                "mean_max_stage": mean_stage,
                "mean_ms_per_step": mean_ms,
                "cube_xy": args.cube_xy,
                "push_step": args.push_step,
                "push_force": force_vec.tolist() if force_vec is not None else None,
                "push_steps": args.push_steps if has_push else None,
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[RECORDED] {out_dir}", flush=True)
    finally:
        if viewer_ctx is not None:
            viewer_ctx.__exit__(None, None, None)
        if cleanup_renderers is not None:
            cleanup_renderers()
        if cv2_mod is not None:
            cv2_mod.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
