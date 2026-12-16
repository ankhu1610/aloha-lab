"""Visualization and stress-test helpers for watching policies in MuJoCo."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_CAMS: tuple[str, ...] = ("top", "angle", "left_wrist", "right_wrist")

_TASK_PUSH_BODY: dict[str, str] = {
    "transfer_cube": "box",
    "insertion": "peg",
    "cube_in_bowl": "box",
}


class HoldRunner:
    """No-op policy runner that holds the initial joint pose from reset."""

    def __init__(self) -> None:
        self._hold_action: np.ndarray | None = None

    def reset(self) -> None:
        self._hold_action = None

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        if self._hold_action is None:
            self._hold_action = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
        return self._hold_action


def parse_push_force(values: Sequence[float] | None) -> np.ndarray | None:
    """Convert 1, 2, or 3 force components into a 3D force vector in Newtons."""
    if not values:
        return None
    if len(values) == 1:
        return np.array([float(values[0]), 0.0, 0.0], dtype=np.float64)
    if len(values) == 2:
        return np.array([float(values[0]), float(values[1]), 0.0], dtype=np.float64)
    if len(values) == 3:
        return np.array([float(values[0]), float(values[1]), float(values[2])], dtype=np.float64)
    raise ValueError(f"--push-force accepts 1 to 3 values, got {len(values)}")


def default_push_body(task: str) -> str:
    """Return the primary dynamic object body name for a task."""
    return _TASK_PUSH_BODY.get(task, "box")


def get_physics(env: Any) -> Any:
    """Return the underlying dm_control Physics object from a Gymnasium env."""
    return env.unwrapped._env.physics


def patch_mujoco_renderer(env: Any) -> Callable[[], None]:
    """Route ``physics.render`` through ``mujoco.Renderer`` to avoid GLFW conflicts with ``launch_passive``."""
    import mujoco

    physics = get_physics(env)
    renderers: dict[tuple[int, int], Any] = {}
    orig_render = physics.render

    def _mj_render(
        height: int = 240,
        width: int = 320,
        camera_id: int | str = -1,
        overlays: tuple = (),
        depth: bool = False,
        segmentation: bool = False,
        scene_option: Any = None,
        render_flag_overrides: Any = None,
    ) -> np.ndarray:
        if depth or segmentation or overlays:
            return orig_render(
                height=height,
                width=width,
                camera_id=camera_id,
                overlays=overlays,
                depth=depth,
                segmentation=segmentation,
                scene_option=scene_option,
                render_flag_overrides=render_flag_overrides,
            )
        key = (int(height), int(width))
        renderer = renderers.get(key)
        if renderer is None:
            renderer = mujoco.Renderer(physics.model.ptr, height=key[0], width=key[1])
            renderers[key] = renderer
        cam = -1 if camera_id is None else camera_id
        renderer.update_scene(physics.data.ptr, camera=cam, scene_option=scene_option)
        return renderer.render()

    physics.render = _mj_render

    def _cleanup() -> None:
        for renderer in renderers.values():
            renderer.close()
        renderers.clear()

    return _cleanup


def refresh_observation(env: Any) -> dict[str, Any]:
    """Re-read the formatted observation directly from current physics state."""
    base_env = env.unwrapped
    raw_obs = base_env._env.task.get_observation(base_env._env.physics)
    return base_env._format_raw_obs(raw_obs)


def apply_cube_xy(env: Any, x: float, y: float, z: float = 0.05) -> dict[str, Any]:
    """Place the cube at (x, y, z) by updating qpos, forwarding physics, and refreshing obs."""
    physics = get_physics(env)
    try:
        jnt_id = physics.model.name2id("red_box_joint", "joint")
        adr = int(physics.model.jnt_qposadr[jnt_id])
        physics.data.qpos[adr : adr + 7] = np.array(
            [float(x), float(y), float(z), 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
    except Exception:
        physics.data.qpos[-7:] = np.array(
            [float(x), float(y), float(z), 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
    physics.forward()
    return refresh_observation(env)


def resolve_body_id(physics: Any, body_name: str) -> int:
    """Resolve a MuJoCo body name to its integer ID."""
    return int(physics.model.name2id(body_name, "body"))


def apply_push_force(
    physics: Any,
    body_id: int,
    step_idx: int,
    push_step: int | None,
    push_steps: int,
    force_vec: np.ndarray | None,
) -> bool:
    """Apply or clear xfrc_applied on ``body_id`` for the requested step window."""
    if force_vec is None or push_step is None or push_steps <= 0:
        return False
    if push_step <= step_idx < push_step + push_steps:
        physics.data.xfrc_applied[body_id, :3] = force_vec
        physics.data.xfrc_applied[body_id, 3:] = 0.0
        return True
    physics.data.xfrc_applied[body_id, :] = 0.0
    return False


def render_cameras(
    env: Any,
    obs: dict[str, Any],
    cams: Sequence[str],
    height: int = 480,
    width: int = 640,
) -> dict[str, np.ndarray]:
    """Render RGB uint8 frames for each requested camera."""
    physics = get_physics(env)
    frames: dict[str, np.ndarray] = {}
    pixels = obs.get("pixels", {}) if isinstance(obs, dict) else {}
    for cam in cams:
        if cam in pixels and pixels[cam].shape[:2] == (height, width):
            frames[cam] = np.asarray(pixels[cam], dtype=np.uint8)
        else:
            frames[cam] = np.asarray(
                physics.render(height=height, width=width, camera_id=cam), dtype=np.uint8
            )
    return frames


def _label_tile(frame: np.ndarray, label: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    box_w = max(54, 10 + 7 * len(label))
    draw.rectangle([6, 6, box_w, 24], fill=(0, 0, 0))
    draw.text((10, 9), label, fill=(255, 255, 255), font=font)
    return np.asarray(img, dtype=np.uint8)


def build_camera_grid(
    frames_by_cam: dict[str, np.ndarray],
    cams: Sequence[str],
) -> np.ndarray:
    """Arrange 1–4 RGB camera frames into a 1x1, 1x2, or 2x2 grid."""
    if not cams:
        raise ValueError("cams must be non-empty")
    labeled = [_label_tile(frames_by_cam[c], c) for c in cams]
    h, w, c = labeled[0].shape
    if len(labeled) == 1:
        return labeled[0]
    if len(labeled) == 2:
        return np.concatenate(labeled, axis=1)
    if len(labeled) <= 4:
        while len(labeled) < 4:
            labeled.append(np.zeros((h, w, c), dtype=np.uint8))
        top_row = np.concatenate(labeled[:2], axis=1)
        bot_row = np.concatenate(labeled[2:4], axis=1)
        return np.concatenate([top_row, bot_row], axis=0)
    raise ValueError(f"Expected at most 4 cameras for 2x2 grid, got {len(cams)}")


def annotate_grid(
    grid: np.ndarray,
    step: int,
    max_steps: int,
    stage: int,
    max_stage: int,
    policy_ms: float,
    seed: int,
    mode_label: str,
    push_active: bool = False,
) -> np.ndarray:
    """Prepend a 48 px HUD header bar showing step, stage, max_stage, SUCCESS, and policy ms."""
    _, width, _ = grid.shape
    header_h = 48
    header = Image.new("RGB", (width, header_h), color=(20, 22, 26))
    draw = ImageDraw.Draw(header)
    font = ImageFont.load_default()

    success = max_stage >= 4
    status_text = "SUCCESS" if success else f"stage {stage}/4"
    status_bg = (28, 130, 58) if success else (55, 62, 74)

    left_text = (
        f"seed:{seed}  {mode_label}  step:{step:03d}/{max_steps}  "
        f"stage:{stage}  max_stage:{max_stage}  policy:{policy_ms:.2f} ms"
    )
    if push_active:
        left_text += "  [PUSH]"
    draw.text((12, 16), left_text, fill=(240, 244, 248), font=font)

    badge_w = 110
    draw.rectangle([width - badge_w - 12, 10, width - 12, header_h - 10], fill=status_bg)
    draw.text((width - badge_w + 10, 17), status_text, fill=(255, 255, 255), font=font)

    header_np = np.asarray(header, dtype=np.uint8)
    return np.concatenate([header_np, grid], axis=0)
