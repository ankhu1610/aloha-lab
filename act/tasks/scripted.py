"""End-effector scripted policies for custom ALOHA tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


RIGHT_BASE_XY = np.array([0.469, 0.50], dtype=np.float64)


@dataclass(frozen=True)
class Waypoint:
    t: int
    xyz: np.ndarray
    quat: np.ndarray
    gripper: float


def slerp_wxyz(qa: np.ndarray, qb: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two MuJoCo [w, x, y, z] quaternions."""
    qa = np.asarray(qa, dtype=np.float64)
    qb = np.asarray(qb, dtype=np.float64)
    if np.dot(qa, qb) < 0.0:
        qb = -qb
    if np.linalg.norm(qa - qb) < 1e-8:
        return qb / np.linalg.norm(qb)
    rot = Slerp(
        [0.0, 1.0],
        R.from_quat([[qa[1], qa[2], qa[3], qa[0]], [qb[1], qb[2], qb[3], qb[0]]]),
    )
    q_xyzw = rot([float(np.clip(alpha, 0.0, 1.0))])[0].as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def radial_grasp_pose(
    target_xyz: np.ndarray,
    base_xy: np.ndarray,
    pitch_deg: float = 60.0,
    finger_offset: float = 0.090,
    left_arm: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute gripper_link position and [w, x, y, z] quat to place fingertips at target_xyz.

    Aligns the gripper radially from ``base_xy`` toward ``target_xyz[:2]`` and pitches
    local +x downward by ``pitch_deg`` degrees so fingers approach cleanly from above.
    """
    d = np.asarray(target_xyz[:2], dtype=np.float64) - base_xy
    yaw = float(np.arctan2(d[1], d[0]))
    a = np.deg2rad(pitch_deg)
    r_dir = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
    lx = np.cos(a) * r_dir + np.array([0.0, 0.0, -np.sin(a)], dtype=np.float64)
    # Align local +y with the ViperX gripper axis; flip for the mirrored left arm.
    ly = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), r_dir)
    if left_arm:
        ly = -ly
    ly /= np.linalg.norm(ly)
    lz = np.cross(lx, ly)
    rot = np.column_stack([lx, ly, lz])
    q_xyzw = R.from_matrix(rot).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    ee_pos = np.asarray(target_xyz, dtype=np.float64) - finger_offset * lx
    return ee_pos, q_wxyz


def interpolate_waypoints(trajectory: list[Waypoint], step: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Linearly interpolate xyz/gripper and slerp quat along sorted Waypoints."""
    if step <= trajectory[0].t:
        wp = trajectory[0]
        return wp.xyz.copy(), wp.quat.copy(), wp.gripper
    if step >= trajectory[-1].t:
        wp = trajectory[-1]
        return wp.xyz.copy(), wp.quat.copy(), wp.gripper

    for idx in range(len(trajectory) - 1):
        curr = trajectory[idx]
        nxt = trajectory[idx + 1]
        if curr.t <= step < nxt.t:
            alpha = (step - curr.t) / float(nxt.t - curr.t)
            xyz = (1.0 - alpha) * curr.xyz + alpha * nxt.xyz
            quat = slerp_wxyz(curr.quat, nxt.quat, alpha)
            gripper = (1.0 - alpha) * curr.gripper + alpha * nxt.gripper
            return xyz, quat, float(gripper)

    wp = trajectory[-1]
    return wp.xyz.copy(), wp.quat.copy(), wp.gripper


class CubeInBowlScriptedPolicy:
    """Scripted EE waypoint policy for Cube into Bowl (right arm picks and drops)."""

    def __init__(self, pitch_deg: float = 60.0, finger_offset: float = 0.090) -> None:
        self.pitch_deg = float(pitch_deg)
        self.finger_offset = float(finger_offset)
        self.step_count = 0
        self.left_hold_xyz = np.zeros(3, dtype=np.float64)
        self.left_hold_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.right_traj: list[Waypoint] = []

    def generate_trajectory(self, ts_first: Any) -> None:
        obs = ts_first.observation
        mocap_left = np.asarray(obs["mocap_pose_left"], dtype=np.float64)
        mocap_right = np.asarray(obs["mocap_pose_right"], dtype=np.float64)
        self.left_hold_xyz = mocap_left[:3].copy()
        self.left_hold_quat = mocap_left[3:7].copy()

        # env_state is [cube_pose(7), bowl_pose(7)]
        env_state = np.asarray(obs["env_state"], dtype=np.float64)
        cube_xyz = env_state[:3].copy()
        bowl_xyz = env_state[7:10].copy()

        r0_xyz = mocap_right[:3].copy()
        r0_quat = mocap_right[3:7].copy()

        p_above_cube, q_cube = radial_grasp_pose(
            cube_xyz + np.array([0.0, 0.0, 0.10]),
            RIGHT_BASE_XY,
            pitch_deg=self.pitch_deg,
            finger_offset=self.finger_offset,
        )
        p_grasp_cube, _ = radial_grasp_pose(
            np.array([cube_xyz[0], cube_xyz[1], 0.018]),
            RIGHT_BASE_XY,
            pitch_deg=self.pitch_deg,
            finger_offset=self.finger_offset,
        )
        p_lift_cube, _ = radial_grasp_pose(
            np.array([cube_xyz[0], cube_xyz[1], 0.20]),
            RIGHT_BASE_XY,
            pitch_deg=self.pitch_deg,
            finger_offset=self.finger_offset,
        )
        p_above_bowl_high, q_bowl = radial_grasp_pose(
            np.array([bowl_xyz[0], bowl_xyz[1], 0.20]),
            RIGHT_BASE_XY,
            pitch_deg=self.pitch_deg,
            finger_offset=self.finger_offset,
        )
        p_above_bowl_drop, _ = radial_grasp_pose(
            np.array([bowl_xyz[0], bowl_xyz[1], 0.09]),
            RIGHT_BASE_XY,
            pitch_deg=self.pitch_deg,
            finger_offset=self.finger_offset,
        )
        p_retreat, _ = radial_grasp_pose(
            np.array([bowl_xyz[0], bowl_xyz[1], 0.25]),
            RIGHT_BASE_XY,
            pitch_deg=self.pitch_deg,
            finger_offset=self.finger_offset,
        )

        self.right_traj = [
            Waypoint(0, r0_xyz, r0_quat, 0.0),
            Waypoint(90, p_above_cube, q_cube, 1.0),
            Waypoint(130, p_grasp_cube, q_cube, 1.0),
            Waypoint(150, p_grasp_cube, q_cube, 0.0),
            Waypoint(190, p_lift_cube, q_cube, 0.0),
            Waypoint(260, p_above_bowl_high, q_bowl, 0.0),
            Waypoint(290, p_above_bowl_drop, q_bowl, 0.0),
            Waypoint(310, p_above_bowl_drop, q_bowl, 1.0),
            Waypoint(350, p_retreat, q_bowl, 1.0),
            Waypoint(400, p_retreat, q_bowl, 1.0),
        ]

    def __call__(self, ts: Any) -> np.ndarray:
        if self.step_count == 0:
            self.generate_trajectory(ts)
        r_xyz, r_quat, r_grip = interpolate_waypoints(self.right_traj, self.step_count)
        self.step_count += 1
        return np.concatenate(
            [
                self.left_hold_xyz,
                self.left_hold_quat,
                [0.0],
                r_xyz,
                r_quat,
                [r_grip],
            ]
        )
