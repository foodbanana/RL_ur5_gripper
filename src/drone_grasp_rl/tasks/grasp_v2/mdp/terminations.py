# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 terminations besides the judge (design tex, teacher plan "5. 종료"): collision before the close, leaving after
getting near, safety. None of them carries a penalty: the episode just loses its remaining positive rewards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .judge import APPROACH, CLOSING, HOLDING, get_judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg

    from .actions import TcpIncrementAction


def drone_collision(
    env: ManagerBasedRLEnv,
    threshold: float = 0.5,
    sensor_name: str = "drone_contact",
    judge_term: str = "grasp_success",
) -> torch.Tensor:
    """Before the close command something pushes on the drone body with more than ``threshold`` [N] (the only thing
    near it is the arm)."""
    force = env.scene.sensors[sensor_name].data.net_forces_w.torch.norm(dim=-1).amax(dim=-1)
    return (get_judge(env, judge_term).phase == APPROACH) & (force > threshold)


class propeller_strike(ManagerTermBase):
    """While the motors run, a gripper point is inside a propeller sphere (radius ``radius`` around a hub, the disc
    approximated by a sphere). Points: ``points_tcp`` in the TCP frame (open finger tips and the TCP) and the camera
    body origin.

    Params: hubs (drone body frame) [m], radius [m], points_tcp [m], camera_body, judge_term, drone_body.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self._pts = torch.tensor(p["points_tcp"], device=env.device)
        self._hubs = torch.tensor(p["hubs"], device=env.device)
        robot = env.scene[p.get("robot_cfg", SceneEntityCfg("robot")).name]
        self._cam = robot.body_names.index(p["camera_body"]) if p.get("camera_body") else None
        drone = env.scene[p.get("drone_cfg", SceneEntityCfg("drone")).name]
        self._dbody = drone.body_names.index(p.get("drone_body", "body"))
        self._robot, self._drone = robot, drone

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        hubs: list[tuple[float, float, float]],
        radius: float,
        points_tcp: list[tuple[float, float, float]],
        camera_body: str | None = None,
        judge_term: str = "grasp_success",
        drone_body: str = "body",
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        drone_cfg: SceneEntityCfg = SceneEntityCfg("drone"),
    ) -> torch.Tensor:
        j = get_judge(env, judge_term)
        tcp_w, q_w = j.tcp_pose_w()
        n, k = q_w.shape[0], self._pts.shape[0]
        p_w = tcp_w[:, None] + math_utils.quat_apply(q_w[:, None].expand(-1, k, -1), self._pts[None].expand(n, -1, -1))
        if self._cam is not None:
            p_w = torch.cat([p_w, self._robot.data.body_link_pose_w.torch[:, self._cam, None, :3]], dim=1)
        dpose = self._drone.data.body_link_pose_w.torch[:, self._dbody]
        h = self._hubs.shape[0]
        hubs_w = dpose[:, None, :3] + math_utils.quat_apply(
            dpose[:, None, 3:7].expand(-1, h, -1), self._hubs[None].expand(n, -1, -1)
        )
        dist = (p_w[:, :, None] - hubs_w[:, None]).norm(dim=-1)  # (N, points, hubs)
        return (j.phase < HOLDING) & (dist.amin(dim=(1, 2)) < radius)


class left_after_near(ManagerTermBase):
    """With the gripper open, the grasp point came within ``near`` [m] of the TCP and is now farther than ``far``."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.was_near = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.was_near[slice(None) if env_ids is None else env_ids] = False

    def __call__(
        self, env: ManagerBasedRLEnv, near: float = 0.10, far: float = 0.25, judge_term: str = "grasp_success"
    ):
        j = get_judge(env, judge_term)
        self.was_near |= j.dist < near
        return self.was_near & (j.dist > far) & (j.phase == APPROACH)


def drone_pushed(
    env: ManagerBasedRLEnv,
    max_offset: float = 0.08,
    threshold: float = 0.5,
    stage: str = "any",
    action_name: str = "drone_hover",
    sensor_name: str = "drone_contact",
    judge_term: str = "grasp_success",
    drone_cfg: SceneEntityCfg = SceneEntityCfg("drone"),
) -> torch.Tensor:
    """While the fingers close, the arm touches the drone (contact force above ``threshold`` [N]) with the drone more
    than ``max_offset`` [m] from its hover target: the arm shoves the flying drone (the contact check covers only the
    time before the close). Without contact the hover tracking error is 16 mm on average, 42 mm at the 99th
    percentile, and a gust adds up to about 5 cm (no contact: not a push); the closing fingers center the waist by up
    to the capture radius (2 cm).

    ``stage`` splits the closing for the logs (two terms, the same end): ``"closing"`` before the fingers stop inside
    the grip range (an off-centre or mistimed close: a finger shoves the drone), ``"gripped"`` after it, while the
    judge waits for the confirmation (the hover controller still fights the arm as the base drags it), ``"any"``
    both."""
    ref = env.action_manager.get_term(action_name).reference_pos_w
    off = (env.scene[drone_cfg.name].data.root_pos_w.torch - ref).norm(dim=-1)
    force = env.scene.sensors[sensor_name].data.net_forces_w.torch.norm(dim=-1).amax(dim=-1)
    j = get_judge(env, judge_term)
    pushed = (j.phase == CLOSING) & (off > max_offset) & (force > threshold)
    if stage == "closing":
        return pushed & ~j.gripped
    if stage == "gripped":
        return pushed & j.gripped
    assert stage == "any", stage
    return pushed


def workspace_exit(env: ManagerBasedRLEnv, margin: float = 0.05, action_name: str = "arm_action") -> torch.Tensor:
    """Safety: the measured TCP left the workspace box by more than ``margin`` [m]."""
    arm: TcpIncrementAction = env.action_manager.get_term(action_name)
    tcp, _ = arm.tcp_pose_b()
    return ((tcp < arm._ws_lo - margin) | (tcp > arm._ws_hi + margin)).any(dim=-1)


def drone_lost(
    env: ManagerBasedRLEnv,
    min_z: float = 0.30,
    max_dist: float = 1.6,
    action_name: str = "arm_action",
    drone_cfg: SceneEntityCfg = SceneEntityCfg("drone"),
) -> torch.Tensor:
    """Safety: the drone crashed or flew off: below ``min_z`` or farther than ``max_dist`` from the arm base (base
    frame) [m]. ``max_dist`` is beyond the workspace corner (1.42 m): a held drone lifted by the arm is not lost."""
    arm: TcpIncrementAction = env.action_manager.get_term(action_name)
    bpos, bquat = arm.base_pose_w()
    drone_b = math_utils.quat_apply_inverse(bquat, env.scene[drone_cfg.name].data.root_pos_w.torch - bpos)
    return (drone_b[:, 2] < min_z) | (drone_b.norm(dim=-1) > max_dist)
