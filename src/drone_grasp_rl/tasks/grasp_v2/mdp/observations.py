# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 observation terms in the arm base frame (the frame of the TCP action).

First set for the scene / action / judge checks; the teacher's full input (noise levels L1/L2, sensor mode flag,
predictor outputs, grasp candidate tokens, history) is added with those modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .curriculum import LEVEL_NAMES
from .judge import get_judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .actions import TcpIncrementAction


def _arm(env: ManagerBasedEnv, action_name: str) -> TcpIncrementAction:
    return env.action_manager.get_term(action_name)


def tcp_pos_b(env: ManagerBasedEnv, action_name: str = "arm_action") -> torch.Tensor:
    """Measured TCP position in the arm base frame [m] (FK of the measured joints), (N, 3)."""
    return _arm(env, action_name).tcp_pose_b()[0]


def tcp_target_b(env: ManagerBasedEnv, action_name: str = "arm_action") -> torch.Tensor:
    """TCP target after the safety filter's Cartesian part [m], (N, 3)."""
    return _arm(env, action_name).pos_target


def drone_pos_b(
    env: ManagerBasedEnv, action_name: str = "arm_action", drone_cfg: SceneEntityCfg = SceneEntityCfg("drone")
) -> torch.Tensor:
    """Drone body origin in the arm base frame [m] (true value), (N, 3)."""
    drone = env.scene[drone_cfg.name]
    bpos, bquat = _arm(env, action_name).base_pose_w()
    return math_utils.quat_apply_inverse(bquat, drone.data.root_pos_w.torch - bpos)


def drone_lin_vel_b(
    env: ManagerBasedEnv, action_name: str = "arm_action", drone_cfg: SceneEntityCfg = SceneEntityCfg("drone")
) -> torch.Tensor:
    """Drone linear velocity in the world, expressed in the arm base frame [m/s] (true value), (N, 3)."""
    drone = env.scene[drone_cfg.name]
    _, bquat = _arm(env, action_name).base_pose_w()
    return math_utils.quat_apply_inverse(bquat, drone.data.root_lin_vel_w.torch)


def base_rpy(env: ManagerBasedEnv, action_name: str = "arm_action") -> torch.Tensor:
    """Arm base roll, pitch, yaw in the world [rad] (wrapped to +-pi), (N, 3)."""
    _, q = _arm(env, action_name).base_pose_w()
    r, p, y = math_utils.euler_xyz_from_quat(q)
    return math_utils.wrap_to_pi(torch.stack([r, p, y], dim=-1))


def grasp_in_tcp(env: ManagerBasedEnv, judge_term: str = "grasp_success") -> torch.Tensor:
    """Drone grasp point in the TCP frame [m] (true value), (N, 3)."""
    if not hasattr(env, "termination_manager"):  # shape probe while the managers are built
        return torch.zeros(env.num_envs, 3, device=env.device)
    return get_judge(env, judge_term).grasp_in_tcp()


def judge_phase(env: ManagerBasedEnv, judge_term: str = "grasp_success") -> torch.Tensor:
    """Judge phase one-hot (approach, closing, holding), (N, 3)."""
    if not hasattr(env, "termination_manager"):  # shape probe while the managers are built
        return torch.zeros(env.num_envs, 3, device=env.device)
    phase = get_judge(env, judge_term).phase.clamp(max=2)
    return torch.nn.functional.one_hot(phase, 3).float()


def drone_yaw_rel(
    env: ManagerBasedEnv, action_name: str = "arm_action", drone_cfg: SceneEntityCfg = SceneEntityCfg("drone")
) -> torch.Tensor:
    """Drone yaw relative to the arm base, (sin 2psi, cos 2psi) (the waist grip is symmetric under 180 deg), (N, 2)."""
    _, bquat = _arm(env, action_name).base_pose_w()
    q = math_utils.quat_mul(math_utils.quat_conjugate(bquat), env.scene[drone_cfg.name].data.root_quat_w.torch)
    yaw = math_utils.euler_xyz_from_quat(q)[2]
    return torch.stack([torch.sin(2.0 * yaw), torch.cos(2.0 * yaw)], dim=-1)


def gripper_yaw_error(env: ManagerBasedEnv, action_name: str = "arm_action") -> torch.Tensor:
    """Measured gripper yaw against the drone yaw estimate (``TcpIncrementAction.yaw_error``) as (sin 2d, cos 2d),
    (N, 2): tells the policy whether the yaw rule layer has turned the fingers across the waist yet."""
    d = _arm(env, action_name).yaw_error()
    return torch.stack([torch.sin(2.0 * d), torch.cos(2.0 * d)], dim=-1)


def drone_quat_b(
    env: ManagerBasedEnv, action_name: str = "arm_action", drone_cfg: SceneEntityCfg = SceneEntityCfg("drone")
) -> torch.Tensor:
    """Drone orientation in the arm base frame (xyzw, w >= 0), (N, 4)."""
    _, bquat = _arm(env, action_name).base_pose_w()
    q = math_utils.quat_mul(math_utils.quat_conjugate(bquat), env.scene[drone_cfg.name].data.root_quat_w.torch)
    return math_utils.quat_unique(q)


def drone_ang_vel_b(
    env: ManagerBasedEnv, action_name: str = "arm_action", drone_cfg: SceneEntityCfg = SceneEntityCfg("drone")
) -> torch.Tensor:
    """Drone angular velocity expressed in the arm base frame [rad/s], (N, 3)."""
    _, bquat = _arm(env, action_name).base_pose_w()
    return math_utils.quat_apply_inverse(bquat, env.scene[drone_cfg.name].data.root_ang_vel_w.torch)


def base_ang_vel(env: ManagerBasedEnv, action_name: str = "arm_action") -> torch.Tensor:
    """Arm base angular velocity in its own frame (what an IMU on the base measures) [rad/s], (N, 3)."""
    arm = _arm(env, action_name)
    d = arm._asset.data
    _, bquat = arm.base_pose_w()
    return math_utils.quat_apply_inverse(bquat, d.body_link_ang_vel_w.torch[:, arm._base_body])


def base_lin_vel_w(env: ManagerBasedEnv, action_name: str = "arm_action") -> torch.Tensor:
    """Arm base linear velocity, world frame [m/s], (N, 3)."""
    arm = _arm(env, action_name)
    return arm._asset.data.body_link_lin_vel_w.torch[:, arm._base_body]


def base_motion_state(env: ManagerBasedEnv, action_name: str = "base_motion") -> torch.Tensor:
    """Platform pose command and its velocity (x, y, z, roll, pitch, yaw), (N, 12)."""
    term = env.action_manager.get_term(action_name)
    return torch.cat([term.command, term.command_vel], dim=-1)


def gripper_closing(env: ManagerBasedEnv, action_name: str = "gripper_action") -> torch.Tensor:
    """The close command is in force (latched), (N, 1)."""
    return env.action_manager.get_term(action_name).closing.float().unsqueeze(-1)


def drone_contact_force(env: ManagerBasedEnv, sensor_name: str = "drone_contact") -> torch.Tensor:
    """Net contact force on the drone body, world frame [N], (N, 3)."""
    return env.scene.sensors[sensor_name].data.net_forces_w.torch[:, 0]


def time_left(env: ManagerBasedEnv) -> torch.Tensor:
    """Remaining episode time as a fraction, (N, 1)."""
    if not hasattr(env, "episode_length_buf"):
        return torch.ones(env.num_envs, 1, device=env.device)
    return (1.0 - env.episode_length_buf.float() / env.max_episode_length).unsqueeze(-1)


def curriculum_level(env: ManagerBasedEnv, base_term: str = "base_motion") -> torch.Tensor:
    """Curriculum level the episode plays at (critic only), 0 (C0) .. 1 (C4), (N, 1)."""
    level = env.action_manager.get_term(base_term).level
    return (level.float() / (len(LEVEL_NAMES) - 1)).unsqueeze(-1)
