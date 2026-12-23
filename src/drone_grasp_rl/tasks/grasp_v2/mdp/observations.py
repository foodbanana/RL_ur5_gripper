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
