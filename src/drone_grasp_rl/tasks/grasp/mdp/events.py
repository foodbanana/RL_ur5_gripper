# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events for the drone grasp task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .frames import base_pos_w, base_quat_w

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg


def _env_ids_tensor(env: ManagerBasedEnv, env_ids: torch.Tensor | slice) -> torch.Tensor:
    """Event managers pass ``slice(None)`` for all environments (e.g. on the first reset)."""
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return env_ids


class reset_drone_at_targets(ManagerTermBase):
    """Place the drone at one of the reference positions plus a uniform offset, at rest.

    The reference positions are given in the robot base frame (the robot articulation root), so they stay
    valid when the base moves or turns. The drone keeps the base orientation. The chosen reference index
    of each environment is kept in :attr:`target_index` for logging and dataset metadata.

    Training curriculum (``near_fraction`` > 0): that fraction of the resets instead puts the drone right above the
    TCP's start position, with its grasp point ``near_height_range`` [m] above the TCP on the vertical approach line
    (plus ``near_lateral`` [m] of lateral offset). Those episodes start within reach of a grasp, so the policy
    experiences close, contact and success early; without them it learned to touch in and leave. Their
    :attr:`target_index` is -1 and :attr:`near_start` is True.

    Params:
        targets: Reference drone positions in the robot base frame [m], shape (K, 3).
        offset: Half width of the uniform offset added on each axis [m].
        near_fraction: Fraction of resets that start near the grasp.
        start_tcp_pos_b: TCP position of the robot's start pose in the base frame [m] (needed if near_fraction > 0).
        grasp_offset: Planned TCP position in the drone body frame [m].
        near_height_range: Distance of the grasp point above the start TCP [m].
        near_lateral: Half width of the uniform lateral offset of near starts [m].
        drone_cfg: The drone articulation.
        robot_cfg: The robot whose root frame is the base frame.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.targets = torch.tensor(cfg.params["targets"], dtype=torch.float32, device=env.device)
        self.target_index = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.reset_pos_b = torch.zeros(env.num_envs, 3, device=env.device)
        """Drone position in the robot base frame right after the last reset [m]."""
        self.near_start = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        """The last reset used the near-grasp curriculum start."""

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice,
        targets: list[tuple[float, float, float]],
        offset: float,
        near_fraction: float = 0.0,
        start_tcp_pos_b: tuple[float, float, float] | None = None,
        grasp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        near_height_range: tuple[float, float] = (0.0, 0.10),
        near_lateral: float = 0.003,
        drone_cfg: SceneEntityCfg = SceneEntityCfg("drone"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ):
        env_ids = _env_ids_tensor(env, env_ids)
        drone: Articulation = env.scene[drone_cfg.name]
        robot: Articulation = env.scene[robot_cfg.name]
        num = len(env_ids)

        index = torch.randint(len(self.targets), (num,), device=env.device)
        pos_b = self.targets[index] + math_utils.sample_uniform(-offset, offset, (num, 3), env.device)
        near = torch.rand(num, device=env.device) < near_fraction
        if near.any():
            # the drone has the base orientation, so drone-frame offsets are base-frame offsets
            tcp = torch.tensor(start_tcp_pos_b, device=env.device)
            grasp = torch.tensor(grasp_offset, device=env.device)
            near_pos = (tcp - grasp).repeat(num, 1)
            near_pos[:, :2] += math_utils.sample_uniform(-near_lateral, near_lateral, (num, 2), env.device)
            near_pos[:, 2] += math_utils.sample_uniform(*near_height_range, (num,), env.device)
            pos_b = torch.where(near.unsqueeze(-1), near_pos, pos_b)
            index = torch.where(near, -1, index)
        self.target_index[env_ids] = index
        self.near_start[env_ids] = near
        self.reset_pos_b[env_ids] = pos_b

        base_pos = base_pos_w(robot)[env_ids]
        base_quat = base_quat_w(robot)[env_ids]
        pos_w = base_pos + math_utils.quat_apply(base_quat, pos_b)

        drone.write_root_pose_to_sim_index(root_pose=torch.cat([pos_w, base_quat], dim=-1), env_ids=env_ids)
        drone.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num, 6, device=env.device), env_ids=env_ids)


def reset_scene_keep_base(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    reset_joint_targets: bool = False,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    motion_term: str = "base_motion",
):
    """:func:`isaaclab.envs.mdp.reset_scene_to_default`, except that a Stewart platform in continuous mode
    (``StewartMotionCfg.continuous``) keeps its joints' positions and velocities: the platform goes on moving and
    only the arm, the gripper and the drone reset. Without continuous mode it is the plain scene reset."""
    from isaaclab.envs.mdp import reset_scene_to_default

    term = env.action_manager._terms.get(motion_term)
    if term is None or not getattr(term, "continuous", False):
        reset_scene_to_default(env, env_ids, reset_joint_targets=reset_joint_targets)
        return
    env_ids = _env_ids_tensor(env, env_ids)
    robot: Articulation = env.scene[robot_cfg.name]
    keep = term.stewart_joint_ids
    pos = robot.data.joint_pos.torch[env_ids][:, keep].clone()
    vel = robot.data.joint_vel.torch[env_ids][:, keep].clone()
    reset_scene_to_default(env, env_ids, reset_joint_targets=reset_joint_targets)
    robot.write_joint_position_to_sim_index(position=pos, joint_ids=keep, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=vel, joint_ids=keep, env_ids=env_ids)


def hold_drone_in_place(
    env: ManagerBasedEnv, env_ids: torch.Tensor | slice, drone_cfg: SceneEntityCfg = SceneEntityCfg("drone")
):
    """Cancel gravity on every drone body with a permanent world-frame force.

    Stands in for the flight controller until the hover controller is added: the drone stays where the
    reset put it unless something pushes it. Each body gets its own weight, so the light rotors do not
    tilt the drone. The articulation reset clears permanent wrenches, so this must run on every reset
    (after the scene reset) and also picks up randomized masses.
    """
    env_ids = _env_ids_tensor(env, env_ids)
    drone: Articulation = env.scene[drone_cfg.name]
    mass = drone.data.body_mass.torch[env_ids]
    forces = torch.zeros(*mass.shape, 3, device=env.device)
    forces[..., 2] = -env.sim.cfg.gravity[2] * mass
    drone.permanent_wrench_composer.set_forces_and_torques_index(
        forces=forces, body_ids=list(range(drone.num_bodies)), env_ids=env_ids, is_global=True
    )
