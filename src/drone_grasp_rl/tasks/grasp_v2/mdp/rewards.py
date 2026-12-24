# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 teacher rewards (design tex, teacher plan "4. 보상").

Scale: the reward manager multiplies each term by ``weight * step_dt``. Per-step terms are written per second (weight
= reward per second). The potential and one-time terms divide by ``step_dt`` so that their weight is the reward itself:
``approach_potential`` with weight ``w_a`` sums to ``w_a * (d_start - d_end)``, ``grasp_success`` with weight ``R_s``
pays ``R_s * time factor`` once.

``d`` = grasp-point distance from the TCP (one grasp point, the middle of the SPRY+ waist, until the grasp candidate
library replaces it with the nearest valid candidate).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .judge import APPROACH, get_judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg

    from .actions import TcpIncrementAction


class approach_potential(ManagerTermBase):
    """Approach: ``[gamma * Phi(s_t+1) - Phi(s_t)] / dt`` with ``Phi = d_max - min(d, d_max)`` (0 far, d_max at the
    grasp point).

    The episode sum is fixed by the first and last distance, so the base motion bringing the drone closer pays nothing
    in the end (moving target), and the shaping keeps the optimal policy (Ng 1999). The first step after a reset
    pays 0 (the body data are only fresh after one physics step).

    Failure termination (any term but the judge's success; time-outs are bootstrapped by PPO): the terminal potential is
    the episode's first value ``Phi_0``, so a failed episode keeps no approach credit (only the small ``(gamma - 1) Phi
    <= 0`` per step remains) and the credit is kept only by a success. Without this the first runs rushed in, closed at
    once and let the episode end by shoving the drone (98 % ``drone_pushed`` after 1.6 s): the shaping collected on the
    way in stayed, and an early end discounted less than waiting. (Settling to the far value 0 instead charged ``Phi_0``
    for every failure, up to 15 at a 0.2 m start, since the first step pays nothing: that run turned every attempt into
    a loss.)

    Why ``Phi >= 0`` (the design wrote ``-min(d, d_max)``, the same up to a constant): standing still pays
    ``(gamma - 1) Phi`` per step. With a negative potential that is a bonus for staying far (up to 0.125 per step at
    weight 50), and with the refund above the policy stayed away from the drone and timed out (99.8 %). With
    ``Phi >= 0`` standing still pays nothing far away and costs a little near the drone.

    Params: gamma (the PPO discount), d_max [m].
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.prev = torch.zeros(env.num_envs, device=env.device)
        self.phi0 = torch.zeros(env.num_envs, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv, gamma: float, d_max: float, judge_term: str = "grasp_success"):
        j = get_judge(env, judge_term)
        phi = d_max - j.dist.clamp(max=d_max)
        self.phi0 = torch.where(self.fresh, phi, self.phi0)
        prev = torch.where(self.fresh, gamma * phi, self.prev)
        self.prev = phi
        self.fresh[:] = False
        failed = env.termination_manager.terminated & ~j.success_now
        phi_next = torch.where(failed, self.phi0, phi)
        return (gamma * phi_next - prev) / env.step_dt


class fine_alignment(ManagerTermBase):
    """Fine alignment as a potential while the gripper is open (phase APPROACH): ``[gamma K(d') - K(d)] / dt`` with
    ``K(d) = exp(-(d/0.05)^2) + exp(-(d/0.02)^2)`` (0..2; the 2 cm kernel tells 1/2/3 cm apart: 0.78/0.37/0.11).

    The design's per-step form ``w K(d)`` was farmed in the first runs (Step 0 smoke and server ``v2_teacher_a``):
    the policy parked under the drone with the gripper open and collected 18.5 of the 20 per episode, never closing
    (time-outs 86 %, no success), since a close risked an early end. As a potential, moving in pays ``w (K' - K)``
    and staying pays nothing (``(gamma - 1) K`` < 0), so the reward for alignment is kept only by going on to close.
    The kernels vanish beyond about 10 cm, so no near-zone limit is needed.

    - Phase leaves APPROACH (close command): the potential freezes at its last value and nothing more is paid.
    - Failure termination in any phase (collision, propeller strike, push, missed or slipped grasp, ...): ``K`` goes
      back to the episode's first value at the terminal state, i.e. the alignment gained is paid back, so it is kept
      only by a success (as for the approach). Time-outs are bootstrapped by PPO and pay the usual difference.
    - The first step after a reset pays 0. Weight ``w``: the reward for coming from far to d = 0 is ``2 w``.

    Params: gamma (the PPO discount), sigma_wide, sigma_fine [m].
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.prev = torch.zeros(env.num_envs, device=env.device)
        self.phi0 = torch.zeros(env.num_envs, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        gamma: float,
        sigma_wide: float = 0.05,
        sigma_fine: float = 0.02,
        judge_term: str = "grasp_success",
    ) -> torch.Tensor:
        j = get_judge(env, judge_term)
        d = j.dist
        phi = torch.exp(-((d / sigma_wide) ** 2)) + torch.exp(-((d / sigma_fine) ** 2))
        self.phi0 = torch.where(self.fresh, phi, self.phi0)
        prev = torch.where(self.fresh, gamma * phi, self.prev)
        self.fresh[:] = False
        approach = j.phase == APPROACH
        failed = env.termination_manager.terminated & ~j.success_now
        r = torch.where(approach, gamma * phi - prev, torch.zeros_like(phi))
        r = torch.where(failed, gamma * self.phi0 - prev, r)
        self.prev = torch.where(approach, phi, prev)  # frozen after the close command
        return r / env.step_dt


def grasp_quality(
    env: ManagerBasedRLEnv, sigma_c: float, v_c: float = 0.2, judge_term: str = "grasp_success"
) -> torch.Tensor:
    """Grasp quality, once when the closing ends (confirmed or failed): ``exp(-(e_close/sigma_c)^2) *
    exp(-(v_contact/v_c)^2)``, centering and soft contact (divided by dt; weight = R_q)."""
    j = get_judge(env, judge_term)
    q = torch.exp(-((j.close_error / sigma_c) ** 2)) * torch.exp(-((j.contact_speed / v_c) ** 2))
    return q * j.closing_ended.float() / env.step_dt


def grasp_success(env: ManagerBasedRLEnv, judge_term: str = "grasp_success", time_factor: bool = True) -> torch.Tensor:
    """Hold success, once: ``0.5 + 0.5 * (T_max - T_close) / T_max`` (divided by dt; weight = R_s). Faster grasps
    get a bit more, late ones keep half (waiting for a good moment of the motion stays worth it). ``time_factor``
    False: 1 for every success (reward ablation: the time incentive removed)."""
    j = get_judge(env, judge_term)
    t_max = env.max_episode_length_s
    factor = 0.5 + 0.5 * ((t_max - j.t_close) / t_max).clamp(0.0, 1.0)
    if not time_factor:
        factor = torch.ones_like(factor)
    return factor * j.success_now.float() / env.step_dt


def action_change(env: ManagerBasedRLEnv, action_name: str = "arm_action") -> torch.Tensor:
    """``||a_t - a^exec_t-1||^2`` per second: the arm action against the increment actually executed the step
    before (after the safety filter)."""
    arm: TcpIncrementAction = env.action_manager.get_term(action_name)
    return (arm.processed_actions - arm.prev_exec_action).square().sum(dim=-1)


def near_relative_speed(env: ManagerBasedRLEnv, near: float = 0.15, judge_term: str = "grasp_success") -> torch.Tensor:
    """``||de/dt||`` in the near zone [m/s]: move with the drone when close. Absolute arm motion is not penalized
    (the arm must cancel the base motion while grasping)."""
    j = get_judge(env, judge_term)
    return j.rel_vel.norm(dim=-1) * (j.dist < near).float()


def safety_filter(env: ManagerBasedRLEnv, action_name: str = "arm_action") -> torch.Tensor:
    """Safety-filter intervention ``||a_cmd - a_filt||`` in action units (Cartesian clip / max step)."""
    arm: TcpIncrementAction = env.action_manager.get_term(action_name)
    return arm.cartesian_clip / arm.cfg.max_step
