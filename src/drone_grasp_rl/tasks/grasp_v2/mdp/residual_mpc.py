# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""(3R) Residual MPC (Jeon et al. 2026 style): the grasp-aware MPC (3+) plans the TCP increments, a learned policy
moves the MPC's target point by a residual of at most ``residual_max`` per axis and learns the close command (the
gripper action, as the teacher). The MPC keeps its prediction and its arm model; the residual can learn what the MPC
lacks (delay, slowing down at the close, which point of the waist), but cannot fix a wrong prediction by more than
``residual_max``. Design: the strongest learned + model-based comparison, gate 1 teacher vs (3), (3+), (3R)."""

from __future__ import annotations

from dataclasses import fields

import torch

from isaaclab.utils import configclass

from .actions import GripperCloseAction, GripperCloseActionCfg, TcpIncrementAction, TcpIncrementActionCfg


class ResidualMpcAction(TcpIncrementAction):
    """Arm action of (3R): the policy's 3 actions in [-1, 1] are the residual on the MPC target (base frame, times
    ``residual_max``); the increment passed to the safety filter is the MPC's. ``u_mpc`` (N, 3) [m] is the last MPC
    increment (an actor input, :func:`mpc_increment`)."""

    cfg: ResidualMpcActionCfg

    def __init__(self, cfg: ResidualMpcActionCfg, env):
        super().__init__(cfg, env)
        self._planner = None
        self.u_mpc = torch.zeros(self.num_envs, 3, device=self.device)
        self.residual = torch.zeros(self.num_envs, 3, device=self.device)
        self.rule_close = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # the (3+) close rule now

    def _get_planner(self):
        if self._planner is None:
            from ..baselines import BaselineCfg, ResidualPlanner

            self._planner = ResidualPlanner(self._env, BaselineCfg(**self.cfg.mpc_params))
        return self._planner

    def process_actions(self, actions: torch.Tensor):
        raw = actions.clone()
        self.residual = actions.clamp(-1.0, 1.0) * self.cfg.residual_max
        u = torch.zeros_like(self.residual)
        if hasattr(self._env, "observation_manager"):
            from .sensors import _sensor_term

            if _sensor_term(self._env, "future").out is not None and _sensor_term(self._env, "drone").out is not None:
                grip = self._env.action_manager.get_term(self.cfg.gripper_action)
                planner = self._get_planner()
                u = planner.plan_increment(self.residual, grip.closing)
                self.rule_close = planner.rule_close
        self.u_mpc = u
        super().process_actions(u / self.cfg.max_step)
        self._raw[:] = raw

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if self._planner is not None:
            m = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            m[slice(None) if env_ids is None else env_ids] = True
            self._planner.reset(m)
            self.u_mpc[m] = 0.0
            self.residual[m] = 0.0
            self.rule_close[m] = False


@configclass
class ResidualMpcActionCfg(TcpIncrementActionCfg):
    """Configuration of :class:`ResidualMpcAction`."""

    class_type: type = ResidualMpcAction
    residual_max: float = 0.03
    """Largest shift of the MPC target per axis [m]."""
    mpc_params: dict = {}
    """``BaselineCfg`` values of the inner (3+) (the tuned ones, ``baselines.TUNED_MPC_GRASP``)."""
    gripper_action: str = "gripper_action"


class ResidualGripperAction(GripperCloseAction):
    """Close command of (3R) as a residual on the inner (3+)'s close rule: where the rule says close (planned from the
    current target, :attr:`ResidualMpcAction.rule_close`, the arm term runs first), the policy's output is lowered by
    ``close_prior`` before the threshold, so with the policy's initial output near 0 the residual starts at the full
    (3+), close rule included; the policy can still close earlier (as the teacher, about 1 % per step at the start)
    or hold the rule back (output above ``close_prior + close_threshold``)."""

    cfg: ResidualGripperActionCfg

    def process_actions(self, actions: torch.Tensor):
        arm = self._env.action_manager.get_term(self.cfg.arm_action)
        shift = torch.where(arm.rule_close, -self.cfg.close_prior, 0.0)
        super().process_actions(actions + shift[:, None])
        self._raw_actions[:] = actions


@configclass
class ResidualGripperActionCfg(GripperCloseActionCfg):
    """Configuration of :class:`ResidualGripperAction`."""

    class_type: type = ResidualGripperAction
    close_prior: float = 2.5
    """Shift of the policy's close output where the (3+) rule says close (2.5: the rule closes in 99.6 % of the cases
    at the initial std 0.5 and threshold -1.16)."""
    arm_action: str = "arm_action"


def gripper_residual_from(grip: GripperCloseActionCfg, **kw) -> ResidualGripperActionCfg:
    """A :class:`ResidualGripperActionCfg` with every field of ``grip`` (except the class) and the given extras."""
    new = ResidualGripperActionCfg(**kw)
    for f in fields(grip):
        if f.name != "class_type":
            setattr(new, f.name, getattr(grip, f.name))
    return new


def residual_from(arm: TcpIncrementActionCfg, **kw) -> ResidualMpcActionCfg:
    """A :class:`ResidualMpcActionCfg` with every field of ``arm`` (except the class) and the given extras."""
    new = ResidualMpcActionCfg(**kw)
    for f in fields(arm):
        if f.name != "class_type":
            setattr(new, f.name, getattr(arm, f.name))
    return new


def mpc_increment(env, action_name: str = "arm_action") -> torch.Tensor:
    """Actor input of (3R): the inner MPC's last increment in action units (N, 3)."""
    arm = env.action_manager.get_term(action_name)
    return arm.u_mpc / arm.cfg.max_step
