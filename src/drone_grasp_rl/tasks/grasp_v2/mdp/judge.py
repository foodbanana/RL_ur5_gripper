# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 grasp judge from the gripper angle (no force or contact sensor), the same signal as on the real gripper.

Design (v2 tex, "한 에피소드의 흐름" steps 5-7 and the teacher plan's success definition):

- grasp confirmed: after the close command the fingers stop (angle speed below ``stall_speed``) inside the angle range
  of a grip on the drone's grasp section and stay so for ``confirm_time`` (N) s; fully closed means it missed. The
  stop matters: the closing fingers pass through the whole range at the profile speed (0.52 rad/s) on an empty close
- then the drone's motors stop (sim: thrust cut; ``was_killed`` is read by the drone controller) and the grasp is held:
  for ``hold_time`` (T_hold) s the drone's grasp point may move at most ``slip_limit`` (delta) in the gripper frame
- success at the end of the hold; failure on a miss, a closing timeout, a slip or the angle leaving the range
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg

APPROACH, CLOSING, HOLDING, SUCCESS, FAILED = 0, 1, 2, 3, 4
"""Judge phases."""
FAIL_NONE, FAIL_MISSED, FAIL_TIMEOUT, FAIL_SLIP, FAIL_OPENED = 0, 1, 2, 3, 4
"""Failure reasons: fully closed (missed), no grip within the closing timeout, slipped during the hold, angle left the
grip range during the hold."""


def get_judge(env: ManagerBasedRLEnv, term_name: str = "grasp_success") -> grasp_judge:
    return env.termination_manager.get_term_cfg(term_name).func


class grasp_judge(ManagerTermBase):
    """Termination term (success) holding the grasp state machine; the failure term and the rewards read its state.

    It must be the first termination term: the others and the rewards of the same step read what it computed.

    Params:
        gripper_joint: Leader joint of the gripper.
        angle_range: (low, high) gripper angle of a grip on the drone [rad].
        empty_angle: At or above this angle the gripper closed on nothing [rad].
        confirm_time: N [s] the fingers must stay stopped in range.
        stall_speed: Below this angle speed the fingers count as stopped [rad/s].
        hold_time: T_hold [s] after the confirmation (a curriculum term overrides it per env).
        slip_limit: delta [m], largest grasp-point motion in the gripper frame during the hold.
        close_timeout: [s] from the close command to the confirmation.
        gripper_body: Body the TCP offset is given in.
        tcp_offset: TCP position in ``gripper_body`` [m].
        grasp_offset: Grasp point in the drone body frame [m].
        gripper_action: Name of the gripper action term (its ``closing`` flag is the close command).
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        p = cfg.params
        robot: Articulation = env.scene[p.get("robot_cfg", SceneEntityCfg("robot")).name]
        drone: Articulation = env.scene[p.get("drone_cfg", SceneEntityCfg("drone")).name]
        self._robot, self._drone = robot, drone
        self._grip = robot.joint_names.index(p["gripper_joint"])
        self._gbody = robot.body_names.index(p["gripper_body"])
        self._dbody = drone.body_names.index(p.get("drone_body", "body"))
        self._tcp_off = torch.tensor(p["tcp_offset"], device=dev)
        self._grasp_off = torch.tensor(p.get("grasp_offset", (0.0, 0.0, 0.0)), device=dev)
        self.phase = torch.full((n,), APPROACH, dtype=torch.long, device=dev)
        self.fail_reason = torch.zeros(n, dtype=torch.long, device=dev)
        self.t_close = torch.zeros(n, device=dev)
        self.in_range_time = torch.zeros(n, device=dev)
        self.t_confirm = torch.zeros(n, device=dev)
        self.grasp_rel0 = torch.zeros(n, 3, device=dev)
        self.slip = torch.zeros(n, device=dev)
        self.close_error = torch.zeros(n, device=dev)
        """Grasp-point distance from the TCP when the closing ended (confirmation or failure) [m]."""
        self.dist_close = torch.zeros(n, device=dev)
        """Grasp-point distance from the TCP at the close command [m] (the design's closing-moment error)."""
        self.tilt_close = torch.zeros(n, 2, device=dev)
        """Gripper approach axis (gripper body +z) at the close command: angle from the world vertical and from the
        drone body +z [rad] (separates base tilt carried to the gripper from position lag in the evaluation)."""
        self.dist = torch.zeros(n, device=dev)
        """Grasp-point distance from the TCP at this step [m]."""
        self.rel_vel = torch.zeros(n, 3, device=dev)
        """Grasp-point velocity relative to the TCP point (world frame) at this step [m/s]."""
        self.contact_speed = torch.zeros(n, device=dev)
        """Relative speed when the fingers first stopped on something during the closing (or at its end) [m/s]."""
        self._contact_set = torch.zeros(n, dtype=torch.bool, device=dev)
        self.gripped = torch.zeros(n, dtype=torch.bool, device=dev)
        """During the closing the fingers have stopped inside the grip range (waiting for the confirmation), sticky
        until the reset: splits pushes before and after the grip (``drone_pushed``)."""
        self.closing_ended = torch.zeros(n, dtype=torch.bool, device=dev)
        """The closing ended at this step (confirmed or failed): the one-time grasp-quality reward reads it."""
        self.success_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self.failed_now = torch.zeros(n, dtype=torch.bool, device=dev)
        self.time = torch.zeros(n, device=dev)
        self.prev_angle = torch.zeros(n, device=dev)
        self.confirm_angle = torch.zeros(n, device=dev)
        """Gripper angle at the confirmation [rad]."""
        # outcome of each env's last finished episode, kept through the reset (checks, logging)
        self.last_phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_fail_reason = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_confirm_angle = torch.zeros(n, device=dev)
        self.last_slip = torch.zeros(n, device=dev)
        self.last_close_error = torch.zeros(n, device=dev)
        self.last_contact_speed = torch.zeros(n, device=dev)
        self.last_t_close = torch.zeros(n, device=dev)
        self.last_t_confirm = torch.zeros(n, device=dev)
        self.last_time = torch.zeros(n, device=dev)
        self.last_tilt_close = torch.zeros(n, 2, device=dev)
        self.last_dist_close = torch.zeros(n, device=dev)
        """Values of the episode that ended last (read by the evaluation; 0 where the gripper never closed)."""
        self.episodes_done = torch.zeros(n, dtype=torch.long, device=dev)
        self.hold_time_env: torch.Tensor | None = None
        """Per-env T_hold [s] set by the curriculum (``curriculum.HOLD_TIME``); None: the ``hold_time`` param."""

    # -- state read by other terms --
    @property
    def was_killed(self) -> torch.Tensor:
        """The drone's motors are stopped (grasp confirmed): read by the drone controller."""
        return self.phase >= HOLDING

    def gripper_angle(self) -> torch.Tensor:
        return self._robot.data.joint_pos.torch[:, self._grip]

    def tcp_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        pose = self._robot.data.body_link_pose_w.torch[:, self._gbody]
        q = pose[:, 3:7]
        return pose[:, :3] + math_utils.quat_apply(q, self._tcp_off.expand(q.shape[0], 3)), q

    def _tilts(self) -> torch.Tensor:
        """Gripper approach axis angle from the world vertical and from the drone body +z [rad], (N, 2)."""
        q = self._robot.data.body_link_pose_w.torch[:, self._gbody, 3:7]
        z = torch.tensor([0.0, 0.0, 1.0], device=q.device).expand(q.shape[0], 3)
        a = math_utils.quat_apply(q, z)
        d = math_utils.quat_apply(self._drone.data.body_link_pose_w.torch[:, self._dbody, 3:7], z)
        return torch.stack([torch.acos(a[:, 2].clamp(-1.0, 1.0)), torch.acos((a * d).sum(-1).clamp(-1.0, 1.0))], -1)

    def drone_quat_w(self) -> torch.Tensor:
        """Drone body orientation in the world, (N, 4)."""
        return self._drone.data.body_link_pose_w.torch[:, self._dbody, 3:7]

    def grasp_point_w(self) -> torch.Tensor:
        pose = self._drone.data.body_link_pose_w.torch[:, self._dbody]
        q = pose[:, 3:7]
        return pose[:, :3] + math_utils.quat_apply(q, self._grasp_off.expand(q.shape[0], 3))

    def relative_velocity_w(self) -> torch.Tensor:
        """Grasp-point velocity minus TCP-point velocity, world frame [m/s], (N, 3)."""
        rd = self._robot.data
        q = rd.body_link_pose_w.torch[:, self._gbody, 3:7]
        v_tcp = rd.body_link_lin_vel_w.torch[:, self._gbody] + torch.linalg.cross(
            rd.body_link_ang_vel_w.torch[:, self._gbody],
            math_utils.quat_apply(q, self._tcp_off.expand(q.shape[0], 3)),
            dim=-1,
        )
        dd = self._drone.data
        qd = dd.body_link_pose_w.torch[:, self._dbody, 3:7]
        v_gp = dd.body_link_lin_vel_w.torch[:, self._dbody] + torch.linalg.cross(
            dd.body_link_ang_vel_w.torch[:, self._dbody],
            math_utils.quat_apply(qd, self._grasp_off.expand(qd.shape[0], 3)),
            dim=-1,
        )
        return v_gp - v_tcp

    def grasp_in_tcp(self) -> torch.Tensor:
        """Grasp point in the TCP frame (gripper base orientation) [m], (N, 3)."""
        tcp, q = self.tcp_pose_w()
        return math_utils.quat_apply_inverse(q, self.grasp_point_w() - tcp)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.last_phase[env_ids] = self.phase[env_ids]
        self.last_fail_reason[env_ids] = self.fail_reason[env_ids]
        self.last_confirm_angle[env_ids] = self.confirm_angle[env_ids]
        self.last_slip[env_ids] = self.slip[env_ids]
        self.last_close_error[env_ids] = self.close_error[env_ids]
        self.last_contact_speed[env_ids] = self.contact_speed[env_ids]
        self.last_t_close[env_ids] = self.t_close[env_ids]
        self.last_t_confirm[env_ids] = self.t_confirm[env_ids]
        self.last_time[env_ids] = self.time[env_ids]
        self.last_tilt_close[env_ids] = self.tilt_close[env_ids]
        self.last_dist_close[env_ids] = self.dist_close[env_ids]
        self.episodes_done[env_ids] += 1
        self.confirm_angle[env_ids] = 0.0
        self.prev_angle[env_ids] = self.gripper_angle()[env_ids]
        self.phase[env_ids] = APPROACH
        self.fail_reason[env_ids] = FAIL_NONE
        self.t_close[env_ids] = 0.0
        self.in_range_time[env_ids] = 0.0
        self.t_confirm[env_ids] = 0.0
        self.grasp_rel0[env_ids] = 0.0
        self.slip[env_ids] = 0.0
        self.close_error[env_ids] = 0.0
        self.tilt_close[env_ids] = 0.0
        self.dist_close[env_ids] = 0.0
        self.contact_speed[env_ids] = 0.0
        self._contact_set[env_ids] = False
        self.gripped[env_ids] = False
        self.closing_ended[env_ids] = False
        self.success_now[env_ids] = False
        self.failed_now[env_ids] = False
        self.time[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        gripper_joint: str,
        angle_range: tuple[float, float],
        empty_angle: float,
        confirm_time: float,
        stall_speed: float,
        hold_time: float,
        slip_limit: float,
        close_timeout: float,
        gripper_body: str,
        tcp_offset: tuple[float, float, float],
        grasp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        gripper_action: str = "gripper_action",
        drone_body: str = "body",
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        drone_cfg: SceneEntityCfg = SceneEntityCfg("drone"),
    ) -> torch.Tensor:
        dt = env.step_dt
        self.time += dt
        closing = env.action_manager.get_term(gripper_action).closing
        angle = self.gripper_angle()
        speed = (angle - self.prev_angle).abs() / dt
        self.prev_angle = angle.clone()
        rel = self.grasp_in_tcp()
        self.dist = rel.norm(dim=-1)
        self.rel_vel = self.relative_velocity_w()

        start = (self.phase == APPROACH) & closing
        # torch.where / masked_fill_ throughout: boolean-index assignment makes the GPU wait on every call
        self.phase.masked_fill_(start, CLOSING)
        self.t_close = torch.where(start, self.time, self.t_close)
        self.tilt_close = torch.where(start[:, None], self._tilts(), self.tilt_close)
        self.dist_close = torch.where(start, self.dist, self.dist_close)
        self.in_range_time.masked_fill_(start, 0.0)

        in_range = (angle >= angle_range[0]) & (angle <= angle_range[1])
        is_closing = self.phase == CLOSING
        stopped_in_range = in_range & (speed < stall_speed)
        self.in_range_time = torch.where(
            is_closing & stopped_in_range, self.in_range_time + dt, torch.zeros_like(angle)
        )
        self.gripped |= is_closing & stopped_in_range
        confirmed = is_closing & (self.in_range_time >= confirm_time)
        missed = is_closing & (angle >= empty_angle)
        timeout = is_closing & ~confirmed & ~missed & (self.time - self.t_close > close_timeout)
        failed_close = (missed | timeout) & ~confirmed
        self.closing_ended = confirmed | failed_close
        # contact: the first step the closing fingers stop (on the drone or on each other), else the closing end
        touch = is_closing & ~self._contact_set & ((speed < stall_speed) & (angle > 0.05) | self.closing_ended)
        self.contact_speed = torch.where(touch, self.rel_vel.norm(dim=-1), self.contact_speed)
        self._contact_set |= touch
        self.close_error = torch.where(self.closing_ended, rel.norm(dim=-1), self.close_error)

        self.phase.masked_fill_(confirmed, HOLDING)
        self.t_confirm = torch.where(confirmed, self.time, self.t_confirm)
        self.grasp_rel0 = torch.where(confirmed[:, None], rel, self.grasp_rel0)
        self.confirm_angle = torch.where(confirmed, angle, self.confirm_angle)
        self.fail_reason.masked_fill_(missed, FAIL_MISSED)
        self.fail_reason.masked_fill_(timeout, FAIL_TIMEOUT)

        holding = (self.phase == HOLDING) & ~confirmed
        self.slip = torch.where(self.phase == HOLDING, (rel - self.grasp_rel0).norm(dim=-1), self.slip)
        slipped = holding & (self.slip > slip_limit)
        opened = holding & ~slipped & ~in_range
        self.fail_reason.masked_fill_(slipped, FAIL_SLIP)
        self.fail_reason.masked_fill_(opened, FAIL_OPENED)
        t_hold = hold_time if self.hold_time_env is None else self.hold_time_env
        held = holding & ~slipped & ~opened & (self.time - self.t_confirm >= t_hold)

        self.failed_now = failed_close | slipped | opened
        self.success_now = held
        self.phase.masked_fill_(self.failed_now, FAILED)
        self.phase.masked_fill_(held, SUCCESS)
        return held


def grasp_failed(env: ManagerBasedRLEnv, judge_term: str = "grasp_success") -> torch.Tensor:
    """Termination: the judge failed the grasp at this step (missed, timeout, slip, opened)."""
    return get_judge(env, judge_term).failed_now


class HeldTilt:
    """Tilt of the held drone while the judge holds it (motors off), for the logs (no judge condition yet): (i) the
    drone's +z axis from the world vertical (is the held drone stable), (ii) the drone's rotation relative to the
    gripper since the confirmation (does it pivot in the grip; the slip check follows only the grasp point's position,
    so a drone turning about it passes), (iii) the angle between the drone's +z axis and the gripper axis that is
    vertical at the arm's start pose (``rel``: also a grasp that was crooked from the confirmation on, which the pivot
    misses; what the wrist camera and the marker would measure on the robot). Per env: max and median over the
    holding steps (up to ``max_steps``; 200 = 6.7 s at 30 Hz), read by :meth:`pop` when the episode ends, and
    :attr:`k` the holding steps so far. Call :meth:`update` after every env step with that step's dones."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        judge_term: str = "grasp_success",
        max_steps: int = 200,
        arm_term: str = "arm_action",
    ):
        self.j = get_judge(env, judge_term)
        n, dev = env.num_envs, env.device
        self.max_steps = max_steps
        self.arm = env.action_manager._terms.get(arm_term)
        self.buf_w = torch.full((n, max_steps), float("nan"), device=dev)
        self.buf_p = torch.full((n, max_steps), float("nan"), device=dev)
        self.buf_r = torch.full((n, max_steps), float("nan"), device=dev)
        self.k = torch.zeros(n, dtype=torch.long, device=dev)
        self.q0 = torch.zeros(n, 4, device=dev)
        self.prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self._ar = torch.arange(n, device=dev)
        self._z = torch.tensor([0.0, 0.0, 1.0], device=dev)

    def update(self, dones: torch.Tensor):
        holding = (self.j.phase == HOLDING) & ~dones.bool()
        qd = self.j.drone_quat_w()
        _, qt = self.j.tcp_pose_w()
        q_rel = math_utils.quat_mul(math_utils.quat_inv(qt), qd)
        self.q0 = torch.where((holding & ~self.prev)[:, None], q_rel, self.q0)
        up = math_utils.quat_apply(qd, self._z.expand(qd.shape[0], 3))
        tilt = torch.acos(up[:, 2].clamp(-1.0, 1.0))
        pivot = 2.0 * torch.acos((q_rel * self.q0).sum(-1).abs().clamp(max=1.0))
        if self.arm is not None and hasattr(self.arm, "rot_start"):
            axis = self.arm.rot_start.transpose(1, 2)[:, :, 2]  # base vertical in the TCP frame at the start pose
            rel = torch.acos((up * math_utils.quat_apply(qt, axis)).sum(-1).clamp(-1.0, 1.0))
        else:
            rel = torch.full_like(tilt, float("nan"))
        idx = self.k.clamp(max=self.max_steps - 1)
        self.buf_w[self._ar, idx] = torch.where(holding, tilt, self.buf_w[self._ar, idx])
        self.buf_p[self._ar, idx] = torch.where(holding, pivot, self.buf_p[self._ar, idx])
        self.buf_r[self._ar, idx] = torch.where(holding, rel, self.buf_r[self._ar, idx])
        self.k += holding.long()
        self.prev = holding

    def pop(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Max and median [rad] of the world tilt, the pivot and the relative tilt for envs ``ids`` (NaN if never held),
        and ``steps`` held; clears them."""
        out = {"steps": self.k[ids].clone()}
        for key, buf in (("world", self.buf_w), ("pivot", self.buf_p), ("rel", self.buf_r)):
            b = buf[ids]
            out[f"{key}_max"] = torch.where(b.isnan().all(dim=1), float("nan"), b.nan_to_num(-1.0).amax(dim=1))
            out[f"{key}_med"] = b.nanmedian(dim=1).values
            buf[ids] = float("nan")
        self.k[ids] = 0
        self.prev[ids] = False
        return out
