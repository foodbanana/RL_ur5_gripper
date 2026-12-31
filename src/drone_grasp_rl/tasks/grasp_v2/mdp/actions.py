# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 arm action (TCP position increment -> IK -> safety filter) and the v2 Stewart base motion.

Design: ``docs/pipeline_block_diagram/v2/v2_structure_design.tex`` (teacher plan, "2. 행동과 닫기"): the policy gives a
TCP position increment in the arm base frame; below it a fixed IK and a safety filter at the physics rate (the real
robot runs it at 125 Hz) turn it into joint targets for the arm's position drives.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from drone_grasp_rl.assets import stewart_v2 as sv
from drone_grasp_rl.tasks.grasp.mdp.actions import (
    ProfiledBinaryJointPositionAction,
    ProfiledBinaryJointPositionActionCfg,
)

from ..kinematics import SerialArmKinematics
from .base_motion import LevelSineMotion
from .curriculum import played_level

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


def _ids(env_ids, n: int, device) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(n, device=device)[env_ids if isinstance(env_ids, slice) else slice(None)]
    return torch.as_tensor(env_ids, device=device, dtype=torch.long)


class TcpIncrementAction(ActionTerm):
    """TCP position increment in the arm base frame -> IK -> safety filter -> arm joint position + velocity targets.

    Policy step (``process_actions``):

    1. requested target ``p_req = p_tgt + clip(a, -1, 1) * max_step`` (``p_tgt`` accumulates; the orientation target
       stays the reset TCP orientation, gripper up)
    2. Cartesian safety: clip to the workspace box, push out of the propeller keep-out spheres (drone pose estimate),
       keep within ``leash`` of the measured TCP (no wind-up when the arm is blocked)
    3. IK (``kinematics.SerialArmKinematics``, damped least squares from the current joint command, so the arm stays on
       its IK branch) -> joint goal, clipped to the soft joint limits

    Physics step (``apply_actions``), the safety filter's joint part, like the real ``move_servo_j`` ramp: the joint
    command moves toward the goal with a speed that would reach it within one policy step, limited per joint to
    ``joint_vel_limit`` and to a speed it can still stop from (``joint_acc_limit``), and accelerates by at most
    ``joint_acc_limit``. Position and velocity targets go to the drives (the velocity as feedforward: without it the
    stiff drives lag by damping x speed / stiffness).

    The filter's interventions are kept for the safety-filter penalty and monitoring: :attr:`cartesian_clip` [m] (step
    2) and :attr:`joint_lag` [rad] (goal minus command after the ramp).

    Control-cycle gap, option (a) of the design (``stabilize``): the target is kept in a frame fixed at the base's rest
    pose (the world as the base measurement sees it) instead of the base frame. Each policy step the increment is
    applied to the target re-expressed in the current base frame (the policy's action stays a base-frame increment),
    and each physics step the target position and orientation are re-expressed with the latest base pose and the IK
    takes one more iteration from the last goal, so the TCP holds still in the world between policy steps instead of
    moving with the base; the goal's change goes to the ramp as velocity feedforward. Base pose: the true pose,
    ``stabilize_delay`` old (mocap / AHRS latency). Per env, as the base measurement's input level
    (``stabilize_mode_term``): L1 (motion capture) uses the full pose, L2 (IMU / AHRS) only the tilt (roll, pitch from
    gravity), so heave, sway, surge and yaw still carry the TCP. When that term also estimates heave and yaw from the
    IMU (its ``l2_imu``) and ``stabilize_l2_imu`` is on, L2 uses those estimates as well (the heave extrapolated with
    the estimate's rate over the physics steps since the policy step), so only surge, sway and the estimates' errors
    carry the TCP; such envs anchor the held target at their first policy step, when the estimate of the new episode
    exists. Without that term every env is L1.

    Yaw rule layer (``yaw_follow``): the TCP target turns about the vertical (base z, or the rest frame's with
    ``stabilize``) by ``yaw_cmd`` from its reset orientation, which follows the drone yaw of the drone estimate modulo
    180 deg (the waist grip is symmetric) at most ``yaw_rate``, and holds once the gripper closes. The waist candidate
    trials (``scripts/grasp_candidates.py``) dropped from 78 % at yaw 0 to 64-68 % at +-10 deg and 25-27 % at +-20 deg.

    Approach-speed cap (``approach_cap_dist`` > 0, default off; 2026-12-31 after the approach-speed trace: Ours (ii)
    entered the last 5 cm at a median peak of 36 cm/s relative to the drone and braked within 0.1 s): before step 2,
    the part of the increment along the drone direction of the drone estimate (``yaw_term``'s ``e^B``, the student-side
    estimate when it exists: the one a deployed robot has, held during marker losses) that moves the TCP toward the
    drone is limited to ``approach_cap_speed`` x step time once the estimated distance is below ``approach_cap_dist``;
    over ``approach_cap_ramp`` beyond that distance the limit rises linearly to the per-axis step limit. Increments
    across or away from the drone, and the base-motion cancellation of ``stabilize``, are untouched. The removed
    length [m] is kept in :attr:`approach_clip` (not in :attr:`cartesian_clip`, so the safety-filter penalty is
    unchanged). Evaluation only so far (Ours (ii) without retraining, realistic view, 3 seeds x 64 per cell): 0.10 m,
    0.20 m/s, ramp 0.10 m kept the success (70.4 vs 69.7 % over the seen moving cells) and halved the peak speed
    relative to the drone in the last 5 cm (median 17.8 vs 35.8 cm/s).
    """

    cfg: TcpIncrementActionCfg
    _asset: Articulation

    def __init__(self, cfg: TcpIncrementActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self._joint_ids, _ = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._joint_ids_t = torch.tensor(self._joint_ids, device=dev, dtype=torch.long)
        self.kin = SerialArmKinematics(cfg.urdf_path, cfg.base_link, cfg.tip_link, list(cfg.joint_names), device=dev)
        j = self.kin.num_joints
        lower = self.kin.lower + cfg.joint_limit_margin
        upper = self.kin.upper - cfg.joint_limit_margin
        for name, (lo, hi) in (cfg.joint_ranges or {}).items():
            i = cfg.joint_names.index(name)
            lower[i], upper[i] = max(float(lower[i]), lo), min(float(upper[i]), hi)
        self._lower, self._upper = lower, upper
        self._v_max = self._per_joint(cfg.joint_vel_limit)
        self._a_max = self._per_joint(cfg.joint_acc_limit)
        self._ws_lo = torch.tensor(cfg.workspace_lower, device=dev)
        self._ws_hi = torch.tensor(cfg.workspace_upper, device=dev)
        self._dt = env.physics_dt
        self._step_dt = env.step_dt
        self._raw = torch.zeros(n, self.action_dim, device=dev)
        self._processed = torch.zeros(n, self.action_dim, device=dev)
        self.pos_target = torch.zeros(n, 3, device=dev)
        """TCP position target in the base frame after the Cartesian safety [m], (N, 3)."""
        self.rot_target = torch.eye(3, device=dev).repeat(n, 1, 1)
        self.q_goal = torch.zeros(n, j, device=dev)
        self.q_cmd = torch.zeros(n, j, device=dev)
        self.qd_cmd = torch.zeros(n, j, device=dev)
        self.cartesian_clip = torch.zeros(n, device=dev)
        self.exec_action = torch.zeros(n, 3, device=dev)
        """Executed TCP increment of the last policy step in action units (target change / ``max_step``), (N, 3)."""
        self.prev_exec_action = torch.zeros(n, 3, device=dev)
        self.joint_lag = torch.zeros(n, device=dev)
        self.ik_error = torch.zeros(n, device=dev)
        self.approach_clip = torch.zeros(n, device=dev)
        """Length the approach-speed cap removed from the last increment [m], (N,)."""
        # propeller keep-out: hub positions in the drone body frame
        self._drone = None
        if cfg.prop_keepout_radius > 0.0:
            self._drone = env.scene[cfg.drone_name]
            self._drone_body = self._drone.body_names.index(cfg.drone_body_name)
            self._hubs = torch.tensor(cfg.prop_hubs, device=dev)
        self._base_body = self._asset.body_names.index(cfg.base_link)
        self.yaw_cmd = torch.zeros(n, device=dev)
        self.rot_start = torch.eye(3, device=dev).repeat(n, 1, 1)  # TCP rotation at the reset (base frame)
        """Yaw rule layer: commanded gripper turn about the vertical from the reset orientation [rad], (N,)."""
        self._yaw_term = None
        # control-cycle gap (a): rest pose (the managers are built after the first reset, platform at rest), delayed
        # base poses, targets in the rest frame
        if cfg.stabilize:
            pos, q = self.base_pose_w()
            self._p_rest = pos.clone()
            self._q_rest = math_utils.yaw_quat(q).clone()
            self._delay_steps = max(0, round(cfg.stabilize_delay / self._dt))
            rest = torch.cat([pos, q], dim=-1)
            self._pose_buf = rest[:, None].repeat(1, self._delay_steps + 1, 1)
            self.pos_target_s = torch.zeros(n, 3, device=dev)
            self._l2_term = None
            self.rot_target_s = torch.eye(3, device=dev).repeat(n, 1, 1)
            self._since_policy = 0.0  # [s] since the last policy step (extrapolates the L2 IMU heave)
            self._anchor = torch.zeros(n, dtype=torch.bool, device=dev)  # reset since the last policy step

    def _per_joint(self, value) -> torch.Tensor:
        if isinstance(value, (int, float)):
            return torch.full((self.kin.num_joints,), float(value), device=self.device)
        return torch.tensor([float(value[n]) for n in self.cfg.joint_names], device=self.device)

    # -- action term interface --
    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed

    # -- frames --
    def joint_pos(self) -> torch.Tensor:
        return self._asset.data.joint_pos.torch[:, self._joint_ids_t]

    def drive_torque(self) -> torch.Tensor:
        """Arm drive torque after the last physics step [N·m], (N, J): stiffness x (command - position) + damping x
        (velocity command - velocity) with the state after the step, clipped to the effort limits.

        The implicit drive acts on the end-of-step state; the asset's ``applied_torque`` compares the new target with
        the state before the step and so counts one physics step of the commanded motion as error (with the RB10
        gains and 0.8 rad/s, about 450 N·m at the elbow while the real tracking error is 0.03 deg).
        """
        ids = self._joint_ids_t
        d = self._asset.data
        tau = d.joint_stiffness.torch[:, ids] * (self.q_cmd - d.joint_pos.torch[:, ids]) + d.joint_damping.torch[
            :, ids
        ] * (self.qd_cmd - d.joint_vel.torch[:, ids])
        lim = d.joint_effort_limits.torch[:, ids]
        return torch.maximum(torch.minimum(tau, lim), -lim)

    def tcp_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Measured TCP position (N, 3) and rotation (N, 3, 3) in the base frame (FK of the measured joints)."""
        return self.kin.fk(self.joint_pos())

    def base_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Arm base (``base_link``) position (N, 3) and orientation (N, 4, xyzw) in the world."""
        pose = self._asset.data.body_link_pose_w.torch[:, self._base_body]
        return pose[:, :3], pose[:, 3:7]

    def _prop_hubs_b(self) -> torch.Tensor:
        """Propeller hub positions (N, H, 3) in the base frame."""
        dpose = self._drone.data.body_link_pose_w.torch[:, self._drone_body]
        bpos, bquat = self.base_pose_w()
        h = self._hubs.shape[0]
        hubs_w = dpose[:, None, :3] + math_utils.quat_apply(dpose[:, None, 3:7].expand(-1, h, -1), self._hubs[None])
        rel = hubs_w - bpos[:, None]
        return math_utils.quat_apply_inverse(bquat[:, None].expand(-1, h, -1), rel)

    # -- control-cycle gap (a) --
    def _l2_flags(self) -> torch.Tensor | None:
        """Per-env L2 flag of the base measurement term (None: no such term, every env L1)."""
        if self._l2_term is None:
            om = getattr(self._env, "observation_manager", None)
            if om is None:
                return None
            names = om.active_terms.get("policy", [])
            name = self.cfg.stabilize_mode_term
            self._l2_term = om._group_obs_term_cfgs["policy"][names.index(name)].func if name in names else False
        return self._l2_term.l2 if self._l2_term is not False else None

    def _l2_imu_term(self):
        """The base measurement term when its L2 heave / yaw estimates feed the stabilization, else None."""
        if not self.cfg.stabilize_l2_imu or self._l2_flags() is None:
            return None
        return self._l2_term if getattr(self._l2_term, "l2_imu", False) else None

    def _base_in_rest(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Delayed measured base pose in the rest frame: translation (N, 3) and rotation (N, 3, 3); L2 envs keep only
        the tilt."""
        pose = self._pose_buf[:, 0]
        q_rel = math_utils.quat_mul(math_utils.quat_conjugate(self._q_rest), pose[:, 3:7])
        t = math_utils.quat_apply_inverse(self._q_rest, pose[:, :3] - self._p_rest)
        l2 = self._l2_flags()
        if l2 is not None:
            roll, pitch, _ = math_utils.euler_xyz_from_quat(q_rel)
            yaw2, t2 = torch.zeros_like(roll), torch.zeros_like(t)
            imu = self._l2_imu_term()
            if imu is not None:  # IMU heave (extrapolated to this physics step) and yaw
                yaw2 = imu.l2_est[:, 1]
                t2[:, 2] = imu.l2_est[:, 0] + imu.l2_vz * self._since_policy
            q_tilt = math_utils.quat_from_euler_xyz(roll, pitch, yaw2)
            q_rel = torch.where(l2[:, None], q_tilt, q_rel)
            t = torch.where(l2[:, None], t2, t)
        return t, math_utils.matrix_from_quat(q_rel)

    def _reanchor(self) -> None:
        """Envs reset since the last policy step whose L2 stabilization uses the IMU estimates: re-anchor the held
        target at the TCP target with the new episode's first estimate (at the reset it did not exist yet, so the
        target would jump by the estimate). No physics step lies between the reset and this policy step."""
        imu, l2 = self._l2_imu_term(), self._l2_flags()
        m = self._anchor & l2 if imu is not None else None
        self._anchor[:] = False
        if m is None or not bool(m.any()):
            return
        t, rot = self._base_in_rest()
        self.pos_target_s = torch.where(m[:, None], (rot @ self.pos_target[..., None])[..., 0] + t, self.pos_target_s)
        self.rot_target_s = torch.where(m[:, None, None], rot @ self.rot_target, self.rot_target_s)

    # -- yaw rule layer --
    def _drone_term(self):
        """The policy's drone estimate term ``yaw_term`` (None while the observation manager is being built)."""
        if self._yaw_term is None:
            om = getattr(self._env, "observation_manager", None)
            if om is None:  # the observation manager sizes its terms before it exists
                return None
            names = om.active_terms["policy"]
            self._yaw_term = om._group_obs_term_cfgs["policy"][names.index(self.cfg.yaw_term)].func
        return self._yaw_term

    def drone_yaw_estimate(self) -> torch.Tensor:
        """Drone yaw estimate relative to the arm base [rad], mod 180 deg, (N,): the last two outputs (sin 2psi,
        cos 2psi) of the policy term ``yaw_term`` (zeros before the first detection: psi 0)."""
        term = self._drone_term()
        if term is None:
            return torch.zeros(self.num_envs, device=self.device)
        out = term.out
        return 0.5 * torch.atan2(out[:, -2], out[:, -1])

    def _cap_approach(self, inc: torch.Tensor) -> torch.Tensor:
        """Approach-speed cap on the increment ``inc`` [m], (N, 3) (class docstring)."""
        cfg = self.cfg
        term = self._drone_term()
        out = None if term is None else getattr(term, "out_student", None)
        if out is None:
            out = None if term is None else term.out
        if out is None:
            self.approach_clip.zero_()
            return inc
        e_b = out[:, :3]  # grasp point minus TCP, base frame (zeros before the first detection)
        d = e_b.norm(dim=-1)
        u = e_b / d.clamp(min=1e-6)[:, None]
        v_full = cfg.max_step / self._step_dt
        frac = (
            ((d - cfg.approach_cap_dist) / cfg.approach_cap_ramp).clamp(0.0, 1.0)
            if cfg.approach_cap_ramp > 0.0
            else (d > cfg.approach_cap_dist).float()
        )
        lim = (cfg.approach_cap_speed + frac * (v_full - cfg.approach_cap_speed)) * self._step_dt
        along = (inc * u).sum(-1)
        cut = torch.where(d > 1e-3, (along - lim).clamp(min=0.0), torch.zeros_like(d))
        cut = torch.where(frac < 1.0, cut, torch.zeros_like(cut))
        self.approach_clip = cut
        return inc - cut[:, None] * u

    def yaw_error(self) -> torch.Tensor:
        """Drone yaw estimate minus the measured TCP yaw about base z since the reset [rad], wrapped to (-90, 90] deg
        (the waist grip is symmetric under 180 deg), (N,). Zero means the fingers close across the waist as at the
        start pose with drone yaw 0."""
        _, rot = self.tcp_pose_b()
        r = rot @ self.rot_start.transpose(1, 2)
        d = self.drone_yaw_estimate() - torch.atan2(r[:, 1, 0], r[:, 0, 0])
        return d - math.pi * torch.round(d / math.pi)

    def _follow_yaw(self):
        """Turn the orientation target toward the drone yaw estimate (mod 180 deg), at most ``yaw_rate``; hold once
        the gripper closes."""
        psi = self.drone_yaw_estimate()
        d = psi - self.yaw_cmd
        d = d - math.pi * torch.round(d / math.pi)  # nearest of the two grips, (-90, 90] deg
        step = self.cfg.yaw_rate * self._step_dt
        closing = self._env.action_manager.get_term(self.cfg.gripper_action).closing
        d = torch.where(closing, 0.0, d.clamp(-step, step))
        self.yaw_cmd = self.yaw_cmd + d
        c, s = torch.cos(d), torch.sin(d)
        rz = torch.zeros(d.shape[0], 3, 3, device=self.device)
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = c, -s, s, c, 1.0
        if self.cfg.stabilize:
            self.rot_target_s = rz @ self.rot_target_s
        else:
            self.rot_target = rz @ self.rot_target

    # -- policy step --
    def process_actions(self, actions: torch.Tensor):
        cfg = self.cfg
        self._raw[:] = actions
        a = actions.clamp(-1.0, 1.0)
        self._processed[:] = a
        if cfg.stabilize:
            self._since_policy = 0.0
            self._reanchor()
        if cfg.yaw_follow:
            self._follow_yaw()
        if cfg.stabilize:  # the held target as the base sees it now
            t, rot = self._base_in_rest()
            rot_t = rot.transpose(1, 2)
            self.pos_target = (rot_t @ (self.pos_target_s - t)[..., None])[..., 0]
            rot_tgt = rot_t @ self.rot_target_s
        else:
            rot_tgt = self.rot_target
        inc = a * cfg.max_step
        if cfg.approach_cap_dist > 0.0:
            inc = self._cap_approach(inc)
        req = self.pos_target + inc
        p = torch.maximum(torch.minimum(req, self._ws_hi), self._ws_lo)
        if self._drone is not None:
            hubs = self._prop_hubs_b()  # (N, H, 3)
            for k in range(hubs.shape[1]):
                d = p - hubs[:, k]
                dist = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                inside = dist < cfg.prop_keepout_radius
                p = torch.where(inside, hubs[:, k] + d / dist * cfg.prop_keepout_radius, p)
        tcp, _ = self.tcp_pose_b()
        off = p - tcp
        dist = off.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        if cfg.leash_mode == "cap":  # never farther from the TCP than the leash or than the target already was
            d_old = (self.pos_target - tcp).norm(dim=-1, keepdim=True)
            p = tcp + off * (torch.maximum(d_old, torch.full_like(d_old, cfg.leash)) / dist).clamp(max=1.0)
        else:  # "pull": within the leash of the TCP
            p = tcp + off * (cfg.leash / dist).clamp(max=1.0)
        self.cartesian_clip = (req - p).norm(dim=-1)
        self.prev_exec_action = self.exec_action
        self.exec_action = (p - self.pos_target) / cfg.max_step
        self.pos_target = p
        if cfg.stabilize:
            self.pos_target_s = (rot @ p[..., None])[..., 0] + t
        q, ep, _ = self.kin.ik(
            self.q_goal if cfg.ik_seed == "goal" else self.q_cmd,
            p,
            rot_tgt,
            iterations=cfg.ik_iterations,
            damping=cfg.ik_damping,
            rot_weight=cfg.ik_rot_weight,
            lower=self._lower,
            upper=self._upper,
        )
        self.q_goal = q
        self.ik_error = ep

    # -- physics step: joint ramp --
    def apply_actions(self):
        cfg = self.cfg
        v_ff = 0.0
        if cfg.stabilize:  # re-express the held target with the latest (delayed) base pose
            pose = self._asset.data.body_link_pose_w.torch[:, self._base_body]
            self._pose_buf = torch.cat([self._pose_buf[:, 1:], pose[:, None]], dim=1)
            t, rot = self._base_in_rest()
            rot_t = rot.transpose(1, 2)
            p = (rot_t @ (self.pos_target_s - t)[..., None])[..., 0]
            self.pos_target = torch.maximum(torch.minimum(p, self._ws_hi), self._ws_lo)
            q, _, _ = self.kin.ik(
                self.q_goal,
                self.pos_target,
                rot_t @ self.rot_target_s,
                iterations=cfg.stabilize_ik_iterations,
                damping=cfg.ik_damping,
                rot_weight=cfg.ik_rot_weight,
                lower=self._lower,
                upper=self._upper,
            )
            v_ff = (q - self.q_goal) / self._dt
            self.q_goal = q
            self._since_policy += self._dt
        dq = self.q_goal - self.q_cmd
        v_des = dq / self._step_dt
        v_stop = torch.sqrt(2.0 * self._a_max * dq.abs())  # still able to stop at the goal
        v_lim = torch.minimum(self._v_max.expand_as(dq), v_stop)
        v_des = torch.maximum(torch.minimum(v_des, v_lim), -v_lim)
        if cfg.stabilize:
            v_des = torch.maximum(torch.minimum(v_des + v_ff, self._v_max), -self._v_max)
        dv = v_des - self.qd_cmd
        dv = torch.maximum(torch.minimum(dv, self._a_max * self._dt), -self._a_max * self._dt)
        self.qd_cmd = self.qd_cmd + dv
        q_new = self.q_cmd + self.qd_cmd * self._dt
        q_cl = torch.maximum(torch.minimum(q_new, self._upper), self._lower)
        self.qd_cmd = torch.where(q_cl != q_new, torch.zeros_like(self.qd_cmd), self.qd_cmd)
        self.q_cmd = q_cl
        self.joint_lag = (self.q_goal - self.q_cmd).abs().max(dim=-1).values
        self._asset.set_joint_position_target_index(target=self.q_cmd, joint_ids=self._joint_ids)
        self._asset.set_joint_velocity_target_index(target=self.qd_cmd, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        ids = _ids(env_ids, self.num_envs, self.device)
        if ids.numel() == 0:
            return
        # the reset events wrote the joint state; start everything at the measured pose (the default start pose)
        q = self._asset.data.default_joint_pos.torch[ids][:, self._joint_ids_t]
        pos, rot = self.kin.fk(q)
        self.q_cmd[ids] = q
        self.q_goal[ids] = q
        self.qd_cmd[ids] = 0.0
        self.pos_target[ids] = pos
        self.rot_target[ids] = rot
        self.rot_start[ids] = rot
        self.yaw_cmd[ids] = 0.0
        if self.cfg.stabilize:
            # base pose of the new episode relative to the rest frame: the motion term's command with a warm start
            # (it resets first), else the rest pose (the platform ramps in from zero)
            motion = self._env.action_manager._terms.get(self.cfg.stabilize_motion_term)
            if motion is not None and getattr(motion.cfg, "warm_start", False):
                t, q_rel = motion.base_pose_rest(ids)
            else:
                t = torch.zeros(ids.numel(), 3, device=self.device)
                q_rel = torch.zeros(ids.numel(), 4, device=self.device)
                q_rel[:, 3] = 1.0
            pose_w = torch.cat(
                [
                    self._p_rest[ids] + math_utils.quat_apply(self._q_rest[ids], t),
                    math_utils.quat_mul(self._q_rest[ids], q_rel),
                ],
                dim=-1,
            )
            self._pose_buf[ids] = pose_w[:, None].expand(-1, self._pose_buf.shape[1], -1)
            l2 = self._l2_flags()
            if l2 is not None:  # as _base_in_rest: L2 envs keep only the tilt
                roll, pitch, _ = math_utils.euler_xyz_from_quat(q_rel)
                q_tilt = math_utils.quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))
                q_rel = torch.where(l2[ids][:, None], q_tilt, q_rel)
                t = torch.where(l2[ids][:, None], 0.0, t)
            r_rel = math_utils.matrix_from_quat(q_rel)
            self.pos_target_s[ids] = (r_rel @ pos[..., None]).squeeze(-1) + t
            self.rot_target_s[ids] = r_rel @ rot
            self._anchor[ids] = True  # L2 with the IMU estimates: anchored again at the first policy step
        self._raw[ids] = 0.0
        self._processed[ids] = 0.0
        self.cartesian_clip[ids] = 0.0
        self.exec_action[ids] = 0.0
        self.prev_exec_action[ids] = 0.0
        self.joint_lag[ids] = 0.0
        self.ik_error[ids] = 0.0
        self.approach_clip[ids] = 0.0


@configclass
class TcpIncrementActionCfg(ActionTermCfg):
    """Configuration of :class:`TcpIncrementAction`."""

    class_type: type = TcpIncrementAction

    joint_names: list[str] = MISSING
    """Arm joints in the IK's column order."""
    urdf_path: str = MISSING
    """URDF with the arm chain (the wrist assembly URDF: its tip link is the gripper TCP)."""
    base_link: str = MISSING
    tip_link: str = MISSING
    max_step: float = 0.015
    """Largest TCP move per policy step [m] (0.45 m/s at 30 Hz)."""
    workspace_lower: tuple[float, float, float] = (0.30, -0.45, 0.40)
    workspace_upper: tuple[float, float, float] = (0.90, 0.45, 1.00)
    """TCP target box in the base frame [m]."""
    leash: float = 0.05
    leash_mode: str = "pull"
    """``"pull"``: the target is brought within ``leash`` of the measured TCP at each policy step (with ``stabilize``
    this rewrites the held target, so a point held in the world follows an arm that lags the base motion: the hold test
    ``scripts/hold_feasibility.py`` then sees the TCP swing wider than the base). ``"cap"``: an increment may not take
    the target farther from the TCP than the leash or than it already was; nothing pulls it back (still no wind-up
    when the arm is blocked)."""
    ik_seed: str = "cmd"
    """Start of the policy-step IK: ``"cmd"`` the ramped joint command, ``"goal"`` the last IK goal (with ``stabilize``
    the goal follows the held target every physics step; restarting from a lagging command moves the goal)."""
    """Largest distance of the TCP target from the measured TCP [m]."""
    joint_vel_limit: float | dict[str, float] = 1.5
    """Joint command speed limit [rad/s] (scalar or per joint). The RB10 allows 3.14 rad/s."""
    joint_acc_limit: float | dict[str, float] = 6.0
    """Joint command acceleration limit [rad/s^2] (scalar or per joint)."""
    joint_limit_margin: float = 0.05
    """Soft limit inside the URDF limits [rad]."""
    joint_ranges: dict[str, tuple[float, float]] | None = None
    """Extra per-joint soft ranges [rad] (intersected with the URDF limits)."""
    ik_iterations: int = 3
    ik_damping: float = 0.05
    ik_rot_weight: float = 0.3
    prop_keepout_radius: float = 0.0
    """Radius of the keep-out sphere around each propeller hub [m]; 0 turns it off."""
    prop_hubs: list[tuple[float, float, float]] = ()
    """Propeller hub positions in the drone body frame [m]."""
    drone_name: str = "drone"
    drone_body_name: str = "body"
    stabilize: bool = False
    """Control-cycle gap option (a): hold the target still in the rest frame between policy steps (class docstring)."""
    stabilize_delay: float = 0.0167
    """Age of the base pose the stabilization uses [s] (mocap 5-25 ms, IMU 5-20 ms in the measurement models)."""
    stabilize_ik_iterations: int = 1
    """IK iterations per physics step, from the last goal."""
    stabilize_mode_term: str = "base"
    """Policy observation term with the per-env L1/L2 flag (``mdp.base_measurement``)."""
    stabilize_l2_imu: bool = True
    """At L2, also use the IMU heave and yaw estimates of ``stabilize_mode_term`` when that term makes them
    (``l2_imu``); off: the tilt only, as without them (class docstring)."""
    stabilize_motion_term: str = "base_motion"
    """Base motion action term whose command gives the base pose at a warm-started reset."""
    yaw_follow: bool = False
    """Yaw rule layer (no action, no reward): the gripper turns about the vertical so its fingers close across the
    drone's waist, following the drone yaw of the policy's drone estimate (held during marker losses), at most
    ``yaw_rate`` [rad/s], and stops turning once the close command is given (class docstring)."""
    yaw_rate: float = 1.0
    yaw_term: str = "drone"
    """Policy observation term with the drone yaw (``mdp.drone_estimate``: sin 2psi, cos 2psi of the drone yaw relative
    to the base)."""
    gripper_action: str = "gripper_action"
    approach_cap_dist: float = 0.0
    """Approach-speed cap (class docstring): estimated TCP-to-grasp-point distance [m] within which the increment
    toward the drone is limited to ``approach_cap_speed``; 0 turns it off."""
    approach_cap_speed: float = 0.15
    """Largest TCP speed toward the drone within ``approach_cap_dist`` [m/s]."""
    approach_cap_ramp: float = 0.0
    """Band beyond ``approach_cap_dist`` [m] over which the limit rises linearly to the step limit; 0: a step."""


class StewartV2Motion(ActionTerm):
    """v2 Stewart platform motion, no policy input: a pose command per physics step -> platform drives.

    Versions: ``sim`` (six servo joints, position + velocity targets, ``stewart_v2.sim_joint_targets``), ``stable``
    (the sim platform held at zero) and ``real`` (leg actuators, ``stewart_v2.real_leg_targets``). The pose comes
    from :class:`~.base_motion.LevelSineMotion` (sum of sines per axis) at the episode's curriculum level
    (``curriculum.played_level``; without a curriculum a level drawn from ``fallback_levels``); ``amplitude_scale``
    multiplies it. :meth:`command_at` gives the command ``h`` s ahead (the predictor's oracle future).

    ``warm_start`` (sim version): each episode starts inside the motion instead of ramping in from rest. The reset
    draws the motion without a ramp and writes the platform joints at the pose and velocity of ``t = 0``. The drone
    stays where the reset event put it, relative to the zero pose (the rest frame): a hovering drone does not know the
    base, and the drone-to-TCP offset then swings about the sampled one as after a ramp. Moving it with the arm base
    (``drone_asset_name``) keeps the sampled offset at ``t = 0`` but shifts the swing by the base pose of that moment:
    with the arm standing still 10 % of the C3 episodes ended within 1.5 s (drone collision, propeller strike)
    against 5.9 % with the drone left in place and 2.4 % with the ramp. The ramp let a policy close while the base
    was still calm:
    with a 1 s ramp the v2 teachers closed 0.5 s into every episode, at half the amplitude. Action terms reset in
    their cfg order and after the reset events, so this term goes first: the arm's reset (``stabilize``) reads
    :attr:`command` of the new episode. :meth:`set_level` from outside (checks) still ramps in from rest by default;
    :attr:`keep_motion` makes the next resets keep the current sines (an evaluation writes its own cell motion).
    """

    cfg: StewartV2MotionCfg
    _asset: Articulation

    def __init__(self, cfg: StewartV2MotionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self._dt = env.physics_dt
        names = sv.SIM_JOINTS if cfg.version != "real" else [f"leg_{i}" for i in range(6)]
        self._drive_ids, _ = self._asset.find_joints(names, preserve_order=True)
        # pose (x, y, z, roll, pitch, yaw) -> sim joint order, taken once from stewart_v2 (its list index would be
        # copied to the GPU on every call)
        self._sim_perm = sv.pose_to_sim_joint_pos(torch.arange(6.0)[None])[0].long().to(dev)
        self._fallback = torch.tensor(cfg.fallback_levels, dtype=torch.long, device=dev)
        if cfg.warm_start and cfg.version != "sim":
            raise ValueError("warm_start writes the six servo joints of the sim platform; use version='sim'")
        self.motion = LevelSineMotion(n, dev, ramp_time=cfg.ramp_time)
        self.keep_motion = False
        self._arm_base_zero = torch.tensor(cfg.arm_base_zero, device=dev)
        self.amplitude_scale = cfg.amplitude_scale
        self.time = torch.zeros(n, device=dev)
        self.command = torch.zeros(n, 6, device=dev)
        self.command_vel = torch.zeros(n, 6, device=dev)
        self._raw = torch.zeros(n, 0, device=dev)

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor):
        pass

    def command_at(self, h: float | torch.Tensor = 0.0) -> torch.Tensor:
        """Pose command (N, 6) = x, y, z [m], roll, pitch, yaw [rad] ``h`` s after now."""
        if self.cfg.version == "stable":
            return torch.zeros(self.num_envs, 6, device=self.device)
        return self.motion.pose(self.time + h) * self.amplitude_scale

    def apply_actions(self):
        self.time += self._dt
        self.command = self.command_at()
        if self.cfg.version == "stable":
            self.command_vel = torch.zeros_like(self.command)
        else:
            self.command_vel = self.motion.velocity(self.time) * self.amplitude_scale
        if self.cfg.version == "real":
            pos = sv.real_leg_targets(self.command)
            vel = sv.real_leg_velocity_targets(self.command, self.command_vel)
        else:  # = stewart_v2.sim_joint_targets
            pos, vel = self.command.index_select(1, self._sim_perm), self.command_vel.index_select(1, self._sim_perm)
        self._asset.set_joint_position_target_index(target=pos, joint_ids=self._drive_ids)
        self._asset.set_joint_velocity_target_index(target=vel, joint_ids=self._drive_ids)

    @property
    def level(self) -> torch.Tensor:
        """Curriculum level (long, N) of each env's current motion."""
        return self.motion.level

    def set_level(self, env_ids: torch.Tensor, level: torch.Tensor | int, ramp_in: bool = True) -> None:
        """Start a new motion at ``level`` for ``env_ids`` (time back to 0; ``ramp_in``: fade in from rest)."""
        if isinstance(level, int):
            level = torch.full((env_ids.numel(),), level, dtype=torch.long, device=self.device)
        self.motion.reset(env_ids, level, ramp_in=ramp_in)
        self.time[env_ids] = 0.0

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        ids = _ids(env_ids, self.num_envs, self.device)
        if ids.numel() == 0:
            return
        level = played_level(self._env, ids)
        if level is None:
            level = self._fallback[torch.randint(0, self._fallback.numel(), (ids.numel(),), device=self.device)]
        if self.keep_motion:
            self.time[ids] = 0.0
            self.motion.ramp_in[ids] = not self.cfg.warm_start
        else:
            self.set_level(ids, level, ramp_in=not self.cfg.warm_start)
        if self.cfg.warm_start:
            self._warm_start(ids)

    def _warm_start(self, ids: torch.Tensor) -> None:
        """Platform joints at the motion's pose and velocity of t = 0 (and the drone moved with the arm base if
        ``drone_asset_name`` is set)."""
        cmd = (self.motion.pose(self.time) * self.amplitude_scale)[ids]
        vel = (self.motion.velocity(self.time) * self.amplitude_scale)[ids]
        self.command[ids] = cmd
        self.command_vel[ids] = vel
        pos, qd = cmd.index_select(1, self._sim_perm), vel.index_select(1, self._sim_perm)
        self._asset.write_joint_position_to_sim_index(position=pos, joint_ids=self._drive_ids, env_ids=ids)
        self._asset.write_joint_velocity_to_sim_index(velocity=qd, joint_ids=self._drive_ids, env_ids=ids)
        self._asset.set_joint_position_target_index(target=pos, joint_ids=self._drive_ids, env_ids=ids)
        self._asset.set_joint_velocity_target_index(target=qd, joint_ids=self._drive_ids, env_ids=ids)
        if not self.cfg.drone_asset_name:
            return
        drone = self._env.scene[self.cfg.drone_asset_name]
        pose = drone.data.root_pose_w.torch[ids]
        zero = self._env.scene.env_origins[ids] + self._arm_base_zero
        q_base = math_utils.quat_from_euler_xyz(cmd[:, 3], cmd[:, 4], cmd[:, 5])
        p_new = zero + cmd[:, :3] + math_utils.quat_apply(q_base, pose[:, :3] - zero)
        q_new = math_utils.quat_mul(math_utils.yaw_quat(q_base), pose[:, 3:7])
        drone.write_root_pose_to_sim_index(root_pose=torch.cat([p_new, q_new], dim=-1), env_ids=ids)

    def base_pose_rest(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Arm base pose relative to the platform's zero pose from the current command: translation (n, 3) and
        quaternion (n, 4). The arm base sits at the top plate origin; the sim chain turns yaw, pitch, roll."""
        cmd = self.command[ids]
        return cmd[:, :3], math_utils.quat_from_euler_xyz(cmd[:, 3], cmd[:, 4], cmd[:, 5])


@configclass
class StewartV2MotionCfg(ActionTermCfg):
    """Configuration of :class:`StewartV2Motion`."""

    class_type: type = StewartV2Motion

    version: str = "sim"
    """``stable``, ``sim`` or ``real`` (must match the robot cfg's Stewart version)."""
    fallback_levels: tuple[int, ...] = (0, 1, 2)
    """Levels drawn (uniformly) per reset when the env has no curriculum term (``curriculum.py`` table)."""
    amplitude_scale: float = 1.0
    ramp_time: float = 1.0
    """[s] the motion ramps in from zero after each reset (v1 found 5 s let the teacher grasp before the motion);
    unused with ``warm_start``."""
    warm_start: bool = False
    """Start each episode inside the motion (class docstring); sim version only."""
    arm_base_zero: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Arm base (top plate origin) above the env origin at the zero pose [m]; used by ``warm_start``."""
    drone_asset_name: str | None = None
    """Drone moved with the arm base by ``warm_start`` (class docstring); None (default): it stays in the rest
    frame."""


class GripperCloseAction(ProfiledBinaryJointPositionAction):
    """The v1 profiled, latched gripper action with a close threshold: close when the action is below
    ``close_threshold``.

    With the Gaussian policy (initial std 0.5, mean 0) a threshold of -1.16 makes a close about 1 % likely per step at
    the start, the design's Bernoulli prior (close probability about 0.01): random early closes would otherwise end most
    episodes before the arm gets near the drone.
    """

    cfg: GripperCloseActionCfg

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        close = actions[:, 0] < self.cfg.close_threshold
        self._closing = self._closing | close if self.cfg.latch_close else close
        self._processed_actions = torch.where(self._closing.unsqueeze(-1), self._close_command, self._open_command)


@configclass
class GripperCloseActionCfg(ProfiledBinaryJointPositionActionCfg):
    class_type: type = GripperCloseAction
    close_threshold: float = 0.0
