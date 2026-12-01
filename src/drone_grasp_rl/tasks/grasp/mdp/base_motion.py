# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Moving robot base: the Stewart platform's motion command, the robot mount, the base IMU and the motion curriculum.

The platform is the closed-loop mechanism of ``assets/stewart.py``. Its controller is not the policy: like the drone's
flight controller (``drone_control.py``), it runs as a 0-dimensional action term every physics step, sends the
6-axis sine pose command of the data collection repo through the inverse kinematics to the six leg actuators, and the
top plate (with the robot on it) moves where the legs push it.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass

from drone_grasp_rl.assets import stewart as st

from .actions import _to_index
from .frames import base_ang_vel_w, base_lin_vel_w, base_pos_w, base_quat_w

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg, ObservationTermCfg


class StewartMotion(ActionTerm):
    """Top-plate pose command -> inverse kinematics -> leg position targets, every physics step (no policy input).

    Per reset each environment draws a motion preset (``preset_weights``) and the random frequency scales and phases
    of :class:`drone_grasp_rl.assets.stewart.SineMotion`; ``amplitude_scale`` (set by the curriculum) multiplies the
    preset's amplitude.
    """

    cfg: StewartMotionCfg
    _asset: Articulation

    def __init__(self, cfg: StewartMotionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self._dt = env.physics_dt
        self._legs = [self._asset.joint_names.index(j) for j in cfg.leg_joint_names]
        self._b, self._p = st.anchors(dev)
        self._l0 = st.nominal_leg_length()
        self.preset_names = list(cfg.preset_weights)
        weights = torch.tensor([cfg.preset_weights[k] for k in self.preset_names], device=dev, dtype=torch.float32)
        self._preset_probs = weights / weights.sum()
        self._preset_scale = torch.tensor([st.MOTION_PRESETS[k] for k in self.preset_names], device=dev)
        self._preset_index = torch.zeros(n, dtype=torch.long, device=dev)
        if cfg.replay_file is None:
            self.motion = st.SineMotion(n, dev, ramp_time=cfg.ramp_time)
        else:  # a recorded ship motion (roll, pitch, yaw), e.g. the Pohang canal data
            window = max(env.cfg.episode_length_s, cfg.continuous_segment_s if cfg.continuous else 0.0)
            window += cfg.replay_margin
            self.motion = st.ReplayMotion(
                n,
                dev,
                cfg.replay_file,
                split=cfg.replay_split,
                window=window,
                ramp_time=cfg.ramp_time,
                zones=cfg.replay_zones,
            )
            if cfg.replay_fraction < 1.0:  # sine motion in the other environments
                sine = st.SineMotion(n, dev, ramp_time=cfg.ramp_time)
                self.motion = st.MixedMotion(sine, self.motion, cfg.replay_fraction, cfg.replay_scale)
            elif cfg.replay_scale is not None:
                self.motion = st.MixedMotion(None, self.motion, 1.0, cfg.replay_scale)
        self.amplitude_scale = cfg.amplitude_scale
        self._time = torch.zeros(n, device=dev)
        self.command = torch.zeros(n, 6, device=dev)
        # continuous mode: the previous motion, faded out while a new one fades in (its time at the switch, s)
        self.continuous = cfg.continuous
        self._prev_motion = copy.deepcopy(self.motion) if cfg.continuous else None
        self._prev_time = torch.zeros(n, device=dev)
        self._started = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stewart_joint_ids = self._asset.find_joints(cfg.stewart_joint_expr)[0]
        """Joints of the platform (legs and passive joints) that a continuous reset keeps."""
        self._history_patched = False
        env.__dict__["_drone_grasp_continuous_base"] = cfg.continuous

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 0, device=self.device)

    @property
    def processed_actions(self) -> torch.Tensor:
        return self.raw_actions

    @property
    def preset_index(self) -> torch.Tensor:
        return self._preset_index

    def process_actions(self, actions: torch.Tensor):
        pass

    def command_at(self, h: float = 0.0) -> torch.Tensor:
        """Pose command (N, 6) ``h`` seconds after now. In continuous mode the previous motion fades out over
        ``ramp_time`` while the new one fades in (each motion's own ramp), so a switch is smooth."""
        pose = self.motion.pose(self._time + h)
        if self._prev_motion is not None:
            fade = 1.0 - st.ramp(self._time + h, self.cfg.ramp_time)
            pose = pose + fade[:, None] * self._prev_motion.pose(self._prev_time + self._time + h)
        return pose * self.amplitude_scale

    def apply_actions(self):
        self._time += self._dt
        self.command = self.command_at()
        target = st.leg_lengths(self.command, self._b, self._p) - self._l0
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._legs)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = _to_index(env_ids, self.device)
        if isinstance(ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[ids]
        if self.continuous:
            self._patch_histories()
            # go on with the current motion unless it would run past its segment during the next episode
            horizon = self._env.cfg.episode_length_s + self.cfg.ramp_time
            switch = ~self._started[ids] | (self._time[ids] + horizon > self.cfg.continuous_segment_s)
            ids = ids[switch]
            self._started[ids] = True
            # the old motion goes on (fading out) from where it is: copy its state, remember its time
            _copy_motion_state(self._prev_motion, self.motion, ids, self.num_envs)
            self._prev_time[ids] = self._time[ids]
        num = ids.numel()
        if num == 0:
            return
        preset = torch.multinomial(self._preset_probs, num, replacement=True)
        self._preset_index[ids] = preset
        self.motion.reset(ids, self._preset_scale[preset])
        self._time[ids] = 0.0

    def _patch_histories(self):
        """Continuous mode: the observation histories of the base terms (``continuous_keep_obs``, e.g. the 2 s of
        FK / IMU tokens) go on across resets like the platform. Done once, at the first reset (the observation
        manager exists by then); a history then only starts empty (filled with the first reading) at the start."""
        if self._history_patched:
            return
        self._history_patched = True
        manager = self._env.observation_manager
        for buffers in manager._group_obs_term_history_buffer.values():
            for name, buf in buffers.items():
                if name in self.cfg.continuous_keep_obs and getattr(buf, "_num_pushes", None) is not None:
                    buf.reset = _keep_history(buf)


def _copy_motion_state(dst, src, ids: torch.Tensor, n: int):
    """Copy the per-environment state tensors (first dimension ``n``) of the motion ``src`` into ``dst`` for ``ids``,
    also of the motions inside a :class:`drone_grasp_rl.assets.stewart.MixedMotion`."""
    for name, value in vars(src).items():
        if isinstance(value, torch.Tensor) and value.shape[:1] == (n,):
            getattr(dst, name)[ids] = value[ids]
        elif hasattr(value, "pose") and hasattr(value, "reset"):
            _copy_motion_state(getattr(dst, name), value, ids, n)


def _keep_history(buf):
    """A history buffer's ``reset`` that keeps the history (only a full reset at the start clears it)."""
    original = buf.reset

    def reset(batch_ids=None):
        if batch_ids is None:
            original(batch_ids)

    return reset


@configclass
class StewartMotionCfg(ActionTermCfg):
    """Configuration of :class:`StewartMotion`."""

    class_type: type[ActionTerm] = StewartMotion
    asset_name: str = "robot"
    leg_joint_names: list[str] = MISSING
    preset_weights: dict[str, float] = {"mid": 1.0}
    """Probability of each motion preset (``assets/stewart.py`` ``MOTION_PRESETS``) per reset."""
    amplitude_scale: float = 1.0
    """Multiplies every preset's amplitude (the curriculum ramps it from 0)."""
    ramp_time: float = 1.0
    """[s] fade-in after each reset (the data collection repo: 5 s). Each reset draws a new random phase, so the
    platform is in full motion, at a random point of it, after this time; with 5 s the grasp was over first."""
    replay_file: str | None = None
    """Replay a recorded roll / pitch / yaw sequence (``scripts/build_replay_motion.py``, e.g.
    ``assets/stewart.py`` ``POHANG00_REPLAY``) instead of the sine motion.
    The preset scale then multiplies the recording (``"big"`` = 1.0 = the recorded size)."""
    replay_split: str = "all"
    """``"train"`` / ``"test"`` (every 5th 60 s block of the recording) / ``"all"``."""
    replay_zones: list[str] | None = None
    """Only these zones of the recording (``assets/stewart.py`` ``POHANG_ZONES``, e.g. ``["near_coastal"]`` for the
    wave-driven coast, ``["canal", "inner_port"]`` for calm water); ``None``: all."""
    replay_margin: float = 3.0
    """[s] recording kept after the episode end (the future-pose horizon reads ahead)."""
    replay_fraction: float = 1.0
    """With ``replay_file``: the fraction of resets that replay the recording; the others run the sine motion of the
    drawn preset (sine + recorded ship motion in one training)."""
    replay_scale: tuple[float, float] | None = None
    """With ``replay_file``: the replay's amplitude drawn uniformly from this range per reset (e.g. ``(1.0, 3.0)``:
    the Pohang roll / pitch are small; x3 is still inside the leg limits) instead of the preset scale."""
    continuous: bool = False
    """Keep the platform moving across episode resets, like a ship that does not stop between grasp attempts: only
    the arm, the gripper and the drone reset. The command trajectory goes on, the platform's joints
    (``stewart_joint_expr``) keep their state (:func:`drone_grasp_rl.tasks.grasp.mdp.reset_scene_keep_base`) and the
    deployable base observations (FK, IMU, the predictor's input window and the histories of
    ``continuous_keep_obs``) are not reset. A reset that would run past ``continuous_segment_s`` of the same motion
    draws a new one (preset, sine frequencies / phases or replay start) and cross-fades to it over ``ramp_time``.
    Off (default): each reset restarts the platform from the center pose with a new motion."""
    continuous_segment_s: float = 30.0
    """[s] how long one motion runs in continuous mode before a reset switches to a new one. A replayed recording
    needs windows of this plus ``replay_margin`` inside its split (the test split has 60 s blocks)."""
    continuous_keep_obs: tuple[str, ...] = ("stewart_fk", "base_imu", "base_future")
    """Observation terms (in any group) whose history continues across resets in continuous mode."""
    stewart_joint_expr: str = "leg_.*"
    """Platform joints (actuated legs and passive joints) kept by a continuous reset."""


class HuskyMotion(ActionTerm):
    """Straight back-and-forth of the Husky along its x axis, every physics step (no policy input).

    The data collection repo moved the Husky kinematically (no wheel physics). Here a carriage on a stiff, driven
    rail (``assets/bases.py`` ``HUSKY_RAIL_CFG``) gets the position and velocity targets of a trapezoidal speed
    profile (``HUSKY_TRAJECTORY``: out ``distance``, dwell, back, dwell, ...). Each reset starts at the rail's
    center at a random point of the cycle (speed faded in over ``ramp_time``), heading forward or backward at
    random. ``amplitude_scale`` (curriculum) scales the path.
    """

    cfg: HuskyMotionCfg

    def __init__(self, cfg: HuskyMotionCfg, env: ManagerBasedEnv):
        from drone_grasp_rl.assets.bases import HUSKY_DRIVE_JOINT, HUSKY_TRAJECTORY

        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self._dt = env.physics_dt
        tr = HUSKY_TRAJECTORY
        self._v, self._a, self._d, self._dwell = tr["max_speed"], tr["accel"], tr["distance"], tr["dwell"]
        self._t_acc = self._v / self._a
        self._leg = 2 * self._t_acc + (self._d - self._v * self._t_acc) / self._v
        self._period = 2 * (self._leg + self._dwell)
        self._time = torch.zeros(n, device=dev)
        self._sign = torch.ones(n, device=dev)
        self._phase = torch.zeros(n, device=dev)
        self._pos = torch.zeros(n, device=dev)
        self._joint = [self._asset.joint_names.index(HUSKY_DRIVE_JOINT)]
        self.amplitude_scale = cfg.amplitude_scale

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 0, device=self.device)

    @property
    def processed_actions(self) -> torch.Tensor:
        return self.raw_actions

    def process_actions(self, actions: torch.Tensor):
        pass

    def _leg_profile(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance and speed along one leg (0 -> distance) at time tau in [0, leg]."""
        v, a, ta, leg = self._v, self._a, self._t_acc, self._leg
        rest = (leg - tau).clamp(min=0.0)
        s = torch.where(
            tau < ta,
            0.5 * a * tau**2,
            torch.where(tau < leg - ta, 0.5 * a * ta**2 + v * (tau - ta), self._d - 0.5 * a * rest**2),
        )
        speed = torch.where(tau < ta, a * tau, torch.where(tau < leg - ta, torch.full_like(tau, v), a * rest))
        return s, speed

    def apply_actions(self):
        self._time += self._dt
        t = torch.remainder(self._time + self._phase, self._period)
        out = t < self._leg
        back = (t >= self._leg + self._dwell) & (t < 2 * self._leg + self._dwell)
        _, v_out = self._leg_profile(t.clamp(max=self._leg))
        _, v_back = self._leg_profile((t - self._leg - self._dwell).clamp(0.0, self._leg))
        zero = torch.zeros_like(t)
        vel_1d = torch.where(out, v_out, torch.where(back, -v_back, zero))
        # start anywhere in the cycle: from rest at the reset position, the speed of the profile at that phase fades
        # in over ramp_time and the position integrates it (the path keeps its shape, shifted to the start)
        u = (self._time / self.cfg.ramp_time).clamp(0.0, 1.0)
        fade = 10 * u**3 - 15 * u**4 + 6 * u**5
        vel = self._sign * self.amplitude_scale * fade * vel_1d
        self._pos = self._pos + vel * self._dt
        self._asset.set_joint_position_target_index(target=self._pos[:, None], joint_ids=self._joint)
        self._asset.set_joint_velocity_target_index(target=vel[:, None], joint_ids=self._joint)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = _to_index(env_ids, self.device)
        if isinstance(ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[ids]
        if ids.numel() == 0:
            return
        self._time[ids] = 0.0
        self._pos[ids] = 0.0
        self._phase[ids] = self._period * torch.rand(ids.numel(), device=self.device)
        self._sign[ids] = torch.where(torch.rand(ids.numel(), device=self.device) < 0.5, -1.0, 1.0)


@configclass
class HuskyMotionCfg(ActionTermCfg):
    """Configuration of :class:`HuskyMotion`."""

    class_type: type[ActionTerm] = HuskyMotion
    asset_name: str = "robot"
    amplitude_scale: float = 1.0
    ramp_time: float = 1.0
    """[s] speed fade-in after each reset, which starts at a random point of the back-and-forth cycle."""


def _keeps_base(env: ManagerBasedEnv) -> bool:
    """The Stewart motion runs in continuous mode (:attr:`StewartMotionCfg.continuous`): the deployable base
    observation terms keep their state across resets, as on a platform that keeps moving."""
    return bool(env.__dict__.get("_drone_grasp_continuous_base", False))


class base_imu(ManagerTermBase):
    """Robot base IMU in the base frame, shape (N, 6): angular velocity [rad/s] and specific force [m/s^2]
    (acceleration minus gravity, so a base at rest reads +9.81 on z), like the data set's ``observation.base_imu``.

    The acceleration is the finite difference of the base velocity over the policy step. Gaussian noise
    ``gyro_std`` / ``accel_std`` (an IMU's, assumed) is added; the fixed base of the data collection repo stored the
    constant ``[0, 0, 0, 0, 0, 9.81]``.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._prev = torch.zeros(env.num_envs, 3, device=env.device)
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.last = torch.zeros(env.num_envs, 6, device=env.device)
        """Last reading (for :func:`base_motion_features`; the last constructed IMU term registers itself)."""
        env.__dict__["_drone_grasp_imu_term"] = self

    def reset(self, env_ids: Sequence[int] | None = None):
        if _keeps_base(self._env):
            return
        self._valid[_to_index(env_ids, self.device)] = False

    def __call__(
        self,
        env: ManagerBasedEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        gyro_std: float = 0.005,
        accel_std: float = 0.05,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        quat = base_quat_w(asset)
        vel = base_lin_vel_w(asset)
        acc = torch.where(self._valid[:, None], (vel - self._prev) / env.step_dt, torch.zeros_like(vel))
        self._prev = vel.clone()
        self._valid[:] = True
        gravity = torch.tensor(env.sim.cfg.gravity, device=env.device)
        f_b = math_utils.quat_apply_inverse(quat, acc - gravity)
        w_b = math_utils.quat_apply_inverse(quat, base_ang_vel_w(asset))
        self.last = torch.cat([w_b + gyro_std * torch.randn_like(w_b), f_b + accel_std * torch.randn_like(f_b)], dim=-1)
        return self.last


class ramp_base_motion(ManagerTermBase):
    """Curriculum: raise the base motion's ``amplitude_scale`` from ``initial`` to ``final`` while the training
    success rate (judge HELD at reset, EMA) stays at least ``min_success``: each reset episode then adds
    ``(final - initial) / resets_to_full`` (about 245 resets per iteration with 2048 environments).

    Like the unitree / Isaac Lab ADR style: the platform moves more only when the policy copes.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._success = 0.0
        self._scale = cfg.params.get("initial", 0.0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        term_name: str = "base_motion",
        initial: float = 0.0,
        final: float = 1.0,
        resets_to_full: float = 120000.0,
        min_success: float = 0.85,
        judge_term: str = "grasp_success",
    ):
        from .judge import HELD, get_judge

        ids = _to_index(env_ids, env.device)
        judge = get_judge(env)
        # the curriculum runs before the judge's reset: its phase is still the episode's outcome
        phase = judge.phase[ids]
        if phase.numel() > 0:
            held = (phase == HELD).float().mean().item()
            self._success = 0.95 * self._success + 0.05 * held
            if self._success >= min_success:
                self._scale = min(final, self._scale + (final - initial) * phase.numel() / resets_to_full)
        env.action_manager.get_term(term_name).amplitude_scale = self._scale
        return self._scale


def base_state(
    env: ManagerBasedEnv,
    default_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Privileged moving-base state (teacher only), shape (N, 12): the robot base's linear and angular velocity in its
    own frame [m/s, rad/s], its displacement from the episode's start pose in the start frame's axes [m] and gravity
    in the base frame (tilt); ``default_pos`` is the robot base's start position relative to the environment origin.
    The base IMU alone gives angular velocity and acceleration, not where the base is or how
    fast it goes; the teacher plateaued at about 81 % success on the moving Stewart platform without them."""
    asset = env.scene[asset_cfg.name]
    quat = base_quat_w(asset)
    lin = math_utils.quat_apply_inverse(quat, base_lin_vel_w(asset))
    ang = math_utils.quat_apply_inverse(quat, base_ang_vel_w(asset))
    start = torch.tensor(default_pos, device=env.device) + env.scene.env_origins
    disp = base_pos_w(asset) - start
    grav = math_utils.quat_apply_inverse(quat, torch.tensor([0.0, 0.0, -1.0], device=env.device).expand_as(lin))
    return torch.cat([lin, ang, disp, grav], dim=-1)


class stewart_fk_state(ManagerTermBase):
    """Stewart top-plate pose and velocity from the measured leg lengths by forward kinematics, shape (N, 12):
    x, y, z offset [m] and roll, pitch, yaw [rad] from the center pose, then their rates per second.

    Deployable: the platform controller reads its six actuator encoders (``noise`` [m] per leg, assumed) and solves
    the forward kinematics (``assets/stewart.py``); rates by finite difference over the policy step. This is what the
    student gets in place of the teacher's privileged ``base_state``.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._b, self._p = st.anchors(env.device)
        self._l0 = st.nominal_leg_length()
        asset = env.scene[cfg.params.get("asset_name", "robot")]
        self._legs = [asset.joint_names.index(j) for j in cfg.params["leg_joint_names"]]
        self._pose = torch.zeros(env.num_envs, 6, device=env.device)
        self._prev = torch.zeros(env.num_envs, 6, device=env.device)
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # top-plate center position and velocities in the world from the FK (for the arm action's deployable
        # relative-speed slowdown, ``base_velocity="fk"``); the plate center is the robot mount
        self.plate_pos_w = torch.zeros(env.num_envs, 3, device=env.device)
        self.plate_lin_vel_w = torch.zeros(env.num_envs, 3, device=env.device)
        self.plate_ang_vel_w = torch.zeros(env.num_envs, 3, device=env.device)
        self._rot_prev = torch.eye(3, device=env.device).repeat(env.num_envs, 1, 1)
        self.rate = torch.zeros(env.num_envs, 6, device=env.device)
        env.__dict__["_drone_grasp_fk_term"] = self

    def reset(self, env_ids: Sequence[int] | None = None):
        if _keeps_base(self._env):
            return
        ids = _to_index(env_ids, self.device)
        self._valid[ids] = False
        self._pose[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedEnv,
        leg_joint_names: list[str],
        asset_name: str = "robot",
        noise: float = 1.0e-4,
    ) -> torch.Tensor:
        lengths = env.scene[asset_name].data.joint_pos.torch[:, self._legs] + self._l0
        lengths = torch.nan_to_num(lengths + noise * torch.randn_like(lengths), nan=self._l0)
        guess = torch.where(self._valid[:, None], self._pose, torch.zeros_like(self._pose))
        self._pose = st.forward_kinematics(lengths, self._b, self._p, guess=guess)
        rate = torch.where(self._valid[:, None], (self._pose - self._prev) / env.step_dt, torch.zeros_like(self._pose))
        rot = st.rotation(self._pose[:, 3:])
        # angular velocity from the change of the plate rotation over the policy step (world = platform base frame)
        d = rot @ self._rot_prev.transpose(1, 2)
        skew = 0.5 * (d - d.transpose(1, 2))
        ang = torch.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], dim=-1) / env.step_dt
        self.plate_ang_vel_w = torch.where(self._valid[:, None], ang, torch.zeros_like(ang))
        self.plate_lin_vel_w = rate[:, :3]
        self.plate_pos_w = (
            env.scene.env_origins + torch.tensor([0.0, 0.0, st.HEIGHT], device=env.device) + self._pose[:, :3]
        )
        self._rot_prev = rot
        self._prev = self._pose.clone()
        self._valid[:] = True
        self.rate = rate
        return torch.cat([self._pose, rate], dim=-1)


FUTURE_HORIZONS = (0.1, 0.2, 0.3, 0.5, 1.0)
"""Future times [s] of the platform pose given to a policy by :func:`stewart_future_pose`."""


def _rpy_from_rotation(rot: torch.Tensor) -> torch.Tensor:
    """Roll, pitch, yaw of R = Rz(yaw) Ry(pitch) Rx(roll) (the platform's convention, ``assets/stewart.py``)."""
    roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
    pitch = -torch.asin(rot[:, 2, 0].clamp(-1.0, 1.0))
    yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
    return torch.stack([roll, pitch, yaw], dim=-1)


def stewart_future_pose(
    env: ManagerBasedEnv,
    horizons: tuple[float, ...] = FUTURE_HORIZONS,
    source: str = "true",
    asset_name: str = "robot",
    motion_term: str = "base_motion",
) -> torch.Tensor:
    """Where the Stewart top plate will be: the commanded pose at ``t + h`` for each horizon minus the plate's current
    pose (x, y, z [m], roll, pitch, yaw [rad] from the center pose), shape (N, 6 x len(horizons)).

    The platform's motion is a known sine command (:class:`StewartMotion`), so its future is exact in simulation: the
    baseline of a policy that knows the future base motion (a perfect predictor). ``source`` is the current pose:
    ``"true"`` (the simulated plate, teacher) or ``"fk"`` (the leg encoders' forward kinematics,
    :class:`stewart_fk_state`, what the real robot knows).
    """
    term = env.action_manager.get_term(motion_term)
    if source == "fk":
        now = env.__dict__["_drone_grasp_fk_term"]._pose
    else:
        robot = env.scene[asset_name]
        plate = robot.body_names.index("top_plate")
        base = robot.body_names.index("base_plate")
        pp = robot.data.body_link_pose_w.torch[:, plate]
        bp = robot.data.body_link_pose_w.torch[:, base]
        r_b = math_utils.matrix_from_quat(bp[:, 3:7])
        pos = math_utils.quat_apply_inverse(bp[:, 3:7], pp[:, :3] - bp[:, :3])
        pos = pos - torch.tensor([0.0, 0.0, st.HEIGHT], device=env.device)
        rot = r_b.transpose(1, 2) @ math_utils.matrix_from_quat(pp[:, 3:7])
        now = torch.cat([pos, _rpy_from_rotation(rot)], dim=-1)
    out = []
    for h in horizons:
        future = term.command_at(h)
        delta = future - now
        delta[:, 3:] = math_utils.wrap_to_pi(delta[:, 3:])
        out.append(delta)
    return torch.cat(out, dim=-1)


def base_motion_features(env: ManagerBasedEnv) -> torch.Tensor:
    """Deployable per-step input of the base-motion predictor, shape (N, 18): the Stewart FK pose and rates
    (:class:`stewart_fk_state`, x5 like the student's ``stewart_fk``) and the base IMU (:class:`base_imu`, specific
    force minus 9.81 on z). Read after those terms ran this step (they register themselves on the env)."""
    fk = env.__dict__["_drone_grasp_fk_term"]
    imu = env.__dict__["_drone_grasp_imu_term"].last.clone()
    imu[:, 5] -= 9.81
    return torch.cat([5.0 * fk._pose, 5.0 * fk.rate, imu], dim=-1)


class BaseMotionPredictor(torch.nn.Module):
    """MLP: the last ``history`` steps of :func:`base_motion_features` -> the future pose deltas of
    :func:`stewart_future_pose` (x5, the student's ``base_future`` units), as a correction of the constant-velocity
    extrapolation of the last FK rate. Trained by
    ``scripts/train_base_motion_predictor.py`` on data of ``scripts/collect_base_motion.py``."""

    def __init__(self, history: int, features: int = 18, outputs: int = 30, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        self.history, self.features = history, features
        # constant-velocity extrapolation of the last FK rate (features 6:12, x5) as the base the network corrects
        self.register_buffer("horizons", torch.tensor(FUTURE_HORIZONS).repeat_interleave(6))
        self.register_buffer("in_mean", torch.zeros(features))
        self.register_buffer("in_std", torch.ones(features))
        self.register_buffer("out_std", torch.ones(outputs))
        layers, dim = [], history * features
        for h in hidden:
            layers += [torch.nn.Linear(dim, h), torch.nn.ELU()]
            dim = h
        layers.append(torch.nn.Linear(dim, outputs))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        """``window`` (B, history, features), oldest first -> (B, outputs)."""
        x = (window - self.in_mean) / self.in_std
        const_vel = window[:, -1, 6:12].repeat(1, len(FUTURE_HORIZONS)) * self.horizons
        return const_vel + self.net(x.flatten(1)) * self.out_std


class stewart_predicted_future(ManagerTermBase):
    """Deployable counterpart of :func:`stewart_future_pose` (``source="fk"``, x5): a trained
    :class:`BaseMotionPredictor` (``model_path``, frozen) predicts the future platform pose deltas from the last
    steps of the FK and IMU (:func:`base_motion_features`). After a reset the history is padded with the first
    reading. Place it after the ``stewart_fk`` and ``base_imu`` terms of the group (they must run first).

    ``model_path`` may be a list (an ensemble): the output is the members' mean and ``std`` (N, 30) their spread,
    the prediction uncertainty of the intercept candidates (:func:`drone_grasp_rl.tasks.grasp.mdp.intercept`), times
    ``std_scale`` (the members agree more than their errors: ``scripts/compare_base_predictors.py`` reports the scale
    that covers 95 % of the errors within 2 std). The last constructed term registers itself on the env
    (``_drone_grasp_predictor_term``)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        paths = cfg.params["model_path"]
        paths = [paths] if isinstance(paths, str) else list(paths)
        self.models = []
        for path in paths:
            state = torch.load(path, map_location=env.device, weights_only=False)
            model = BaseMotionPredictor(**state["config"]).to(env.device)
            model.load_state_dict(state["model"])
            model.eval()
            self.models.append(model)
        self.model = self.models[0]
        self._buf = torch.zeros(env.num_envs, self.model.history, self.model.features, device=env.device)
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.mean = torch.zeros(env.num_envs, 30, device=env.device)
        self.std = torch.zeros(env.num_envs, 30, device=env.device)
        env.__dict__["_drone_grasp_predictor_term"] = self

    def reset(self, env_ids: Sequence[int] | None = None):
        if _keeps_base(self._env):
            return
        self._fresh[_to_index(env_ids, self.device)] = True

    def __call__(self, env: ManagerBasedEnv, model_path: str | list[str], std_scale: float = 1.0) -> torch.Tensor:
        f = base_motion_features(env)
        self._buf = torch.roll(self._buf, -1, dims=1)
        self._buf[:, -1] = f
        self._buf[self._fresh] = f[self._fresh, None, :]
        self._fresh[:] = False
        with torch.no_grad():
            out = torch.stack([m(self._buf) for m in self.models])
        self.mean = out.mean(0)
        self.std = out.std(0) * std_scale if len(self.models) > 1 else torch.zeros_like(self.mean)
        return self.mean
