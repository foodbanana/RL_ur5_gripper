# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 predicted future: the predictor slot's output for the actor and the true future for the critic.

Decomposed prediction (design (B), Woolfrey et al. 2021): the base pose is forecast by the slot's model
(:class:`~.predictor.OnlineAR` on the measured base channels), the drone's position in the rest frame is held, and
the two give the drone grasp point in the predicted base frame, ``p^B(t + tau) = R(t + tau)^T (p_drone - t(t +
tau))``. The actor gets ``e(tau) = p^B(t + tau) - p_tcp^B(t)``: where the grasp point will be relative to the TCP of
now. Because the base keeps being measured, ``e(0)`` follows the base motion while the marker is lost, which the
held relative estimate of ``drone_estimate`` cannot.

With option (a) (``TcpIncrementActionCfg.stabilize``) the TCP does not move with the base: its target is held in the
measured rest frame (L1: full pose; L2: the level frame, the measurement then has no translation and no yaw). The
TCP of now in the base frame then swings with the base over ``tau`` while the arm holds still, so ``relative_to=
"held"`` puts the TCP of now into the rest frame and moves the base only: ``e(tau) = R(t + tau)^T (p_drone - p_tcp^S)``,
``p_tcp^S = t(t) + R(t) p_tcp^B(t)``, what the base rotation leaves for the policy. Default since 2026-12-25 (user
decision): the old ``"tcp_now"`` gives the actor a false swing as large as the base translation and forecast worse
than no change (zero-action check, L1, tau 1 s: 90 mm against 55 mm for ``held`` and 60 mm for no change). Without
option (a) both are the same. The critic's :func:`true_future` keeps the TCP of now.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from .judge import get_judge
from .predictor import OnlineAR, at_offsets
from .sensors import _sensor_term, _SteppedTerm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg


def _taus(horizon: float, tau_step: float) -> list[float]:
    return [round(k * tau_step, 6) for k in range(int(round(horizon / tau_step)) + 1)]


def future_dim(horizon: float = 1.5, tau_step: float = 0.1, base_taus: tuple[float, ...] = ()) -> int:
    """Size of the future without the flag: e(tau) (3 per tau) + base pose (6 per base tau)."""
    return 3 * len(_taus(horizon, tau_step)) + 6 * len(base_taus)


BASE_TAUS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def _rot(rpy: torch.Tensor) -> torch.Tensor:
    """(..., 3) roll, pitch, yaw -> (..., 3, 3) rotation of the sim platform chain (yaw, pitch, roll)."""
    shape = rpy.shape[:-1]
    r = rpy.reshape(-1, 3)
    q = math_utils.quat_from_euler_xyz(r[:, 0], r[:, 1], r[:, 2])
    return math_utils.matrix_from_quat(q).reshape(*shape, 3, 3)


class predicted_future(_SteppedTerm):
    """Predictor slot output for the actor, (N, 85) with the defaults: ``e(tau)`` for ``tau`` = 0, ``tau_step``, ..
    ``horizon`` [s] in the arm base frame (3 each, 16 x 3), the predicted base pose at ``base_taus`` (x, y, z [m] from
    the rest pose, roll, pitch, yaw [rad]; 6 each, 6 x 6), and whether a drone position is held yet (1).

    Base channels per env as the base measurement gives them: L1 the motion-capture pose, L2 only roll and pitch of
    the AHRS attitude (translation and yaw unknown: predicted as 0, so ``e(tau)`` then carries only the tilt; with the
    base measurement's ``l2_imu`` also heave and yaw from the IMU, surge and sway still 0). The
    model (``interval``, ``order``, ``window``) was chosen by ``scripts/bench_predictor.py``: AR(20) at 10 Hz on an
    8 s window predicts the drone point of the training motion 1 s ahead to 6.6 / 4.7 / 9.5 mm RMS at C1 / C2 / C3
    (holding the last value: 40 / 70 / 92 mm). ``clamp`` (from 2026-12-25, after ``v2_teacher_f`` started) keeps the
    rolled-forward base inside the window's range widened by half its span (:class:`OnlineAR`): without it the slot
    reached 50-150 rad in rare env-steps at C4. The newest base sample is about ``base_lag`` old (motion capture
    latency), so the future is read at ``tau + base_lag``.

    Drone: each fresh marker estimate (valid) becomes a point in the rest frame at its capture time (age of the
    estimate: the TCP from the forward kinematics of that step, the measured base pose of that time). ``drone_model``
    ``hold``: the held point follows these with time constant ``drone_tau`` [s] and stays during a loss. ``cv``: an
    alpha-beta filter (gain ``1 - exp(-dt / drone_tau)``, velocity gain for critical damping) carries the point to
    the present with its velocity, also through a loss of up to ``max_extrapolation`` [s]. Either way the drone is
    taken to stay where it is now over the horizon (as the critic's true future). In ``check_v2_task`` (C2 with the
    hover drift, 8 envs) ``cv`` was worse than ``hold`` at the grasp point (e(0) 43 vs 22 mm RMS: a velocity from
    noisy points carried through the loss), and ``drone_tau`` 0.15 s did a little better than 0.3 / 0.6 s (32 envs,
    e(0) 8 / 11 / 16 mm with the marker in view).

    History before the episode: with the warm start the base was already moving, so the first call of an episode
    fills the history with the motion command of the past ``window`` plus the episode's motion-capture noise (a real
    predictor runs continuously); with a ramped start the history is the rest pose.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        p = self.p
        n, dev = env.num_envs, env.device
        self.dt = env.step_dt
        self.stride = max(1, round(p["interval"] / self.dt))
        self.interval = self.stride * self.dt
        window = int(round(p["window"] / self.interval))
        self.ar = OnlineAR(n * 6, p["order"], window, self.stride, p["ridge"], dev, clamp=p["clamp"])
        self.taus = torch.tensor(_taus(p["horizon"], p["tau_step"]), device=dev)
        self.base_taus = torch.tensor(p["base_taus"], device=dev)
        reach = max(p["horizon"], max(p["base_taus"], default=0.0)) + p["base_lag"]
        self.steps = int(math.ceil(reach / self.interval)) + 1
        self.tcp_hist = torch.zeros(n, int(math.ceil(0.15 / self.dt)) + 2, 3, device=dev)
        self.drone_r = torch.zeros(n, 3, device=dev)
        self.drone_v = torch.zeros(n, 3, device=dev)
        self.since = torch.zeros(n, device=dev)  # time since the last fresh estimate [s]
        self.has_drone = torch.zeros(n, dtype=torch.bool, device=dev)
        self.need_fill = torch.ones(n, dtype=torch.bool, device=dev)
        self.fill_now = torch.zeros(n, 6, device=dev)  # the first step's sample (the measurement starts empty)
        self._ar_n = torch.arange(n, device=dev)
        self.dim = future_dim(p["horizon"], p["tau_step"], p["base_taus"]) + 1
        self.iv: dict[str, torch.Tensor] | None = None  # evaluation-time intervention, see :meth:`set_intervention`
        self._seq_hist: list[torch.Tensor] = []

    def set_intervention(
        self,
        noise: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        delay: torch.Tensor | None = None,
        rot_bias: torch.Tensor | None = None,
    ) -> None:
        """Prediction-error intervention (evaluation only, design "예측 오차 개입"), per env, on the predicted base
        trajectory, so ``e(tau)`` and the predicted base pose carry the same error (whoever reads either gets it):

        - ``noise`` (N,) [m]: white noise on the predicted base position, std ``noise * tau / horizon`` (none at
          tau = 0, growing over the horizon as a predictor's error does), fresh every step;
        - ``bias`` (N, 3) [m]: fixed offset of the predicted base position (rest frame), ``bias * tau / horizon``;
        - ``scale`` (N,): predicted change from tau = 0 times ``scale`` (all six channels);
        - ``delay`` (N,) [policy steps, 0..3]: the forecast made that many steps ago, read at the same absolute time;
        - ``rot_bias`` (N, 3) [rad]: fixed offset of the predicted roll, pitch, yaw, ``rot_bias * tau / horizon``. With
          the target holding the base rotation is all of the forecast that enters ``e(tau)`` (review A1, 2026-12-31),
          so this error reaches every method's ``e(tau)``, held or not.
        """
        n, dev = self.num_envs, self.device
        self.iv = {
            "noise": noise if noise is not None else torch.zeros(n, device=dev),
            "bias": bias if bias is not None else torch.zeros(n, 3, device=dev),
            "scale": scale if scale is not None else torch.ones(n, device=dev),
            "delay": (delay if delay is not None else torch.zeros(n, device=dev)).long().clamp(0, 3),
            "rot_bias": rot_bias if rot_bias is not None else torch.zeros(n, 3, device=dev),
        }

    def _forecast(self, seq: torch.Tensor, taus: torch.Tensor, base_lag: float, n: int) -> torch.Tensor:
        """Base pose (N, J, 6) at ``taus`` from the AR forecast, with the intervention if set."""
        pose = at_offsets(seq, (taus + base_lag) / self.interval).view(n, 6, -1).transpose(1, 2)
        if self.iv is None:
            return pose
        iv = self.iv
        for kd in range(1, 4):
            sel = iv["delay"] == kd
            if bool(sel.any()) and len(self._seq_hist) > kd:
                old = at_offsets(self._seq_hist[-1 - kd], (taus + base_lag + kd * self.dt) / self.interval)
                pose = torch.where(sel[:, None, None], old.view(n, 6, -1).transpose(1, 2), pose)
        now = at_offsets(seq, (taus[:1] * 0.0 + base_lag) / self.interval).view(n, 6, 1).transpose(1, 2)
        pose = now + iv["scale"][:, None, None] * (pose - now)
        w = (taus / float(self.p["horizon"]))[None, :, None]  # (1, J, 1)
        pos = pose[..., :3] + w * (iv["bias"][:, None] + iv["noise"][:, None, None] * torch.randn_like(pose[..., :3]))
        return torch.cat([pos, pose[..., 3:] + w * iv["rot_bias"][:, None]], dim=-1)

    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        self.has_drone[ids] = False
        self.drone_r[ids] = 0.0
        self.drone_v[ids] = 0.0
        self.since[ids] = 0.0
        self.need_fill[ids] = True  # the episode's motion is drawn after the observation reset: fill on first call
        self._invalidate()

    def _fill(self, env: ManagerBasedEnv, ids: torch.Tensor, b, motion_term: str, base_lag: float):
        """History of the new episodes ``ids``: the commanded past with measurement noise (warm start) or rest."""
        k = ids.numel()
        length = self.ar.length + 1  # the history and the first step's sample
        hist = torch.zeros(k, 6, length, device=self.device)
        motion = env.action_manager._terms.get(motion_term)
        if motion is not None and getattr(motion.cfg, "warm_start", False):
            t = motion.time[ids][:, None] - base_lag - self.dt * torch.arange(length - 1, -1, -1, device=self.device)
            # sines and, at C4, the replayed roll / pitch / yaw (before 2026-12-25 the sines only: a replay episode
            # started from a history that was not its motion)
            hist = motion.motion.past_pose(ids, t) * motion.amplitude_scale  # (k, 6, L)
            noise = torch.randn_like(hist)
            noise[:, :3] *= b.pos_noise[ids][:, None, None]
            noise[:, 3:] *= b.rot_noise[ids][:, None, None]
            hist = hist + noise
            hist[:, :3] += b.calib_pos[ids][:, :, None]
            l2 = b.l2[ids]
            hist[l2, :3] = 0.0
            hist[l2, 5] = 0.0
            if getattr(b, "l2_imu", False) and bool(l2.any()):  # heave and yaw as the IMU estimate had them
                est = b.l2_history(ids[l2], length)
                hist[l2, 2] = est[:, 0]
                hist[l2, 5] = est[:, 1]
        rows = (ids[:, None] * 6 + torch.arange(6, device=self.device)).reshape(-1)
        self.ar.reset(rows, hist[:, :, :-1].reshape(k * 6, length - 1))
        self.fill_now[ids] = hist[:, :, -1]

    def __call__(
        self,
        env: ManagerBasedEnv,
        interval: float = 0.1,
        order: int = 20,
        window: float = 8.0,
        ridge: float = 1e-4,
        clamp: float | None = 0.5,
        horizon: float = 1.5,
        tau_step: float = 0.1,
        base_taus: tuple[float, ...] = BASE_TAUS,
        base_lag: float = 0.015,
        drone_tau: float = 0.15,
        drone_model: str = "hold",
        max_extrapolation: float = 1.0,
        drone_term: str = "drone",
        base_term: str = "base",
        action_name: str = "arm_action",
        motion_term: str = "base_motion",
        zero_part: str | None = None,
        relative_to: str = "held",
        drone_view: str = "teacher",
    ) -> torch.Tensor:
        n, dev = env.num_envs, env.device
        if not hasattr(env, "termination_manager"):  # shape probe while the managers are built
            return torch.zeros(n, future_dim(horizon, tau_step, base_taus) + 1, device=dev)
        if not self._fresh(env):
            return self.out
        b = _sensor_term(env, base_term)
        d = _sensor_term(env, drone_term)
        arm = env.action_manager.get_term(action_name)
        first = env.episode_length_buf == 0
        fill = self.need_fill & first
        if bool(fill.any()):
            self._fill(env, fill.nonzero()[:, 0], b, motion_term, base_lag)
            self.need_fill &= ~fill

        # 1. measured base channels (x, y, z, roll, pitch, yaw); the first step of an episode repeats the history
        rpy1 = math_utils.wrap_to_pi(torch.stack(math_utils.euler_xyz_from_quat(b.held[:, 3:7]), dim=-1))
        rpy2 = math_utils.wrap_to_pi(torch.stack(math_utils.euler_xyz_from_quat(b.q_ahrs), dim=-1))
        ch1 = torch.cat([b.held[:, :3], rpy1], dim=-1)
        if getattr(b, "l2_imu", False):  # heave and yaw from the IMU (base_measurement l2_imu)
            z0 = torch.zeros(n, 2, device=dev)
            ch2 = torch.cat([z0, b.l2_est[:, :1], rpy2[:, :2], b.l2_est[:, 1:]], dim=-1)
        else:
            ch2 = torch.cat([torch.zeros(n, 3, device=dev), rpy2[:, :2], torch.zeros(n, 1, device=dev)], dim=-1)
        ch = torch.where(b.l2[:, None], ch2, ch1)
        ch = torch.where(first[:, None], self.fill_now, ch)
        self.ar.push(ch.reshape(-1))
        buf = self.ar.buf.view(n, 6, -1)

        # 2. TCP in the base frame (forward kinematics) for the capture times
        tcp, _ = arm.tcp_pose_b()
        self.tcp_hist = torch.cat([self.tcp_hist[:, 1:], tcp[:, None]], dim=1)
        self.tcp_hist = torch.where(first[:, None, None], tcp[:, None].expand_as(self.tcp_hist), self.tcp_hist)

        # 3. fresh marker estimate -> drone point in the rest frame at its capture time
        # the student's predictor (env_cfg.use_student without the teacher's slot) reads the student's view of the
        # marker estimate, so student-only losses also hold the drone point of e(tau)
        est = d.out_student if drone_view == "student" and getattr(d, "out_student", None) is not None else d.out
        valid = est[:, 9] > 0.5
        age = est[:, 10]
        kt = (age / self.dt).round().long().clamp(0, self.tcp_hist.shape[1] - 1)
        tcp_cap = self.tcp_hist[self._ar_n, -1 - kt]
        jb = ((age - base_lag) / self.dt).clamp(0.0, float(buf.shape[2] - 2))
        j0 = jb.floor().long()
        f = (jb - j0)[:, None]
        base_cap = buf[self._ar_n, :, -1 - j0] * (1.0 - f) + buf[self._ar_n, :, -2 - j0] * f
        p_new = base_cap[:, :3] + (_rot(base_cap[:, 3:]) @ (tcp_cap + est[:, :3])[..., None])[..., 0]
        alpha = 1.0 - math.exp(-self.dt / drone_tau)
        if drone_model == "cv":
            # carry the point to now (no further than max_extrapolation after the last estimate), then correct it
            # with the residual at the estimate's capture time
            go = (self.since < max_extrapolation).float()[:, None]
            self.drone_r = self.drone_r + go * self.drone_v * self.dt
            self.since = self.since + self.dt
            res = p_new - (self.drone_r - self.drone_v * age[:, None])
            beta = alpha * alpha / (2.0 - alpha)
            r_upd = torch.where(self.has_drone[:, None], self.drone_r + alpha * res, p_new + self.drone_v * 0.0)
            v_upd = torch.where(self.has_drone[:, None], self.drone_v + beta / self.dt * res, self.drone_v * 0.0)
            self.drone_r = torch.where(valid[:, None], r_upd, self.drone_r)
            self.drone_v = torch.where(valid[:, None], v_upd, self.drone_v)
            self.since = torch.where(valid, 0.0, self.since)
        else:
            upd = torch.where(self.has_drone[:, None], self.drone_r + alpha * (p_new - self.drone_r), p_new)
            self.drone_r = torch.where(valid[:, None], upd, self.drone_r)
        self.has_drone |= valid

        # 4. base forecast -> e(tau) and the base future
        seq = self.ar.predict(self.steps)  # (N * 6, steps + 1)
        if self.iv is not None:
            self._seq_hist = (self._seq_hist + [seq])[-4:]
        pose = self._forecast(seq, self.taus, base_lag, n)  # (N, J, 6)
        if relative_to == "held" and arm.cfg.stabilize:
            now = pose[:, 0]  # the forecast at tau 0 (+ base_lag): the base pose of now
            tcp_s = now[:, :3] + (_rot(now[:, 3:]) @ tcp[..., None])[..., 0]
            rel = (self.drone_r - tcp_s)[:, None].expand(-1, pose.shape[1], -1)
            e = (_rot(pose[..., 3:]).transpose(-1, -2) @ rel[..., None])[..., 0]
        else:
            assert relative_to in ("tcp_now", "held"), relative_to
            rel = self.drone_r[:, None] - pose[..., :3]
            p_b = (_rot(pose[..., 3:]).transpose(-1, -2) @ rel[..., None])[..., 0]
            e = p_b - tcp[:, None]
        e = torch.where(self.has_drone[:, None, None], e, 0.0)
        base_f = self._forecast(seq, self.base_taus, base_lag, n)
        if zero_part in ("e", "all"):  # experiment: which part of the slot the teacher uses (same size, no information)
            e = torch.zeros_like(e)
        if zero_part in ("base", "all"):
            base_f = torch.zeros_like(base_f)
        self.out = torch.cat([e.flatten(1), base_f.flatten(1), self.has_drone.float()[:, None]], dim=-1)
        return self.out


def true_future(
    env: ManagerBasedEnv,
    horizon: float = 1.5,
    tau_step: float = 0.1,
    base_taus: tuple[float, ...] = BASE_TAUS,
    action_name: str = "arm_action",
    motion_term: str = "base_motion",
    judge_term: str = "grasp_success",
    relative_to: str = "tcp_now",
    drone_future: bool = False,
    drone_term: str = "drone_hover",
    base_future: bool = True,
) -> torch.Tensor:
    """Critic: the same future from the motion command and the true drone grasp point held where it is now, (N, 84)
    with the defaults (``e(tau)`` 16 x 3, base pose 6 x 6). ``relative_to`` as in :class:`predicted_future`, with the
    true base pose of now in place of the measured one: ``"tcp_now"`` (the critic's, kept for the trained runs) or
    ``"held"`` (the future oracle L0 of the design, actor and critic; with option (a) the TCP stays where it is now in
    the rest frame, so ``e(tau) = R(t+tau)^T (p_drone - t(t) - R(t) p_tcp^B(t))``). The drone point is held where it is
    now in both (its drift, OU and gusts are not given), or with ``drone_future`` moved by the hover target's drift
    over tau (:meth:`DroneHoverControllerV2.reference_shift`; the drift path is known, the OU disturbance and gusts
    are not). ``base_future=False`` holds the base at its pose of now over tau (in ``e(tau)`` and the base pose part):
    with ``drone_future`` that is the drone part of the oracle alone, the split of review item C2 (2026-12-31; the
    base part alone is ``drone_future=False``)."""
    n, dev = env.num_envs, env.device
    if not hasattr(env, "termination_manager"):  # shape probe while the managers are built
        return torch.zeros(n, future_dim(horizon, tau_step, base_taus), device=dev)
    motion = env.action_manager.get_term(motion_term)
    arm = env.action_manager.get_term(action_name)
    zero = env.scene.env_origins + torch.tensor(motion.cfg.arm_base_zero, device=dev)
    drone_r = get_judge(env, judge_term).grasp_point_w() - zero
    tcp, _ = arm.tcp_pose_b()
    taus = _taus(horizon, tau_step)
    if base_future:
        pose = torch.stack([motion.command_at(t) for t in taus], dim=1)  # (N, J, 6)
    else:
        pose = motion.command_at(0.0)[:, None].expand(-1, len(taus), -1)
    drone_f = drone_r[:, None].expand(-1, len(taus), -1)
    if drone_future:
        drone_f = drone_f + env.action_manager.get_term(drone_term).reference_shift(taus)
    if relative_to == "held" and arm.cfg.stabilize:
        now = pose[:, 0]
        tcp_s = now[:, :3] + (_rot(now[:, 3:]) @ tcp[..., None])[..., 0]
        rel = drone_f - tcp_s[:, None]
        e = (_rot(pose[..., 3:]).transpose(-1, -2) @ rel[..., None])[..., 0]
    else:
        assert relative_to in ("tcp_now", "held"), relative_to
        p_b = (_rot(pose[..., 3:]).transpose(-1, -2) @ (drone_f - pose[..., :3])[..., None])[..., 0]
        e = p_b - tcp[:, None]
    if base_future:
        base_f = torch.stack([motion.command_at(t) for t in base_taus], dim=1)
    else:
        base_f = motion.command_at(0.0)[:, None].expand(-1, len(base_taus), -1)
    return torch.cat([e.flatten(1), base_f.flatten(1)], dim=-1)
