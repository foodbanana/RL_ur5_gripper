# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gate 0 baselines (design tex, the system baseline ladder): (1) reactive PID, (3) predictive MPC (Woolfrey 2021
style), both closing by the common rule R2, and (3+) the grasp-aware MPC that decides the close itself.

They use what the teacher's actor gets and nothing else: the drone estimate (``mdp.drone_estimate``, with its noise,
delay and view losses), the predictor slot (``mdp.predicted_future``: e(tau) for tau = 0 .. 1.5 s) and the arm's
forward kinematics; they drive the same action terms (TCP increment of at most ``max_step`` per policy step, latched
close command), so the low-level layer, the safety filter, the judge and the episode starts are the teacher's.

Approach (all three): first to a point ``below`` under the grasp point, then straight up into it once the TCP is
within ``r_xy`` of it horizontally (fingers open around the waist from below, as the scripted grasp of
``check_v2_task``). The yaw of the gripper is not an action, so the yaw term of (3+) is left out.

Arm model of the MPCs: the TCP follows the position target with a first-order lag per policy step,
``p(k+1) = p(k) + alpha (q(k+1) - p(k))``, ``q(k+1) = q(k) + u(k)``; ``alpha`` fit to steps and a chirp of target
increments on a still base (0.58, 6 mm RMS; a second-order fit, 18 rad/s and damping 0.6, gave 5.5 mm; 0.35 from the
step lag of ``check_v2_task`` made the plan overshoot by 2 cm). Per axis the plan is linear in the increments, so the
unconstrained least-squares plan is one fixed matrix for all envs; the first increment is clipped
as the action term clips it.

Close rules:

- R2 (design: ``||e(t + t_c)|| <= r_c`` for ``k`` steps and ``||de/dt|| <= v_max``), read at the moment the fingers
  arrive, ``t_c`` after the command (they reach the waist grip angle about 1.1 s after it at the profile speed), so a
  method may close while it still rises into the grasp point, as the teachers do (contact after the close command is
  not a collision). Error and relative speed at arrival: (1) has no plan; its TCP tracks the grasp point with the
  following error of a P loop, speed / kp, so it closes when the grasp point's predicted speed at t_c is low (taking
  its TCP as held instead, the error e(t_c) - e(0) over 1.1 s almost never met r_c on a moving base, and the open
  fingers waited at the drone until it hit them); (3) uses its plan's TCP.
- (3+): for each candidate capture time ``t*`` within ``t_star_max`` the plan is re-solved with the fingers' window
  around the arrival (``window`` s before and after ``t* + t_c``) weighted up; the cost is the error and the relative
  speed at arrival and the largest error in the window (constraint ``<= r_c``); close when the best ``t*`` is now and
  its window meets the constraint.

Status (gate 0, desktop grid, 32 per cell, warm start), mean success over the seen moving cells / still base:
(3+) 50.5 / 81 % at L1 (0.2 Hz small / mid / big 72 / 94 / 84 %, 0.5 Hz 91 / 81 / 59 %; f50 1.21 / 0.81 / 0.58 Hz),
18.5 / 75 % at L2 (the heave is unknown there, so once the marker is lost the held drone point misses it by
centimeters); (3) 51.3 / 84 % at L1, the same within the noise; (1) 3.4 / 69 % at L1 (collisions while it waits at
the drone on a moving base). Remaining ends of the MPCs at L1: collisions and propeller strikes at 1-1.5 Hz.

``grasp_dz``: on a still base the grasps failed (fingers stopping below the grip angle range) when the TCP was level
with the waist middle as the fingers met it (23 of 34 succeeded) and nearly never when it was 8-12 mm below (25 of
26); the grid gave 0 / -4 / -8 / -12 mm: still 56 / 72 / 81 / 84 %, moving mean 43.8 / 46.4 / 50.5 / 48.7 %. The
pad geometry explains it (``env_cfg.PAD_ABOVE_TCP``, 7.8 mm), and the task's grasp point now includes it, so the
default is 0 (the numbers above were taken with the waist middle as the grasp point and ``grasp_dz`` -8 mm).

Drone motion (option ``vel_decay`` > 0, review B1, 2026-12-31): the slot holds the drone still in the rest frame over
the horizon, so the hovering drone's own drift (up to 5 cm, 0.05-0.5 Hz) enters the plans only as the held point
catches up. With the option the drone point of e(tau) moves along an estimate of the drone's velocity over the rest
frame (the estimate's rate of e^B, the TCP velocity and the slot's base motion; :meth:`_Baseline._drone_motion`),
levelling off after ``vel_decay``; ``vel_tau`` filters the velocity. Off (0) by default: e(tau) is the slot's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .mdp.sensors import _sensor_term

TAU_STEP = 0.1  # predictor e(tau) grid [s] (mdp.predicted_future default)


@dataclass
class BaselineCfg:
    """Parameters shared by the baselines; ``scripts/tune_baselines.py`` searches them (fixed budget, recorded)."""

    below: float = 0.08  # pre-grasp point under the grasp point [m]
    r_xy: float = 0.012  # horizontal distance to go up [m]
    r_z: float = 0.03  # vertical distance to the pre-grasp point to go up [m]
    rise_time: float = 0.3  # the target moves from the pre-grasp point to the grasp point over this time [s]
    grasp_dz: float = 0.0  # final target this far above the grasp point (base z) [m], see the module notes
    # R2
    t_c: float = 1.1  # close command to finger arrival [s]
    r_c: float = 0.012  # [m]
    k_steps: int = 3
    v_max: float = 0.05  # [m/s]
    # (1) PID on e^B: TCP velocity command [m/s] = kp e + ki int e + kd de/dt
    kp: float = 4.0
    ki: float = 0.5
    kd: float = 0.0
    i_limit: float = 0.02  # [m s]
    # (3), (3+) MPC
    alpha: float = 0.58
    alpha_dt: float = 1.0 / 30.0  # policy step alpha was fit at [s]; other rates use 1 - (1 - alpha)^(dt / alpha_dt)
    horizon: float = 0.5  # (3) plan length [s]
    w_u: float = 0.02  # increment weight (per max_step^2)
    w_du: float = 0.05  # increment change weight
    # (3+)
    window_weight: float = 10.0
    window: float = 0.3  # fingers' window before and after the arrival [s]
    w_v: float = 0.1  # relative speed at arrival [s^2]
    t_star_max: float = 0.4  # latest capture time considered [s]
    # yaw (with the arm's yaw rule layer on): go up and close only once the fingers are across the waist
    yaw_tol: float = 0.087  # [rad]
    # (3+) with the close by the grasp quality network Q of M (mpc_grasp_q)
    q_path: str = ""
    q_thresh: float = 0.5
    # drone motion (option, review B1; module notes): the slot's held drone point carried along the drone's own
    # velocity, which levels off after ``vel_decay`` [s]; 0 = off (the slot's e(tau) as before)
    vel_decay: float = 0.0
    vel_tau: float = 0.15  # low-pass time constant of the velocity estimate [s]
    extra: dict = field(default_factory=dict)


def _interp_grid(grid: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    """(N, J, 3) values on the tau grid (step ``TAU_STEP``) -> (N, K, 3) at ``taus`` (K,) [s], linear, clamped."""
    j = grid.shape[1] - 1
    o = (taus / TAU_STEP).clamp(0.0, float(j))
    i0 = o.floor().long().clamp(max=j - 1)
    f = (o - i0)[None, :, None]
    return grid[:, i0] * (1.0 - f) + grid[:, i0 + 1] * f


def _plan_matrices(alpha: float, h: int, w: torch.Tensor, w_u: float, w_du: float):
    """Effect matrix G (H, H) of the increments u(0..H-1) on p(1..H), and the plan gain K = (G'WG + R)^-1 G'W."""
    k = torch.arange(1, h + 1, dtype=torch.float64)[:, None]
    j = torch.arange(h, dtype=torch.float64)[None, :]
    g = torch.where(j < k, 1.0 - (1.0 - alpha) ** (k - j), torch.zeros(()).double())
    d = torch.eye(h, dtype=torch.float64) - torch.diag(torch.ones(h - 1, dtype=torch.float64), -1)
    r = w_u * torch.eye(h, dtype=torch.float64) + w_du * d.T @ d
    wd = torch.diag(w.double())
    gain = torch.linalg.solve(g.T @ wd @ g + r, g.T @ wd)
    return g.float(), gain.float()


class _Baseline:
    """Common part: inputs, approach target, R2, actions (N, 4) = TCP increment (3) + gripper (1)."""

    name = "base"

    def __init__(self, env, cfg: BaselineCfg | None = None, arm: str = "arm_action", gripper: str = "gripper_action"):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.cfg = cfg or BaselineCfg()
        e = self.env
        self.n, self.dev, self.dt = e.num_envs, e.device, e.step_dt
        self.arm = e.action_manager.get_term(arm)
        self.grip = e.action_manager.get_term(gripper)
        self.close_low = float(self.grip.cfg.close_threshold) - 1.0
        self.max_step = float(self.arm.cfg.max_step)
        self.alpha = 1.0 - (1.0 - self.cfg.alpha) ** (self.dt / self.cfg.alpha_dt)
        self.up = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.rise = torch.zeros(self.n, device=self.dev)  # 0 at the pre-grasp point .. 1 at the grasp point
        self.close = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.r2_count = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self._below = torch.tensor([0.0, 0.0, -self.cfg.below], device=self.dev)
        self._dz = torch.tensor([0.0, 0.0, self.cfg.grasp_dz], device=self.dev)
        self.prev_err = torch.zeros(self.n, 3, device=self.dev)
        self.g_close = torch.zeros(self.n, 3, device=self.dev)  # slot's drone point when the fingers stopped
        self.held = torch.zeros(self.n, dtype=torch.bool, device=self.dev)  # fingers stopped on something
        self.prev_angle = torch.zeros(self.n, device=self.dev)
        from .mdp.judge import get_judge

        self._judge = get_judge(self.env)
        self.rate = torch.zeros(self.n, 3, device=self.dev)  # low-passed rate of the method's error [m/s]
        self.fresh = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        # drone motion option (cfg.vel_decay > 0), see _drone_motion
        self.v_drone = torch.zeros(self.n, 3, device=self.dev)  # drone velocity over the rest frame, base axes [m/s]
        self.s_held = torch.zeros(self.n, 3, device=self.dev)  # shift of the drone point when the fingers stopped
        self._p_hist = torch.zeros(self.n, 8, 3, device=self.dev)  # TCP in the frame e(tau) holds it in, newest last
        self._b_hist = torch.zeros(self.n, 8, 3, device=self.dev)  # base-induced velocity at the grasp point
        self._v_fresh = torch.ones(self.n, dtype=torch.bool, device=self.dev)

    # -- inputs --
    def _drone(self):
        return _sensor_term(self.env, "drone").out  # e^B 0:3, e^T 3:6, rate 6:9, valid 9, age 10

    def _future(self) -> tuple[torch.Tensor, torch.Tensor]:
        """e(tau) grid (N, 16, 3) relative to the TCP now, with the slot's flag; before the slot holds a drone point
        the held estimate e^B stands in for every tau. Once the closing fingers stop on something (gripper angle,
        which the real gripper reports, no longer changing) the drone point is frozen: with the drone in the hand,
        each new marker estimate moves with the hand, and following them walks the arm off along the estimate's bias
        (seen on a still base: 5 cm in 1 s, ending in a push). Freezing at the close command instead loses the
        drone's own drift during the 1 s of closing. The shift is added in the base frame (the base turns by at most
        6 deg)."""
        term = _sensor_term(self.env, "future")
        fut = term.out
        j = int(round(1.5 / TAU_STEP)) + 1
        grid = fut[:, : 3 * j].view(self.n, j, 3)
        has = fut[:, -1] > 0.5
        d = self._drone()
        e_b = d[:, :3]
        raw = grid
        grid = torch.where(has[:, None, None], grid, e_b[:, None].expand_as(grid))
        angle = self._judge.gripper_angle()
        stopped = self.close & ~self.fresh & (angle > 0.1) & ((angle - self.prev_angle).abs() < 0.05 * self.dt)
        self.prev_angle = angle.clone()
        self.held |= stopped
        self.g_close = torch.where(self.held[:, None], self.g_close, term.drone_r)
        grid = grid + (self.g_close - term.drone_r)[:, None]
        if self.cfg.vel_decay > 0.0:
            grid = grid + self._drone_motion(raw, has, d, term)
        self.fresh[:] = False
        return grid, has

    def _drone_motion(self, raw: torch.Tensor, has: torch.Tensor, d: torch.Tensor, term) -> torch.Tensor:
        """Shift (N, J, 3) of the drone point of e(tau) along the drone's own velocity (option ``vel_decay``).

        Frames: e(tau) is the grasp point in the base frame predicted for t + tau minus the TCP of now, with the drone
        point held still in the measured rest frame (``future.predicted_future``; L2: the level frame, no surge and
        sway). The drone's velocity over that frame, in base axes, is ``v = de^B/dt + w + b``: the estimate's rate of
        e^B (seen from the moving base frame), ``w`` the TCP velocity in the frame e(tau) holds the TCP in (base frame;
        with option (a) the measured rest frame of the arm's stabilization, turned into base axes), and ``b`` the
        velocity of a rest-fixed point at the grasp point as the base carries it, minus the slope of the slot's e(tau)
        over its first 0.1 s (so the base motion is the slot's). All three at the estimate's capture time (``age``
        ago): ``w`` by a central difference of the TCP history, ``b`` from the forecast made 0.05 s before it (the
        slope over [0, 0.1 s] is that of its middle). Per fresh estimate ``v`` is low-passed with ``vel_tau``; during
        a loss and once the fingers stopped it stays.

        The held point is where the drone was ``L = age + drone_tau - dt / 2`` ago (estimate delay plus the lag of
        the slot's first-order hold), so at t + tau the drone is at ``held + v g(tau)``, ``g = T (1 - exp(-(tau + L) /
        T))``, ``T = vel_decay``: constant velocity at first, levelling off at ``v T`` (the drift's velocity turns over
        within a second; a loss only lengthens ``L``, so the shift stays bounded). The shift is added in the base frame
        of now (the base turns by at most 6 deg, as for the frozen point). Once the fingers stop, the shift of tau = 0
        at that moment is kept for every tau (the drone point frozen there, see :meth:`_future`)."""
        c, dt = self.cfg, self.dt
        kmax = self._p_hist.shape[1]
        tcp, _ = self.arm.tcp_pose_b()
        rot = None
        if self.arm.cfg.stabilize:  # e(tau) holds the TCP of now in the measured rest frame
            t, rot = self.arm._base_in_rest()
            p = (rot @ tcp[..., None])[..., 0] + t
        else:
            p = tcp
        b = torch.where(has[:, None], -(raw[:, 1] - raw[:, 0]) / TAU_STEP, torch.zeros_like(tcp))
        new = self._v_fresh[:, None, None]
        roll_p = torch.cat([self._p_hist[:, 1:], p[:, None]], 1)
        roll_b = torch.cat([self._b_hist[:, 1:], b[:, None]], 1)
        self._p_hist = torch.where(new, p[:, None].expand_as(self._p_hist), roll_p)
        self._b_hist = torch.where(new, b[:, None].expand_as(self._b_hist), roll_b)
        age = d[:, 10]
        rows = torch.arange(self.n, device=self.dev)
        k = (age / dt).round().long().clamp(1, kmax - 2)  # capture step: index -1 - k
        w = (self._p_hist[rows, -k] - self._p_hist[rows, -k - 2]) / (2.0 * dt)
        if rot is not None:
            w = (rot.transpose(-1, -2) @ w[..., None])[..., 0]
        kb = ((age + 0.5 * TAU_STEP) / dt).round().long().clamp(0, kmax - 1)
        v_raw = d[:, 6:9] + w + self._b_hist[rows, -1 - kb]
        valid = (d[:, 9] > 0.5) & ~self._v_fresh & ~self.held
        a = 1.0 - math.exp(-dt / max(c.vel_tau, 1e-6))
        self.v_drone = torch.where(self._v_fresh[:, None], torch.zeros_like(self.v_drone), self.v_drone)
        self.v_drone = torch.where(valid[:, None], self.v_drone + a * (v_raw - self.v_drone), self.v_drone)
        self._v_fresh[:] = False
        lag = float(term.p.get("drone_tau", 0.15)) - 0.5 * dt if term.p.get("drone_model", "hold") == "hold" else 0.0
        taus = torch.arange(raw.shape[1], device=self.dev, dtype=torch.float32) * TAU_STEP
        g = c.vel_decay * (1.0 - torch.exp(-(taus[None] + (age + lag)[:, None]) / c.vel_decay))  # (N, J)
        shift = self.v_drone[:, None] * g[..., None]
        self.s_held = torch.where(self.held[:, None], self.s_held, shift[:, 0])
        return torch.where(self.held[:, None, None], self.s_held[:, None].expand_as(shift), shift)

    def _offset(self) -> torch.Tensor:
        """Approach offset added to the grasp point: ``below`` until the TCP may go up, then shrinking to zero over
        ``rise_time`` (a step of the reference made the plan rise at full speed and overshoot into the propellers)."""
        step = self.dt / max(self.cfg.rise_time, 1e-6)
        self.rise = torch.where(self.up, (self.rise + step).clamp(max=1.0), torch.zeros_like(self.rise))
        return self._below[None] * (1.0 - self.rise)[:, None] + self._aim()

    def _offset_plan(self, h: int) -> torch.Tensor:
        """Offsets (N, h, 3) at the plan steps 1..h: the rise goes on along the plan once started."""
        self._offset()
        step = self.dt / max(self.cfg.rise_time, 1e-6)
        k = torch.arange(1, h + 1, device=self.dev, dtype=torch.float32)
        r = torch.where(self.up[:, None], (self.rise[:, None] + k[None] * step).clamp(max=1.0), 0.0)
        return self._below[None, None] * (1.0 - r)[..., None] + self._aim()[:, None]

    def _aim(self) -> torch.Tensor:
        """Final TCP target relative to the grasp point, (1, 3) or (N, 3), base frame."""
        return self._dz[None]

    def _update_up(self, e_now: torch.Tensor):
        c = self.cfg
        dz = e_now[:, 2] - c.below  # TCP height error to the pre-grasp point (e^B z = below there)
        go = (e_now[:, :2].norm(dim=-1) < c.r_xy) & (dz.abs() < c.r_z) & self._yaw_ok()
        self.up |= go
        # back down if the drone moved away sideways before the close
        self.up &= self.close | (e_now[:, :2].norm(dim=-1) < 3.0 * c.r_xy)

    def _yaw_ok(self) -> torch.Tensor:
        """Fingers across the waist within ``yaw_tol`` (always true without the arm's yaw rule layer)."""
        if not self.arm.cfg.yaw_follow:
            return torch.ones(self.n, dtype=torch.bool, device=self.dev)
        return self.arm.yaw_error().abs() < self.cfg.yaw_tol

    def _rate(self, err: torch.Tensor) -> torch.Tensor:
        """Relative speed from the method's own error (the estimate's rate holds its last value during a loss)."""
        raw = torch.where(self.fresh[:, None], torch.zeros_like(err), (err - self.prev_err) / self.dt)
        self.rate = torch.where(self.fresh[:, None], raw, self.rate + 0.3 * (raw - self.rate))
        self.prev_err = err.clone()
        self.fresh[:] = False
        return self.rate

    def _r2(self, e_arrive: torch.Tensor, v_arrive: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        ok = self.up & (e_arrive.norm(dim=-1) <= c.r_c) & (v_arrive.norm(dim=-1) <= c.v_max) & self._yaw_ok()
        self.r2_count = torch.where(ok, self.r2_count + 1, torch.zeros_like(self.r2_count))
        return self.r2_count >= c.k_steps

    def _actions(self, u: torch.Tensor) -> torch.Tensor:
        a = (u / self.max_step).clamp(-1.0, 1.0)
        g = torch.where(self.close, self.close_low, 1.0)[:, None]
        return torch.cat([a, g], dim=-1)

    def reset(self, dones: torch.Tensor | None = None):
        ids = slice(None) if dones is None else dones.bool()
        self.up[ids] = False
        self.rise[ids] = 0.0
        self.close[ids] = False
        self.r2_count[ids] = 0
        self.fresh[ids] = True
        self.held[ids] = False
        self._v_fresh[ids] = True

    def __call__(self, obs=None) -> torch.Tensor:
        raise NotImplementedError


class PidBaseline(_Baseline):
    """(1) Reactive PID on the current estimate e^B, close by R2 with the TCP held. No base input: during a marker
    loss the drone point is held in the base frame (last e^B + the TCP then) and the TCP's own motion taken off, so a
    frozen error is not integrated."""

    name = "pid"

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        self.integral = torch.zeros(self.n, 3, device=self.dev)
        self.p_hold = torch.zeros(self.n, 3, device=self.dev)
        self.seen = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.tcp_hist = torch.zeros(self.n, 8, 3, device=self.dev)  # TCP of the last steps, newest last

    def reset(self, dones=None):
        super().reset(dones)
        ids = slice(None) if dones is None else dones.bool()
        self.integral[ids] = 0.0
        self.seen[ids] = False

    def __call__(self, obs=None) -> torch.Tensor:
        c = self.cfg
        d = self._drone()
        tcp, _ = self.arm.tcp_pose_b()
        # only fresh detections of this episode (the estimate can still hold the last episode's value on its first
        # step); frozen once the fingers stopped (see _future)
        # e^B was taken ``age`` ago: add the TCP of that moment (the TCP of now is off by its motion in the delay,
        # up to 3.6 cm at full speed)
        self.tcp_hist = torch.cat([self.tcp_hist[:, 1:], tcp[:, None]], dim=1)
        self.tcp_hist = torch.where(self.fresh[:, None, None], tcp[:, None].expand_as(self.tcp_hist), self.tcp_hist)
        k = (d[:, 10] / self.dt).round().long().clamp(0, self.tcp_hist.shape[1] - 1)
        tcp_cap = self.tcp_hist[torch.arange(self.n, device=self.dev), -1 - k]
        valid = (d[:, 9] > 0.5) & ~self.fresh & ~self.held
        self.p_hold = torch.where(self.fresh[:, None], tcp, self.p_hold)
        self.p_hold = torch.where(valid[:, None], tcp_cap + d[:, :3], self.p_hold)
        self.seen |= valid
        e_b = self.p_hold - tcp
        rate = self._rate(e_b)
        self._update_up(e_b)
        self.up &= self.seen
        err = e_b + self._offset()
        self.integral = (self.integral + err * self.dt).clamp(-c.i_limit, c.i_limit)
        v = torch.where(self.seen[:, None], c.kp * err + c.ki * self.integral + c.kd * rate, 0.0)
        grid, _ = self._future()
        at = _interp_grid(grid, torch.tensor([c.t_c - 0.05, c.t_c + 0.05], device=self.dev))
        v_at = (at[:, 1] - at[:, 0]) / 0.1  # grasp point's speed in the base frame when the fingers arrive
        self.close |= self._r2(v_at / c.kp, v_at)
        return self._actions(v * self.dt)


class MpcBaseline(_Baseline):
    """(3) Predictive MPC on the slot's future (Woolfrey 2021 style), close by R2 with the plan's TCP at t_c."""

    name = "mpc"

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        c = self.cfg
        # the plan covers the fingers' arrival, so R2 reads the plan's TCP there (receding horizon: only u(0) is used)
        self.n_tc = int(round(c.t_c / self.dt))
        self.h = max(int(round(c.horizon / self.dt)), self.n_tc + 2)
        self.taus = torch.arange(1, self.h + 1, device=self.dev) * self.dt
        w_u, w_du = c.w_u * self.max_step**2, c.w_du * self.max_step**2
        g, gain = _plan_matrices(self.alpha, self.h, torch.ones(self.h), w_u, w_du)
        self.g, self.gain = g.to(self.dev), gain.to(self.dev)
        self.decay = (1.0 - self.alpha) ** torch.arange(1, self.h + 1, device=self.dev, dtype=torch.float32)

    def _free(self, q0: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
        """TCP (N, H, 3) with no further increments: the target stays, the TCP closes the lag."""
        return q0[:, None] + self.decay[None, :, None] * (p0 - q0)[:, None]

    def __call__(self, obs=None) -> torch.Tensor:
        tcp, _ = self.arm.tcp_pose_b()
        q0 = self.arm.pos_target
        grid, _ = self._future()
        self._update_up(grid[:, 0])
        ref = tcp[:, None] + _interp_grid(grid, self.taus) + self._offset_plan(self.h)  # (N, H, 3)
        free = self._free(q0, tcp)
        u = torch.einsum("hk,nkc->nhc", self.gain, ref - free)  # (N, H, 3)
        err = ref - (free + torch.einsum("hk,nkc->nhc", self.g, u))  # plan error at steps 1..H
        a = self.n_tc - 1
        self.close |= self._r2(err[:, a], (err[:, a + 1] - err[:, a - 1]) / (2.0 * self.dt))
        return self._actions(u[:, 0].clamp(-self.max_step, self.max_step))


class GraspMpcBaseline(MpcBaseline):
    """(3+) Grasp-aware MPC: the capture time is a decision variable, the MPC decides the close."""

    name = "mpc_grasp"

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        c = self.cfg
        self.n_w = int(round(c.window / self.dt))
        self.stars = list(range(0, int(round(c.t_star_max / self.dt)) + 1))
        self.hp = self.stars[-1] + self.n_tc + self.n_w + 1  # plan to the end of the latest window
        self.taus_p = torch.arange(1, self.hp + 1, device=self.dev) * self.dt
        self.decay_p = (1.0 - self.alpha) ** torch.arange(1, self.hp + 1, device=self.dev, dtype=torch.float32)
        gains, gs = [], None
        for s in self.stars:
            w = torch.ones(self.hp)
            w[s + self.n_tc - self.n_w - 1 : s + self.n_tc + self.n_w] = c.window_weight
            gs, gain = _plan_matrices(self.alpha, self.hp, w, c.w_u * self.max_step**2, c.w_du * self.max_step**2)
            gains.append(gain)
        self.gains = torch.stack(gains).to(self.dev)  # (S, H, H)
        self.gp = gs.to(self.dev)

    def __call__(self, obs=None) -> torch.Tensor:
        grid, best, worst, u = self._plan()
        self.close |= self._close_now(grid, best, worst)
        u_best = u[best, torch.arange(self.n, device=self.dev)]  # (N, Hp, 3)
        return self._actions(u_best[:, 0].clamp(-self.max_step, self.max_step))

    def _close_now(self, grid: torch.Tensor, best: torch.Tensor, worst: torch.Tensor) -> torch.Tensor:
        return (best == 0) & (worst[0] <= self.cfg.r_c) & self.up & self._yaw_ok()

    def _plan(self):
        """Plans for every capture time: the slot's grid, the best capture time per env (kept at 0 after the
        close), the worst error in each window (S, N), and the increments (S, N, Hp, 3)."""
        c = self.cfg
        tcp, _ = self.arm.tcp_pose_b()
        q0 = self.arm.pos_target
        grid, _ = self._future()
        self._update_up(grid[:, 0])
        ref = tcp[:, None] + _interp_grid(grid, self.taus_p) + self._offset_plan(self.hp)  # (N, Hp, 3)
        free = q0[:, None] + self.decay_p[None, :, None] * (tcp - q0)[:, None]
        u = torch.einsum("shk,nkc->snhc", self.gains, ref - free)  # (S, N, Hp, 3)
        plan = free[None] + torch.einsum("hk,snkc->snhc", self.gp, u)  # TCP at steps 1..Hp
        err = ref[None] - plan  # (S, N, Hp, 3)
        cost, worst = [], []
        for i, s in enumerate(self.stars):
            a = s + self.n_tc - 1  # arrival step index (steps start at 1)
            e_arr = err[i, :, a]
            v_arr = (err[i, :, a + 1] - err[i, :, a - 1]) / (2.0 * self.dt)
            win = err[i, :, a - self.n_w : a + self.n_w + 1].norm(dim=-1).amax(-1)
            cost.append(e_arr.pow(2).sum(-1) + c.w_v * v_arr.pow(2).sum(-1) + win.pow(2))
            worst.append(win)
        cost, worst = torch.stack(cost), torch.stack(worst)  # (S, N)
        best = torch.where(self.close, 0, cost.argmin(0))  # after the close: keep the window that starts now
        return grid, best, worst, u


class GraspMpcExplore(GraspMpcBaseline):
    """(3+) that explores, for the grasp quality data of M (``quality.py``): per episode a random aim offset (the
    final TCP target moves off the grasp point by up to ``AIM_XY`` horizontally and ``AIM_Z`` vertically, a stand-in
    for the other points of the waist and for aiming errors) and a random close rule: half of the episodes close by
    the (3+) rule with a random ``r_c``, the other half at a random moment once up and within a random distance (a
    hazard per step), so the data holds good and bad moments to close. Not a comparison method."""

    name = "mpc_grasp_explore"
    AIM_XY = 0.008
    AIM_Z = (-0.020, 0.010)
    R_C = (0.004, 0.030)
    HAZARD = (0.03, 0.30)
    NEAR = (0.010, 0.060)

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        n, dev = self.n, self.dev
        self.aim = torch.zeros(n, 3, device=dev)
        self.rand_mode = torch.zeros(n, dtype=torch.bool, device=dev)
        self.r_c_env = torch.zeros(n, device=dev)
        self.hazard = torch.zeros(n, device=dev)
        self.near = torch.zeros(n, device=dev)
        self._draw(torch.ones(n, dtype=torch.bool, device=dev))

    def _draw(self, m: torch.Tensor):
        k, dev = int(m.sum()), self.dev
        if k == 0:
            return
        u = lambda lo_hi: lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(k, device=dev)  # noqa: E731
        r = self.AIM_XY * torch.rand(k, device=dev).sqrt()
        a = 2.0 * torch.pi * torch.rand(k, device=dev)
        self.aim[m] = torch.stack([r * torch.cos(a), r * torch.sin(a), u(self.AIM_Z)], dim=-1) + self._dz
        self.rand_mode[m] = torch.rand(k, device=dev) < 0.5
        self.r_c_env[m] = u(self.R_C)
        self.hazard[m] = u(self.HAZARD)
        self.near[m] = u(self.NEAR)

    def reset(self, dones=None):
        super().reset(dones)
        m = torch.ones(self.n, dtype=torch.bool, device=self.dev) if dones is None else dones.bool()
        self._draw(m)

    def _aim(self) -> torch.Tensor:
        return self.aim

    def _close_now(self, grid, best, worst):
        ok = self.up & self._yaw_ok()
        rule = (best == 0) & (worst[0] <= self.r_c_env)
        e_now = (grid[:, 0] + self.aim).norm(dim=-1)
        rand = (e_now < self.near) & (torch.rand(self.n, device=self.dev) < self.hazard)
        return ok & torch.where(self.rand_mode, rand, rule)


class GraspMpcQ(GraspMpcBaseline):
    """(3+) motion with the close decided by the grasp quality network Q (M, ``quality.py``): close once up, across
    the waist, and ``Q > q_thresh`` for the candidate the MPC aims at. Checks whether Q carries a timing signal
    beyond the (3+) rule (same motion, only the close differs)."""

    name = "mpc_grasp_q"

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        from .quality import CloseFeatures, load_quality

        if not self.cfg.q_path:
            raise ValueError("mpc_grasp_q needs q_path=<Q checkpoint>")
        self.q = load_quality(self.cfg.q_path, self.dev)
        self.feats = CloseFeatures(env)
        self.q_now = torch.zeros(self.n, device=self.dev)

    def reset(self, dones=None):
        super().reset(dones)
        self.feats.reset(dones)

    def __call__(self, obs=None) -> torch.Tensor:
        self.feats.update()
        return super().__call__(obs)

    def _close_now(self, grid, best, worst):
        self.q_now = self.q.prob(self.feats(self._aim().expand(self.n, 3)))
        return self.up & self._yaw_ok() & (self.q_now > self.cfg.q_thresh)


class ResidualPlanner(GraspMpcBaseline):
    """The (3+) inside (3R) (``mdp/residual_mpc.py``): plans to the grasp point plus the policy's residual; the
    close state comes from the gripper (the policy closes). The MPC's own close rule is evaluated each step
    (:attr:`rule_close`); the first (3R) run ignored it, the ``-Rule`` task uses it as the close prior."""

    name = "mpc_grasp_residual"

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        self.res = torch.zeros(self.n, 3, device=self.dev)
        self.rule_close = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

    def _aim(self) -> torch.Tensor:
        return self._dz[None] + self.res

    def plan_increment(self, res: torch.Tensor, closing: torch.Tensor) -> torch.Tensor:
        """The (3+) increment to the grasp point plus ``res``; also sets :attr:`rule_close`, what the (3+) close rule
        would decide now (used as the prior of the close residual, ``mdp.ResidualGripperAction``)."""
        self.res = res
        self.close = closing.clone()
        grid, best, worst, u = self._plan()
        self.rule_close = self._close_now(grid, best, worst)
        u_best = u[best, torch.arange(self.n, device=self.dev)]
        return u_best[:, 0].clamp(-self.max_step, self.max_step)


TUNED_MPC_GRASP = dict(
    below=0.1011,
    r_xy=0.0152,
    r_z=0.0212,
    rise_time=0.535,
    r_c=0.0098,
    k_steps=2,
    v_max=0.0789,
    horizon=0.614,
    w_u=0.00625,
    w_du=0.0261,
    window_weight=9.66,
    window=0.476,
    w_v=0.0386,
    t_star_max=0.531,
)
"""(3+) values chosen by ``scripts/tune_baselines.py`` on ``-Stab-Yaw`` (trial 4 of 41, 41.8 % over the 13 training
cells at 64 per cell, seed 1; option (a) off)."""

TUNED_MPC_GRASP_A9 = dict(
    below=0.108642,
    r_xy=0.00837394,
    r_z=0.0425034,
    rise_time=0.578901,
    r_c=0.0117028,
    k_steps=5,
    v_max=0.0999302,
    horizon=0.743162,
    w_u=0.00630194,
    w_du=0.0878958,
    window_weight=29.1033,
    window=0.290636,
    w_v=0.143099,
    t_star_max=0.389706,
)
"""(3+) values chosen by ``scripts/tune_baselines.py --arm_extra joint_acc_limit=9.0`` (joint limits 1.5 rad/s, 9
rad/s^2; same budget; option (a) on). Confirm (seed 2, full grid, 256 per cell): 40.5 % over the seen cells."""

TUNED_MPC_GRASP_A9_RV = dict(
    below=0.117658,
    r_xy=0.00843705,
    r_z=0.0371636,
    rise_time=0.48427,
    r_c=0.0109474,
    k_steps=3,
    v_max=0.0345469,
    horizon=0.944993,
    w_u=0.0316548,
    w_du=0.0104035,
    window_weight=14.4013,
    window=0.465034,
    w_v=0.224867,
    t_star_max=0.750507,
)
"""(3+) values re-tuned under the realistic marker view (``drone_estimate(realistic="all")``, 1.5/9, L2 IMU; same
budget and sample as :data:`TUNED_MPC_GRASP_A9`, ``outputs/tune_baselines/mpc_grasp_stab-yaw_a9_imu_rv``: trial 11
of 41, option (a) off). Confirm (seed 2, full grid, 256 per cell, realistic view): 30.9 % over the seen cells."""

BASELINES = {b.name: b for b in (PidBaseline, MpcBaseline, GraspMpcBaseline, GraspMpcExplore, GraspMpcQ)}
