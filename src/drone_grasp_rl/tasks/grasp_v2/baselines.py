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
``p(k+1) = p(k) + alpha (q(k+1) - p(k))``, ``q(k+1) = q(k) + u(k)``; ``alpha`` from the step lag of ``check_v2_task``
(28 mm behind a target moving 15 mm per step: alpha = 15 / (15 + 28) = 0.35). Per axis the plan is linear in the
increments, so the unconstrained least-squares plan is one fixed matrix for all envs; the first increment is clipped
as the action term clips it.

Close rules:

- R2 (design: ``||e(t + t_c)|| <= r_c`` for ``k`` steps and ``||de/dt|| <= v_max``): the predicted error when the
  fingers arrive, ``t_c`` after the command (the fingers reach the waist grip angle about 1.1 s after the command at
  the profile speed). (1) has no plan, so its TCP is taken as held in the base frame (e(t_c) of the slot); (3) uses
  its plan's TCP at ``t_c``.
- (3+): for each candidate capture time ``t*`` within the horizon the plan is re-solved with the closing window
  ``[t*, t* + t_c]`` weighted up; the cost is the error at arrival, the relative speed at arrival and the largest
  error in the window (constraint ``<= r_c``); close when the best ``t*`` is now and its window meets the constraint.

Status: first version, not tuned. Desktop grid (32 per cell, warm start): (1) 22 % on a still base and 0 % moving,
(3) 3 % still, (3+) 9 % mean over the seen moving cells; most episodes end in drone collisions and propeller strikes
on the way up, so the approach path comes next, then the tuning budget (gate 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .mdp.sensors import _sensor_term

TAU_STEP = 0.1  # predictor e(tau) grid [s] (mdp.predicted_future default)


@dataclass
class BaselineCfg:
    """Parameters shared by the baselines; the tuning grid of ``scripts/tune_baselines.py`` overrides them."""

    below: float = 0.08  # pre-grasp point under the grasp point [m]
    r_xy: float = 0.012  # horizontal distance to go up [m]
    r_z: float = 0.03  # vertical distance to the pre-grasp point to go up [m]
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
    alpha: float = 0.35
    horizon: float = 0.5  # (3) plan length [s]
    w_u: float = 0.02  # increment weight (per max_step^2)
    w_du: float = 0.05  # increment change weight
    # (3+)
    window_weight: float = 10.0
    w_v: float = 0.1  # relative speed at arrival [s^2]
    t_star_max: float = 0.4  # latest capture time considered [s]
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
        self.up = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.close = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.r2_count = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self._below = torch.tensor([0.0, 0.0, -self.cfg.below], device=self.dev)
        self.prev_err = torch.zeros(self.n, 3, device=self.dev)
        self.rate = torch.zeros(self.n, 3, device=self.dev)  # low-passed rate of the method's error [m/s]
        self.fresh = torch.ones(self.n, dtype=torch.bool, device=self.dev)

    # -- inputs --
    def _drone(self):
        return _sensor_term(self.env, "drone").out  # e^B 0:3, e^T 3:6, rate 6:9, valid 9, age 10

    def _future(self) -> tuple[torch.Tensor, torch.Tensor]:
        """e(tau) grid (N, 16, 3) relative to the TCP now, with the slot's flag; before the slot holds a drone point
        the held estimate e^B stands in for every tau."""
        fut = _sensor_term(self.env, "future").out
        j = int(round(1.5 / TAU_STEP)) + 1
        grid = fut[:, : 3 * j].view(self.n, j, 3)
        has = fut[:, -1] > 0.5
        e_b = self._drone()[:, :3]
        grid = torch.where(has[:, None, None], grid, e_b[:, None].expand_as(grid))
        return grid, has

    def _offset(self) -> torch.Tensor:
        """Approach offset added to the grasp point: ``below`` until the TCP may go up."""
        return torch.where(self.up[:, None], torch.zeros_like(self._below), self._below.expand(self.n, 3))

    def _update_up(self, e_now: torch.Tensor):
        c = self.cfg
        dz = e_now[:, 2] - c.below  # TCP height error to the pre-grasp point (e^B z = below there)
        go = (e_now[:, :2].norm(dim=-1) < c.r_xy) & (dz.abs() < c.r_z)
        self.up |= go
        # back down if the drone moved away sideways before the close
        self.up &= self.close | (e_now[:, :2].norm(dim=-1) < 3.0 * c.r_xy)

    def _rate(self, err: torch.Tensor) -> torch.Tensor:
        """Relative speed from the method's own error (the estimate's rate holds its last value during a loss)."""
        raw = torch.where(self.fresh[:, None], torch.zeros_like(err), (err - self.prev_err) / self.dt)
        self.rate = torch.where(self.fresh[:, None], raw, self.rate + 0.3 * (raw - self.rate))
        self.prev_err = err.clone()
        self.fresh[:] = False
        return self.rate

    def _r2(self, e_arrive: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        ok = self.up & (e_arrive.norm(dim=-1) <= c.r_c) & (rate.norm(dim=-1) <= c.v_max)
        self.r2_count = torch.where(ok, self.r2_count + 1, torch.zeros_like(self.r2_count))
        return self.r2_count >= c.k_steps

    def _actions(self, u: torch.Tensor) -> torch.Tensor:
        a = (u / self.max_step).clamp(-1.0, 1.0)
        g = torch.where(self.close, self.close_low, 1.0)[:, None]
        return torch.cat([a, g], dim=-1)

    def reset(self, dones: torch.Tensor | None = None):
        ids = slice(None) if dones is None else dones.bool()
        self.up[ids] = False
        self.close[ids] = False
        self.r2_count[ids] = 0
        self.fresh[ids] = True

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

    def reset(self, dones=None):
        super().reset(dones)
        ids = slice(None) if dones is None else dones.bool()
        self.integral[ids] = 0.0

    def __call__(self, obs=None) -> torch.Tensor:
        c = self.cfg
        d = self._drone()
        tcp, _ = self.arm.tcp_pose_b()
        valid = (d[:, 9] > 0.5) | self.fresh
        self.p_hold = torch.where(valid[:, None], tcp + d[:, :3], self.p_hold)
        e_b = self.p_hold - tcp
        rate = self._rate(e_b)
        self._update_up(e_b)
        err = e_b + self._offset()
        self.integral = (self.integral + err * self.dt).clamp(-c.i_limit, c.i_limit)
        v = c.kp * err + c.ki * self.integral + c.kd * rate
        grid, _ = self._future()
        e_arrive = _interp_grid(grid, torch.tensor([c.t_c], device=self.dev))[:, 0]
        self.close |= self._r2(e_arrive, rate)
        return self._actions(v * self.dt)


class MpcBaseline(_Baseline):
    """(3) Predictive MPC on the slot's future (Woolfrey 2021 style), close by R2 with the plan's TCP at t_c."""

    name = "mpc"

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        c = self.cfg
        self.h = max(2, int(round(c.horizon / self.dt)))
        self.h_r2 = int(math.ceil(c.t_c / self.dt))
        h_all = max(self.h, self.h_r2)
        self.taus = torch.arange(1, h_all + 1, device=self.dev) * self.dt
        w = torch.ones(self.h)
        g, gain = _plan_matrices(c.alpha, self.h, w, c.w_u * self.max_step**2, c.w_du * self.max_step**2)
        self.g, self.gain = g.to(self.dev), gain.to(self.dev)
        self.decay = (1.0 - c.alpha) ** torch.arange(1, h_all + 1, device=self.dev, dtype=torch.float32)

    def _free(self, q0: torch.Tensor, p0: torch.Tensor, h: int) -> torch.Tensor:
        """TCP (N, h, 3) with no further increments: the target stays, the TCP closes the lag."""
        return q0[:, None] + self.decay[None, :h, None] * (p0 - q0)[:, None]

    def __call__(self, obs=None) -> torch.Tensor:
        tcp, _ = self.arm.tcp_pose_b()
        q0 = self.arm.pos_target
        grid, _ = self._future()
        self._update_up(grid[:, 0])
        ref = tcp[:, None] + _interp_grid(grid, self.taus) + self._offset()[:, None]  # (N, H_all, 3)
        free = self._free(q0, tcp, ref.shape[1])
        u = torch.einsum("hk,nkc->nhc", self.gain, ref[:, : self.h] - free[:, : self.h])  # (N, H, 3)
        u0 = u[:, 0].clamp(-self.max_step, self.max_step)
        # R2: the plan's TCP at t_c (plan increments, then the target holds) against the grasp point at t_c
        q_end = q0 + u.sum(1)
        p_h = free[:, self.h - 1] + torch.einsum("k,nkc->nc", self.g[-1], u)
        n_after = self.h_r2 - self.h
        p_tc = p_h if n_after <= 0 else q_end + (1.0 - self.cfg.alpha) ** n_after * (p_h - q_end)
        g_tc = tcp + _interp_grid(grid, torch.tensor([self.cfg.t_c], device=self.dev))[:, 0]
        self.close |= self._r2(g_tc - p_tc, self._rate(grid[:, 0]))
        return self._actions(u0)


class GraspMpcBaseline(MpcBaseline):
    """(3+) Grasp-aware MPC: the capture time is a decision variable, the MPC decides the close."""

    name = "mpc_grasp"

    def __init__(self, env, cfg: BaselineCfg | None = None, **kw):
        super().__init__(env, cfg, **kw)
        c = self.cfg
        self.n_tc = int(round(c.t_c / self.dt))
        self.stars = list(range(0, int(round(c.t_star_max / self.dt)) + 1))
        self.hp = self.stars[-1] + self.n_tc + 1  # plan to the end of the latest window
        self.taus_p = torch.arange(1, self.hp + 1, device=self.dev) * self.dt
        self.decay_p = (1.0 - c.alpha) ** torch.arange(1, self.hp + 1, device=self.dev, dtype=torch.float32)
        gains, gs = [], None
        for s in self.stars:
            w = torch.ones(self.hp)
            w[s : s + self.n_tc + 1] = c.window_weight
            gs, gain = _plan_matrices(c.alpha, self.hp, w, c.w_u * self.max_step**2, c.w_du * self.max_step**2)
            gains.append(gain)
        self.gains = torch.stack(gains).to(self.dev)  # (S, H, H)
        self.gp = gs.to(self.dev)

    def __call__(self, obs=None) -> torch.Tensor:
        c = self.cfg
        tcp, _ = self.arm.tcp_pose_b()
        q0 = self.arm.pos_target
        grid, _ = self._future()
        self._update_up(grid[:, 0])
        ref = tcp[:, None] + _interp_grid(grid, self.taus_p) + self._offset()[:, None]  # (N, Hp, 3)
        free = q0[:, None] + self.decay_p[None, :, None] * (tcp - q0)[:, None]
        u = torch.einsum("shk,nkc->snhc", self.gains, ref - free)  # (S, N, Hp, 3)
        plan = free[None] + torch.einsum("hk,snkc->snhc", self.gp, u)  # TCP at steps 1..Hp
        err = ref[None] - plan  # (S, N, Hp, 3)
        cost, worst = [], []
        for i, s in enumerate(self.stars):
            a = s + self.n_tc - 1  # arrival step index (steps start at 1)
            e_arr = err[i, :, a]
            v_arr = (err[i, :, a] - err[i, :, a - 1]) / self.dt
            win = err[i, :, max(s - 1, 0) : a + 1].norm(dim=-1).amax(-1)
            cost.append(e_arr.pow(2).sum(-1) + c.w_v * v_arr.pow(2).sum(-1) + win.pow(2))
            worst.append(win)
        cost, worst = torch.stack(cost), torch.stack(worst)  # (S, N)
        best = torch.where(self.close, 0, cost.argmin(0))  # after the close: keep the window that starts now
        now = (best == 0) & (worst[0] <= c.r_c) & self.up
        self.close |= now
        u_best = u[best, torch.arange(self.n, device=self.dev)]  # (N, Hp, 3)
        return self._actions(u_best[:, 0].clamp(-self.max_step, self.max_step))


BASELINES = {b.name: b for b in (PidBaseline, MpcBaseline, GraspMpcBaseline)}
