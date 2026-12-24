# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 base motion generator: a sum of sines per axis with the frequency band and amplitude of a curriculum level.

The v1 generator (``assets/stewart.py`` ``SineMotion``) runs at 0.03-0.19 Hz; the v2 design moves the platform at
0.2-1.5 Hz in training (curriculum levels, ``curriculum.py``) and up to 2 Hz in evaluation, so v2 draws its own
frequencies. Per env and axis ``k``: ``ramp(t) * sum_j a_kj sin(2 pi f_kj t + phi_kj)`` with ``f_kj ~ U(band)``,
``phi_kj ~ U(0, 2 pi)``, ``a_kj = s_k A_k w_kj`` (``s_k ~ U(0.5, 1)``, weights ``w`` drawn and normalized to sum 1,
so the peak stays within ``A_k``). The ramp (v1's quintic) fades the motion in from rest after each reset; the
random phases put every episode at a different point of the motion. The ramp is per env (``reset(...,
ramp_in=False)`` or ``ramp_time <= 0`` turn it off): without it the motion runs at full amplitude from ``t = 0`` and
is defined for ``t < 0`` too (the warm start of ``StewartV2Motion`` and the predictor's history before the episode).
"""

from __future__ import annotations

import math

import torch

from drone_grasp_rl.assets import stewart as st

from .curriculum import BASE_AMPLITUDE, BASE_BAND_HZ, BASE_SINES

MAX_SINES = max(BASE_SINES)


class LevelSineMotion:
    """Top-plate pose command (N, 6) = x, y, z [m], roll, pitch, yaw [rad] per curriculum level (module docstring)."""

    def __init__(self, num_envs: int, device, ramp_time: float = 1.0):
        self.n, self.device, self.ramp_time = num_envs, device, ramp_time
        self._amp = torch.tensor(BASE_AMPLITUDE, device=device)  # (L, 6)
        self._band = torch.tensor(BASE_BAND_HZ, device=device)  # (L, 2)
        self._sines = torch.tensor(BASE_SINES, device=device)  # (L,)
        self.a = torch.zeros(num_envs, 6, MAX_SINES, device=device)
        self.w = torch.zeros(num_envs, 6, MAX_SINES, device=device)  # angular frequency [rad/s]
        self.phase = torch.zeros(num_envs, 6, MAX_SINES, device=device)
        self.level = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ramp_in = torch.ones(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor, level: torch.Tensor, ramp_in: bool = True):
        """Draw new sines for ``env_ids`` at ``level`` (long, same length); ``ramp_in``: fade in from rest."""
        num = env_ids.numel()
        if num == 0:
            return
        self.ramp_in[env_ids] = ramp_in
        dev = self.device
        band = self._band[level]  # (num, 2)
        width = (band[:, 1] - band[:, 0])[:, None, None]
        f = band[:, None, None, 0] + torch.rand(num, 6, MAX_SINES, device=dev) * width
        used = torch.arange(MAX_SINES, device=dev) < self._sines[level][:, None]  # (num, MAX_SINES)
        weights = torch.rand(num, 6, MAX_SINES, device=dev) * used[:, None, :]
        weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-9)
        scale = 0.5 + 0.5 * torch.rand(num, 6, 1, device=dev)
        self.a[env_ids] = self._amp[level][:, :, None] * scale * weights
        self.w[env_ids] = 2.0 * math.pi * f
        self.phase[env_ids] = 2.0 * math.pi * torch.rand(num, 6, MAX_SINES, device=dev)
        self.level[env_ids] = level

    def _ramp(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ramp_time <= 0.0:
            return torch.ones_like(t), torch.zeros_like(t)
        u = (t / self.ramp_time).clamp(0.0, 1.0)
        r = st.ramp(t, self.ramp_time)
        dr = torch.where(t < self.ramp_time, 30.0 * u**2 * (1.0 - u) ** 2 / self.ramp_time, torch.zeros_like(t))
        return torch.where(self.ramp_in, r, 1.0), torch.where(self.ramp_in, dr, 0.0)

    def pose(self, t: torch.Tensor) -> torch.Tensor:
        """Pose command (N, 6) at time ``t`` (N,) [s] since the reset."""
        r, _ = self._ramp(t)
        s = (self.a * torch.sin(self.w * t[:, None, None] + self.phase)).sum(-1)
        return r[:, None] * s

    def velocity(self, t: torch.Tensor) -> torch.Tensor:
        """Time derivative of :meth:`pose` (analytic)."""
        r, dr = self._ramp(t)
        arg = self.w * t[:, None, None] + self.phase
        s = (self.a * torch.sin(arg)).sum(-1)
        ds = (self.a * self.w * torch.cos(arg)).sum(-1)
        return dr[:, None] * s + r[:, None] * ds

    def peak(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Upper bounds of each env's position and acceleration per axis (N, 6): sum of a and a w^2 (no ramp)."""
        return self.a.sum(-1), (self.a * self.w**2).sum(-1)
