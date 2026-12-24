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

C4 adds (``curriculum.BASE_REPLAY_PROB``, ``BASE_SHOCKS``):

- recorded replay: with that probability per episode the roll / pitch / yaw channels replay a window of a real ship's
  motion (``stewart.POHANG00_REPLAY``, the Pohang canal data of the user's lab, train split: 4 of every 5 one-minute
  blocks; the test split is for the evaluation's unseen motion), each axis scaled so the window's peak over the
  episode is ``s_k A_k`` (the waveform and its irregularity are the recording's, the size the level's); the
  translations keep the sines;
- base shocks: 0 .. ``BASE_SHOCKS`` raised-cosine pulses per episode at random times (0.5-6 s), 0.15-0.4 s long, on
  all axes with random signs (heave 2-4 cm, roll and pitch 1-3 deg, surge and sway 1 cm, yaw 1 deg: placeholders like
  a wave slam until a recording exists), added to the motion.

Evaluation only (:meth:`LevelSineMotion.set_narrowband`, :meth:`set_replay`): a narrowband random motion (12 sines in
+-15 % of a centre frequency, Rayleigh amplitudes, random phases: the beating of a sea state) and the replay's test
split, both scaled per env and axis to the same peak over the episode as the grid's sine cell.
"""

from __future__ import annotations

import math

import torch

from drone_grasp_rl.assets import stewart as st

from .curriculum import BASE_AMPLITUDE, BASE_BAND_HZ, BASE_REPLAY_PROB, BASE_SHOCKS, BASE_SINES

NB_SINES = 12
"""Sines of the evaluation's narrowband motion."""
MAX_SINES = max(max(BASE_SINES), NB_SINES)
MAX_SHOCKS = max(BASE_SHOCKS)
_DEG = math.pi / 180.0
SHOCK_AMP = ((0.005, 0.01), (0.005, 0.01), (0.02, 0.04), (1 * _DEG, 3 * _DEG), (1 * _DEG, 3 * _DEG), (0.5 * _DEG, _DEG))
"""Range of a shock's peak per axis x, y, z [m], roll, pitch, yaw [rad] (placeholders, module docstring)."""
SHOCK_DURATION = (0.15, 0.4)
SHOCK_WINDOW = (0.5, 6.0)
PEAK_HORIZON = 10.0
"""[s] the episode length over which a replay window or a narrowband motion is scaled to its peak."""
REPLAY_SMOOTH = 0.2
"""[s] moving-average length that takes the sensor noise off the recording (applied twice)."""
REPLAY_HISTORY = 8.0
"""[s] of recording kept before a replay window's start (the predictor's history before the episode)."""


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
        self._replay_prob = torch.tensor(BASE_REPLAY_PROB, device=device)
        self._shocks = torch.tensor(BASE_SHOCKS, device=device)
        # replay: roll / pitch / yaw channels from the recording (loaded on first use)
        self.replay_on = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.rp_start = torch.zeros(num_envs, device=device)  # sample index of t = 0
        self.rp_scale = torch.zeros(num_envs, 3, device=device)
        self.rp_mean = torch.zeros(num_envs, 3, device=device)  # window mean, removed (the replay swings about 0)
        self._rp: torch.Tensor | None = None
        self._rp_starts: dict[str, torch.Tensor] = {}
        # shocks: time, duration, peak per axis
        k = max(MAX_SHOCKS, 1)
        self.sh_t = torch.full((num_envs, k), math.inf, device=device)
        self.sh_d = torch.ones(num_envs, k, device=device)
        self.sh_a = torch.zeros(num_envs, k, 6, device=device)
        self._sh_lo = torch.tensor([lo for lo, _ in SHOCK_AMP], device=device)
        self._sh_hi = torch.tensor([hi for _, hi in SHOCK_AMP], device=device)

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
        # C4: replayed roll / pitch / yaw, shocks
        self.replay_on[env_ids] = False
        self.sh_t[env_ids] = math.inf
        rp = torch.rand(num, device=dev) < self._replay_prob[level]
        if bool(rp.any()):
            self.set_replay(env_ids[rp], self._amp[level[rp]][:, 3:] * scale[rp, 3:, 0], split="train")
        n_sh = (torch.rand(num, device=dev) * (self._shocks[level] + 1)).long()
        if bool((n_sh > 0).any()):
            k = self.sh_t.shape[1]
            lo, hi = SHOCK_WINDOW
            t = lo + (hi - lo) * torch.rand(num, k, device=dev)
            self.sh_t[env_ids] = torch.where(torch.arange(k, device=dev) < n_sh[:, None], t, math.inf)
            dlo, dhi = SHOCK_DURATION
            self.sh_d[env_ids] = dlo + (dhi - dlo) * torch.rand(num, k, device=dev)
            sign = torch.where(torch.rand(num, k, 6, device=dev) < 0.5, -1.0, 1.0)
            self.sh_a[env_ids] = sign * (self._sh_lo + (self._sh_hi - self._sh_lo) * torch.rand(num, k, 6, device=dev))

    # -- C4 replay and evaluation motions --
    def _load_replay(self):
        if self._rp is not None:
            return
        import numpy as np

        data = np.load(st.POHANG00_REPLAY)
        self._rp_fs = float(data["fs_hz"])
        rp = torch.tensor(data["rpy"], dtype=torch.float32, device=self.device)  # (T, 3)
        # sensor noise off: centred moving average of REPLAY_SMOOTH s, twice (about -3 dB at 2 Hz, above the band)
        k = max(1, int(round(REPLAY_SMOOTH * self._rp_fs)))
        ker = torch.ones(3, 1, k, device=self.device) / k
        x = rp.T[None]
        for _ in range(2):
            x = torch.nn.functional.conv1d(
                torch.nn.functional.pad(x, (k // 2, k - 1 - k // 2), mode="replicate"), ker, groups=3
            )
        self._rp = x[0].T.contiguous()
        n_t = self._rp.shape[0]
        block = (torch.arange(n_t, device=self.device) / (st.REPLAY_BLOCK_S * self._rp_fs)).long()
        test = block % st.REPLAY_TEST_EVERY == st.REPLAY_TEST_EVERY - 1
        h, w = int(REPLAY_HISTORY * self._rp_fs), int(PEAK_HORIZON * self._rp_fs)
        for split, ok in (("train", ~test), ("test", test)):
            bad = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device), torch.cumsum((~ok).long(), 0)])
            k = torch.arange(h, n_t - w - 1, device=self.device)
            self._rp_starts[split] = k[(bad[k + w] - bad[k]) == 0]  # the episode window inside the split

    def set_replay(self, env_ids: torch.Tensor, peak: torch.Tensor, split: str = "train"):
        """Roll / pitch / yaw of ``env_ids`` from a random window of the recording's ``split``, each axis scaled to
        ``peak`` (num, 3) [rad] over the episode; their roll / pitch / yaw sines are switched off."""
        self._load_replay()
        starts = self._rp_starts[split]
        pick = starts[torch.randint(0, starts.numel(), (env_ids.numel(),), device=self.device)]
        w = int(PEAK_HORIZON * self._rp_fs)
        win = self._rp[pick[:, None] + torch.arange(w, device=self.device)[None]]  # (num, W, 3)
        mean = win.mean(dim=1)
        mx = (win - mean[:, None]).abs().amax(dim=1).clamp(min=1e-6)
        self.rp_start[env_ids] = pick.float()
        self.rp_scale[env_ids] = peak / mx
        self.rp_mean[env_ids] = mean
        self.a[env_ids, 3:] = 0.0
        self.replay_on[env_ids] = True

    def set_narrowband(self, env_ids: torch.Tensor, peak: torch.Tensor, freq: torch.Tensor, rel_band: float = 0.15):
        """Narrowband random motion for ``env_ids``: ``NB_SINES`` sines per axis in ``freq`` (num,) +- ``rel_band``
        [Hz], Rayleigh amplitudes, random phases, each axis scaled to ``peak`` (num, 6) over the episode (evaluation
        only, no ramp assumed); replay and shocks off."""
        num, dev = env_ids.numel(), self.device
        f = freq[:, None, None] * (1.0 + rel_band * (2.0 * torch.rand(num, 6, NB_SINES, device=dev) - 1.0))
        u = torch.rand(num, 6, NB_SINES, device=dev).clamp(min=1e-6)
        amp = torch.sqrt(-2.0 * torch.log(u))  # Rayleigh
        self.a[env_ids] = 0.0
        self.w[env_ids] = 0.0
        self.a[env_ids, :, :NB_SINES] = amp
        self.w[env_ids, :, :NB_SINES] = 2.0 * math.pi * f
        self.phase[env_ids] = 2.0 * math.pi * torch.rand(num, 6, MAX_SINES, device=dev)
        self.replay_on[env_ids] = False
        self.sh_t[env_ids] = math.inf
        t = torch.arange(0.0, PEAK_HORIZON, 1.0 / 30.0, device=dev)  # (T,)
        arg = self.w[env_ids][:, :, :, None] * t + self.phase[env_ids][:, :, :, None]  # (num, 6, S, T)
        sig = (self.a[env_ids][:, :, :, None] * torch.sin(arg)).sum(2)  # (num, 6, T)
        mx = sig.abs().amax(dim=-1).clamp(min=1e-9)
        self.a[env_ids] = self.a[env_ids] * (peak / mx)[:, :, None]

    def _replay_rpy(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Replayed roll / pitch / yaw (N, 3) and their rate at ``t`` (zeros where the replay is off)."""
        if self._rp is None:
            z = torch.zeros(self.n, 3, device=self.device)
            return z, z
        x = (self.rp_start.double() + t.double() * self._rp_fs).clamp(0, self._rp.shape[0] - 2)
        i = x.floor().long()
        f = (x - i).float()[:, None]
        y0, y1 = self._rp[i], self._rp[i + 1]
        val = ((1 - f) * y0 + f * y1 - self.rp_mean) * self.rp_scale
        rate = (y1 - y0) * self._rp_fs * self.rp_scale
        on = self.replay_on[:, None]
        return torch.where(on, val, 0.0), torch.where(on, rate, 0.0)

    def past_pose(self, env_ids: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Pose command of ``env_ids`` at times ``t`` (num, L) [s] since the reset, negative before it, as (num, 6, L)
        without the ramp: the sines and the replayed roll / pitch / yaw (the recording keeps ``REPLAY_HISTORY`` s
        before each window for this), no shocks (they start 0.5 s into the episode). For the predictor's history
        before a warm-started episode."""
        arg = self.w[env_ids][:, :, :, None] * t[:, None, None, :] + self.phase[env_ids][:, :, :, None]
        s = (self.a[env_ids][:, :, :, None] * torch.sin(arg)).sum(2)  # (num, 6, L)
        on = self.replay_on[env_ids]
        if self._rp is not None and bool(on.any()):
            x = (self.rp_start[env_ids].double()[:, None] + t.double() * self._rp_fs).clamp(0, self._rp.shape[0] - 2)
            i = x.floor().long()
            f = (x - i).float()[..., None]
            y = (1 - f) * self._rp[i] + f * self._rp[i + 1]  # (num, L, 3)
            val = (y - self.rp_mean[env_ids][:, None]) * self.rp_scale[env_ids][:, None]
            s[:, 3:] = s[:, 3:] + torch.where(on[:, None, None], val.transpose(1, 2), 0.0)
        return s

    def _shock(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum of the shock pulses (N, 6) and its rate at ``t``."""
        u = (t[:, None] - self.sh_t) / self.sh_d  # (N, K)
        inside = (u >= 0.0) & (u <= 1.0)
        b = torch.where(inside, 0.5 * (1.0 - torch.cos(2.0 * math.pi * u)), 0.0)
        db = torch.where(inside, math.pi * torch.sin(2.0 * math.pi * u) / self.sh_d, 0.0)
        return (b[..., None] * self.sh_a).sum(1), (db[..., None] * self.sh_a).sum(1)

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
        rpy, _ = self._replay_rpy(t)
        sh, _ = self._shock(t)
        s = s + torch.cat([torch.zeros_like(rpy), rpy], dim=-1) + sh
        return r[:, None] * s

    def velocity(self, t: torch.Tensor) -> torch.Tensor:
        """Time derivative of :meth:`pose` (analytic)."""
        r, dr = self._ramp(t)
        arg = self.w * t[:, None, None] + self.phase
        s = (self.a * torch.sin(arg)).sum(-1)
        ds = (self.a * self.w * torch.cos(arg)).sum(-1)
        rpy, drpy = self._replay_rpy(t)
        sh, dsh = self._shock(t)
        z = torch.zeros_like(rpy)
        s = s + torch.cat([z, rpy], dim=-1) + sh
        ds = ds + torch.cat([z, drpy], dim=-1) + dsh
        return dr[:, None] * s + r[:, None] * ds

    def peak(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Upper bounds of each env's position and acceleration per axis (N, 6): sum of a and a w^2 (no ramp)."""
        return self.a.sum(-1), (self.a * self.w**2).sum(-1)
