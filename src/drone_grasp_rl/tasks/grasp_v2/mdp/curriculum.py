# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-env curriculum C0-C4 of the v2 teacher (design tex, teacher plan section 6; He 2025's per-env terrain levels).

Every env has a level. An episode that ends in a grasp success moves the env one level up, two failed episodes in a
row move it one level down. Each reset plays the next episode at the env's level, or with ``review_prob`` at a level
drawn below it (forgetting, 20-30 % in the design); review episodes do not move the level. The played level sets:

======  =========================================  =======================  =========
level   base motion (sum of sines per axis)        drone                    T_hold
======  =========================================  =======================  =========
C0      none                                       hover, no drift          0.5 s
C1      0.2-0.5 Hz, small                          small drift              0.5 s
C2      0.2-1.0 Hz, mid                            mid drift                1.0 s
C3      0.2-1.5 Hz, big, 3 sines (irregular)       big drift                1.0 s
C4      C3 + recorded replay + base shocks          as C3 + 0-2 gusts        1.0 s
======  =========================================  =======================  =========

Amplitudes small / mid / big follow the evaluation grid (heave 3 / 6 / 10 cm, roll and pitch 2 / 4 / 6 deg) with
surge and sway at a third of the heave and yaw at half the roll; each env draws a scale U(0.5, 1) per axis, so a level
also covers the amplitudes below it. C4 (replay and shocks in ``base_motion``) is on in the ``-Yaw`` tasks; the
default ``max_level`` stays 3. The evaluation grid's cells outside the training distribution (2 Hz) are never in the
curriculum.

The level terms (base motion, drone hover, judge) read :func:`played_level`; without a curriculum term they fall back
to their own config (``fallback_levels``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .judge import SUCCESS, get_judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg

LEVEL_NAMES = ("C0", "C1", "C2", "C3", "C4")
MAX_LEVEL = 3
"""Default highest level (the runs up to ``v2_teacher_e``); the ``-Yaw`` tasks set ``max_level`` 4 (C4)."""

_DEG = math.pi / 180.0
_AMP_SMALL = (0.010, 0.010, 0.030, 2 * _DEG, 2 * _DEG, 1 * _DEG)
_AMP_MID = (0.020, 0.020, 0.060, 4 * _DEG, 4 * _DEG, 2 * _DEG)
_AMP_BIG = (0.033, 0.033, 0.100, 6 * _DEG, 6 * _DEG, 3 * _DEG)
BASE_AMPLITUDE = ((0.0,) * 6, _AMP_SMALL, _AMP_MID, _AMP_BIG, _AMP_BIG)
"""Per level: peak of the summed sines per axis x, y, z [m], roll, pitch, yaw [rad] before the U(0.5, 1) scale."""
BASE_BAND_HZ = ((0.0, 0.0), (0.2, 0.5), (0.2, 1.0), (0.2, 1.5), (0.2, 1.5))
"""Per level: frequency range of each sine [Hz]."""
BASE_SINES = (2, 2, 2, 3, 3)
"""Per level: sines per axis (3 = the irregular mix of C3)."""
BASE_REPLAY_PROB = (0.0, 0.0, 0.0, 0.0, 0.5)
"""Per level: share of episodes whose roll / pitch / yaw replay the recorded ship motion (``base_motion``)."""
BASE_SHOCKS = (0, 0, 0, 0, 2)
"""Per level: base shocks per episode are drawn from 0 .. this (``base_motion``)."""
HOVER_PRESET = ("static", "small", "mid", "big", "big")
"""Per level: hover target drift (``drone_control.HOVER_PRESETS``)."""
MAX_GUSTS = (0, 0, 0, 0, 2)
"""Per level: gust events per episode are drawn from 0 .. this. Only C4, the level of sudden events (the design puts
them at C3; moved from ``v2_teacher_e`` on): the evaluation grid has no gusts and its big cells are hard without
them, few fired at C3 (gust times over 0.5-9 s, episodes about 2.9 s: about 0.3 per episode), their sizes are
placeholders until the manual-flight mocap, and a gust during the closing contact mixes into the ``drone_pushed``
ends. The b, c and d runs had 0-2 at C3."""
HOLD_TIME = (0.5, 0.5, 1.0, 1.0, 1.0)
"""Per level: T_hold [s] of the judge."""


def get_curriculum(env, term_name: str = "level") -> grasp_curriculum | None:
    """The curriculum term, or None (no curriculum, or the managers are still being built)."""
    manager = getattr(env, "curriculum_manager", None)
    if manager is None or term_name not in manager.active_terms:
        return None
    # the curriculum manager has no get_term_cfg (Isaac Lab 3.0); class terms are instances in their cfg's func
    return manager._term_cfgs[manager.active_terms.index(term_name)].func


def played_level(env, env_ids: torch.Tensor, term_name: str = "level") -> torch.Tensor | None:
    """Level (long) the next episode of ``env_ids`` plays at, or None without a curriculum."""
    curriculum = get_curriculum(env, term_name)
    return None if curriculum is None else curriculum.played[env_ids]


class grasp_curriculum(ManagerTermBase):
    """Curriculum term: per-env levels from the judge's outcome (see the module docstring).

    Params:
        judge_term: Name of the judge termination term.
        init_level: Level of every env at the start.
        max_level: Highest level (default :data:`MAX_LEVEL`).
        fail_streak: Failed episodes in a row that move an env down.
        review_prob: Chance that an episode is played at a lower level (forgetting).
        fixed_level: Play every episode at this level and never move (checks, evaluation); None: the curriculum.

    Logged per reset (``Curriculum/level/...``): mean level, fraction of envs at each level, and the success rate per
    played level (exponentially weighted over about the last ``1 / (1 - stats_decay)`` resets).
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        p = cfg.params
        fixed = p.get("fixed_level")
        start = p.get("init_level", 0) if fixed is None else fixed
        self.max_level = p.get("max_level", MAX_LEVEL)
        assert 0 <= start <= self.max_level <= len(LEVEL_NAMES) - 1
        self.level = torch.full((n,), start, dtype=torch.long, device=dev)
        self.played = self.level.clone()
        self.review = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fails = torch.zeros(n, dtype=torch.long, device=dev)
        k = self.max_level + 1
        self._succ = torch.zeros(k, device=dev)
        self._eps = torch.zeros(k, device=dev)
        self._hold = torch.tensor(HOLD_TIME, device=dev)
        self._judge = get_judge(env, p.get("judge_term", "grasp_success"))
        self._judge.hold_time_env = self._hold[self.played]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        judge_term: str = "grasp_success",
        init_level: int = 0,
        max_level: int = MAX_LEVEL,
        fail_streak: int = 2,
        review_prob: float = 0.25,
        fixed_level: int | None = None,
        stats_decay: float = 0.999,
    ) -> dict[str, torch.Tensor]:
        ids = torch.arange(env.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if fixed_level is not None:
            self.played[ids] = fixed_level
        else:
            # the judge still holds the ended episode (it resets after the curriculum); the very first reset of the
            # env has no episode behind it (episode length 0)
            real = env.episode_length_buf[ids] > 0
            success = real & (self._judge.phase[ids] == SUCCESS)
            own = real & ~self.review[ids]
            up = own & success
            fails = torch.where(up, 0, self.fails[ids] + (own & ~success).long())
            down = fails >= fail_streak
            lvl = (self.level[ids] + up.long() - down.long()).clamp(0, self.max_level)
            self.fails[ids] = torch.where(down, 0, fails)
            self.level[ids] = lvl
            # success rate per played level (no .item(): the manager logs tensors)
            played = self.played[ids]
            k = self.max_level + 1
            self._succ.mul_(stats_decay).add_(torch.bincount(played, weights=success.float(), minlength=k))
            self._eps.mul_(stats_decay).add_(torch.bincount(played, weights=real.float(), minlength=k))
            # next episode: own level, or a review below it
            review = (torch.rand(ids.numel(), device=self.device) < review_prob) & (lvl > 0)
            lower = (torch.rand(ids.numel(), device=self.device) * lvl).long()
            self.review[ids] = review
            self.played[ids] = torch.where(review, lower, lvl)
        self._judge.hold_time_env[ids] = self._hold[self.played[ids]]
        stats = {"mean": self.level.float().mean()}
        frac = torch.bincount(self.level, minlength=self.max_level + 1).float() / env.num_envs
        rate = self._succ / self._eps.clamp(min=1e-6)
        for i in range(self.max_level + 1):
            stats[f"frac_{LEVEL_NAMES[i]}"] = frac[i]
            stats[f"success_{LEVEL_NAMES[i]}"] = rate[i]
        return stats
