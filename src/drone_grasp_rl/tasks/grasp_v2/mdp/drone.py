# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 drone terms: the v1 hover controller with curriculum levels and gust events, and the drone reset.

The v1 controller (``tasks/grasp/mdp/drone_control.py``, shared with the PX4 work) stays untouched: the v2 subclass
sets the hover drift per curriculum level (``curriculum.HOVER_PRESET``), adds gust events, and can follow a base
body given by name (``link0`` for the RB10; off in the v2 task, whose hover target is fixed in the world).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass

from drone_grasp_rl.tasks.grasp.mdp.drone_control import HOVER_PRESETS, DroneHoverController, DroneHoverControllerCfg

from .curriculum import HOVER_PRESET, MAX_GUSTS, played_level

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg


class DroneHoverControllerV2(DroneHoverController):
    """:class:`DroneHoverController` with per-level hover drift and gust events.

    - Level: the episode's curriculum level (``curriculum.played_level``; without a curriculum a level drawn from
      ``fallback_levels``, or the v1 preset sampling if that is None) picks the hover preset
      (``curriculum.HOVER_PRESET``) and the number of gusts, 0 .. ``curriculum.MAX_GUSTS``.
    - Gust: at a random time in ``gust_window`` the disturbance force gets a kick of ``gust_force`` N (random direction,
      vertical part x ``gust_vertical``) that decays with ``disturbance_time`` (the OU disturbance's correlation time),
      i.e. a sudden push like a gust or a pilot's stick input. Sizes are placeholders until the manual-flight mocap
      records exist (design tex, external-disturbance paragraph: 0-2 events per episode).
    - Base following (``follow_asset``) uses the body ``follow_body``.
    """

    cfg: DroneHoverControllerV2Cfg

    def __init__(self, cfg: DroneHoverControllerV2Cfg, env: ManagerBasedEnv):
        self._follow_body = None
        if cfg.follow_asset is not None:
            self._follow_body = env.scene[cfg.follow_asset].body_names.index(cfg.follow_body)
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.level = torch.zeros(n, dtype=torch.long, device=dev)
        self._level_amp = torch.tensor([HOVER_PRESETS[k][0] for k in HOVER_PRESET], device=dev)  # (L, 3)
        self._level_freq = torch.tensor([HOVER_PRESETS[k][1] for k in HOVER_PRESET], device=dev)  # (L, 2)
        self._max_gusts = torch.tensor(MAX_GUSTS, device=dev)
        self._fallback = None
        if cfg.fallback_levels is not None:
            self._fallback = torch.tensor(cfg.fallback_levels, dtype=torch.long, device=dev)
        g = max(MAX_GUSTS)
        self._gust_t = torch.full((n, g), math.inf, device=dev)
        self._gust_kick = torch.zeros(n, g, 3, device=dev)
        self._decay = math.exp(-self._dt / cfg.disturbance_time)

    def set_level(self, env_ids: torch.Tensor, level: torch.Tensor) -> None:
        """Hover drift and gust events of ``level`` for ``env_ids`` (call after the v1 reset of these envs)."""
        num = env_ids.numel()
        dev = self.device
        self.level[env_ids] = level
        amp = self._level_amp[level]
        fmin, fmax = self._level_freq[level, 0], self._level_freq[level, 1]
        self._amp[env_ids] = amp.unsqueeze(-1).expand(-1, -1, 2)
        u = torch.rand(num, 3, 2, device=dev)
        self._freq[env_ids] = fmin.view(-1, 1, 1) + u * (fmax - fmin).view(-1, 1, 1)
        # gusts: 0 .. MAX_GUSTS[level] events at random times, the unused slots never fire
        g = self._gust_t.shape[1]
        count = (torch.rand(num, device=dev) * (self._max_gusts[level] + 1)).long()
        lo, hi = self.cfg.gust_window
        t = lo + (hi - lo) * torch.rand(num, g, device=dev)
        self._gust_t[env_ids] = torch.where(torch.arange(g, device=dev) < count[:, None], t, math.inf)
        d = torch.randn(num, g, 3, device=dev)
        d[..., 2] *= self.cfg.gust_vertical
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        lo, hi = self.cfg.gust_force
        self._gust_kick[env_ids] = d * (lo + (hi - lo) * torch.rand(num, g, 1, device=dev))

    def apply_actions(self):
        # a gust whose time falls in this physics step kicks the disturbance force (the v1 step decays it)
        t0 = self._time[:, None]
        fire = (self._gust_t > t0) & (self._gust_t <= t0 + self._dt)
        if self.cfg.disturbance_std <= 0.0:  # the v1 step only updates the disturbance when its noise is on
            self._disturbance = self._disturbance * self._decay
        self._disturbance = self._disturbance + (fire.unsqueeze(-1) * self._gust_kick).sum(1)
        super().apply_actions()

    def reference_shift(self, taus: list[float]) -> torch.Tensor:
        """(N, len(taus), 3): how far the hover target's drift moves over each ``tau`` [s] from now, in the world
        (the future oracle's drone part). The drift path is fixed per episode, so this part of the future is known; the
        tracking error, the OU disturbance and the gusts are not. Zero where the motors are off."""
        now = self._reference(self._time)[0]
        shift = torch.stack([self._reference(self._time + t)[0] for t in taus], dim=1) - now[:, None]
        return torch.where(self._motors_off()[:, None, None], 0.0, shift)

    def _base_planar(self) -> torch.Tensor:
        pose = self._follow.data.body_link_pose_w.torch[:, self._follow_body]
        yaw = math_utils.euler_xyz_from_quat(pose[:, 3:7])[2]
        return torch.stack([pose[:, 0], pose[:, 1], yaw, pose[:, 2]], dim=-1)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        level = played_level(self._env, ids)
        if level is None and self._fallback is not None:
            level = self._fallback[torch.randint(0, self._fallback.numel(), (ids.numel(),), device=self.device)]
        if level is not None:
            self.set_level(ids, level)
        else:
            self._gust_t[ids] = math.inf
        if self._follow is None or self.cfg.follow_base_default is None:
            return
        # the body data can still hold the moved platform of the ended episode; the reset puts it at zero
        if getattr(self, "_base_default", None) is None:
            self._base_default = torch.tensor(self.cfg.follow_base_default, device=self.device)
        base = self._env.scene.env_origins[ids] + self._base_default
        planar = torch.stack([base[:, 0], base[:, 1], torch.zeros_like(base[:, 0]), base[:, 2]], dim=-1)
        self._base0[ids] = planar
        self._base_hist[:, ids] = planar


@configclass
class DroneHoverControllerV2Cfg(DroneHoverControllerCfg):
    class_type: type = DroneHoverControllerV2
    follow_body: str = "link0"
    """Body of ``follow_asset`` whose planar pose the hover target follows (the arm base)."""
    follow_base_default: tuple[float, float, float] | None = None
    """Base position above the env origin at the platform's zero pose [m], unrotated: the follow reference at reset
    (``None``: read the body data, as v1)."""
    fallback_levels: tuple[int, ...] | None = (0, 1, 2)
    """Levels drawn per reset without a curriculum term; None: the v1 ``preset_weights`` sampling, no gusts."""
    gust_force: tuple[float, float] = (0.3, 0.8)
    """Range of a gust's kick to the disturbance force [N] (SPRY+ weight 7.4 N; placeholder until measured). The SPRY+
    hover controller gives way about 6.5 cm per N: up to about 5 cm."""
    gust_vertical: float = 0.3
    """Scale of the vertical part of a gust's random direction (mostly horizontal)."""
    gust_window: tuple[float, float] = (0.5, 9.0)
    """Range of a gust's time after the reset [s]."""


class reset_drone_in_region(ManagerTermBase):
    """Reset event: the drone's grasp point uniformly in a box given in the arm base frame, base orientation (+ a
    uniform yaw offset), at rest.

    The arm base pose at the reset is the platform's zero pose (the reset puts the platform joints at zero and the base
    motion ramps in from zero): ``base_pos_default`` above the env origin, unrotated. The sampled grasp-point
    position (drone body frame offset ``grasp_offset``) is kept in :attr:`grasp_pos_b` for logging.

    Params:
        lower, upper: Box corners of the grasp point in the arm base frame [m].
        base_pos_default: Arm base position above the env origin at the platform's zero pose [m].
        yaw_range: Uniform yaw offset of the drone about the vertical [rad].
        grasp_offset: Grasp point in the drone body frame [m].
        drone_cfg: The drone.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.grasp_pos_b = torch.zeros(env.num_envs, 3, device=env.device)
        self._consts: dict[tuple, torch.Tensor] = {}

    def _const(self, values) -> torch.Tensor:
        """Device tensor of ``values``, made once (a new tensor from a list is a blocking copy every reset)."""
        key = tuple(values)
        if key not in self._consts:
            self._consts[key] = torch.tensor(key, device=self.device)
        return self._consts[key]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice,
        lower: tuple[float, float, float],
        upper: tuple[float, float, float],
        base_pos_default: tuple[float, float, float],
        yaw_range: tuple[float, float] = (0.0, 0.0),
        grasp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        drone_cfg: SceneEntityCfg = SceneEntityCfg("drone"),
    ):
        if isinstance(env_ids, slice) or env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        drone: Articulation = env.scene[drone_cfg.name]
        num = len(env_ids)
        dev = env.device
        lo, hi = self._const(lower), self._const(upper)
        grasp_b = lo + (hi - lo) * torch.rand(num, 3, device=dev)
        self.grasp_pos_b[env_ids] = grasp_b
        yaw = math_utils.sample_uniform(yaw_range[0], yaw_range[1], (num,), dev)
        zero = torch.zeros_like(yaw)
        quat = math_utils.quat_from_euler_xyz(zero, zero, yaw)
        body_b = grasp_b - math_utils.quat_apply(quat, self._const(grasp_offset).expand(num, 3))
        pos_w = env.scene.env_origins[env_ids] + self._const(base_pos_default) + body_b
        drone.write_root_pose_to_sim_index(root_pose=torch.cat([pos_w, quat], dim=-1), env_ids=env_ids)
        drone.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num, 6, device=dev), env_ids=env_ids)
