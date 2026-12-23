# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 drone terms: the v1 hover controller following the v2 arm base, and the drone reset in the grasp region.

The v1 controller (``tasks/grasp/mdp/drone_control.py``, shared with the PX4 work) finds the base by the UR5 base body
name; here the base body is a config value (``link0`` for the RB10), so the v1 file stays untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass

from drone_grasp_rl.tasks.grasp.mdp.drone_control import DroneHoverController, DroneHoverControllerCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg


class DroneHoverControllerV2(DroneHoverController):
    """:class:`DroneHoverController` whose base following uses the body ``follow_body`` of ``follow_asset``."""

    cfg: DroneHoverControllerV2Cfg

    def __init__(self, cfg: DroneHoverControllerV2Cfg, env: ManagerBasedEnv):
        self._follow_body = None
        if cfg.follow_asset is not None:
            self._follow_body = env.scene[cfg.follow_asset].body_names.index(cfg.follow_body)
        super().__init__(cfg, env)

    def _base_planar(self) -> torch.Tensor:
        pose = self._follow.data.body_link_pose_w.torch[:, self._follow_body]
        yaw = math_utils.euler_xyz_from_quat(pose[:, 3:7])[2]
        return torch.stack([pose[:, 0], pose[:, 1], yaw, pose[:, 2]], dim=-1)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if self._follow is None or self.cfg.follow_base_default is None:
            return
        # the body data can still hold the moved platform of the ended episode; the reset puts it at zero
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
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
