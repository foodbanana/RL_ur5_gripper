# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Grasp quality network Q of the grasp-candidate memory M (design: q^D_i = Q(e_i, c_t)).

Q maps what the robot measures at a moment, with the error ``e_i`` to one candidate grasp point, to the probability
that a close command given now ends in a confirmed and held grasp. On the SPRY+ the candidates all lie on the waist
(user decision), so Q's main use is the timing: whether now is a good moment to close (design notes: the closing
time of the first teachers did not depend on the cell or the phase).

Inputs (:class:`CloseFeatures`), all available to the student (no simulator state): the candidate error now (the
marker estimate ``e^B`` plus the candidate's offset), its rate, the estimate's validity and age, the predicted error
``e_i(tau)`` over the predictor's 16 future times (base forecast with the hovering drone, plus the offset), whether
the predictor holds a drone point, the base measurement (14), the measured gripper-drone yaw error (sin 2d, cos 2d),
the TCP velocity in the base frame (finite difference of the measured TCP), and the command lag (filtered target
minus TCP). Data: ``eval_v2 --controller mpc_grasp_explore --record_close`` (the grasp-aware MPC with a random aim
offset and a random close rule per episode); training: ``scripts/train_grasp_quality.py``.
"""

from __future__ import annotations

import torch
from torch import nn

from .mdp.sensors import _sensor_term

N_TAU = 16
"""Predicted error times of the predictor slot (0, 0.1, ..., 1.5 s)."""
FEATURE_NAMES = (
    [f"e_{c}" for c in "xyz"]
    + [f"rate_{c}" for c in "xyz"]
    + ["valid", "age"]
    + [f"pred_{i}_{c}" for i in range(N_TAU) for c in "xyz"]
    + ["pred_has"]
    + [f"base_{i}" for i in range(14)]
    + ["yaw_sin", "yaw_cos"]
    + [f"tcp_v_{c}" for c in "xyz"]
    + [f"lag_{c}" for c in "xyz"]
)
N_FEATURES = len(FEATURE_NAMES)


class CloseFeatures:
    """Q inputs (N, ``N_FEATURES``) each policy step; call :meth:`update` once per step (it keeps the last TCP)."""

    def __init__(self, env, action_name: str = "arm_action"):
        self.env = env
        self.arm = env.action_manager.get_term(action_name)
        n = env.num_envs
        self.prev_tcp = torch.zeros(n, 3, device=env.device)
        self.tcp_v = torch.zeros(n, 3, device=env.device)
        self.first = torch.ones(n, dtype=torch.bool, device=env.device)

    def reset(self, dones: torch.Tensor | None):
        if dones is None:
            self.first[:] = True
        else:
            self.first |= dones.bool()

    def update(self):
        tcp, _ = self.arm.tcp_pose_b()
        v = (tcp - self.prev_tcp) / self.env.step_dt
        self.tcp_v = torch.where(self.first[:, None], torch.zeros_like(v), v)
        self.prev_tcp = tcp.clone()
        self.first[:] = False

    def __call__(self, aim_b: torch.Tensor | None = None) -> torch.Tensor:
        """Features with the candidate offset ``aim_b`` (N, 3) or (1, 3) in the base frame added to the drone point."""
        d = _sensor_term(self.env, "drone").out
        fut = _sensor_term(self.env, "future").out
        base = _sensor_term(self.env, "base").out
        n = d.shape[0]
        e = d[:, :3]
        grid = fut[:, : 3 * N_TAU].view(n, N_TAU, 3)
        has = fut[:, -1:] > 0.5
        grid = torch.where(has[:, :, None], grid, e[:, None].expand_as(grid))
        if aim_b is not None:
            e = e + aim_b
            grid = grid + aim_b[:, None]
        ye = self.arm.yaw_error()
        tcp, _ = self.arm.tcp_pose_b()
        lag = self.arm.pos_target - tcp
        return torch.cat(
            [
                e,
                d[:, 6:9],
                d[:, 9:11],
                grid.flatten(1),
                has.float(),
                base,
                torch.sin(2.0 * ye)[:, None],
                torch.cos(2.0 * ye)[:, None],
                self.tcp_v,
                lag,
            ],
            dim=-1,
        )


class QualityNet(nn.Module):
    """Normalized inputs -> MLP -> logit of the success probability."""

    def __init__(self, n_in: int = N_FEATURES, hidden: tuple[int, ...] = (128, 64)):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))
        layers, k = [], n_in
        for h in hidden:
            layers += [nn.Linear(k, h), nn.ELU()]
            k = h
        layers.append(nn.Linear(k, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std).squeeze(-1)

    def prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def load_quality(path: str, device) -> QualityNet:
    data = torch.load(path, map_location=device, weights_only=False)
    net = QualityNet(data["n_in"], tuple(data["hidden"])).to(device)
    net.load_state_dict(data["state_dict"])
    net.eval()
    if data.get("feature_names") is not None and list(data["feature_names"]) != FEATURE_NAMES:
        raise ValueError(f"{path}: feature layout differs from quality.FEATURE_NAMES")
    return net
