"""Intercept-point candidates (structure B, ``docs/attention_grasp_structures.md`` 4 / 12.2) and the privileged targets
of the belief encoder's auxiliary decoders (structure C).

The candidate generator is plain kinematics (no learning), the same in simulation and on the robot: for each future
time tau_k it combines the predicted platform pose with the drone's predicted position into where the grasp point
will be in the arm's base frame, plus how hard it is to get there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from drone_grasp_rl.assets import stewart as st

from .base_motion import FUTURE_HORIZONS, stewart_future_pose
from .observations import drone_vel_b, frame_pose_b
from .rewards import GRASP_OFFSET

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

CANDIDATE_TIMES = tuple(round(0.1 * k, 1) for k in range(1, 11))
"""Future times tau_k [s] of the intercept candidates (0.1 ... 1.0 s)."""
CANDIDATE_FEATURES = 13
"""Per candidate: grasp point in the arm base frame 3, TCP -> grasp point 3, distance 1, required TCP speed / limit 1,
reach margins (outer, inner) 2, approach cosine 1, uncertainty 1, tau 1."""
UR5_SHOULDER = (0.0, 0.0, 0.0892)
"""UR5 shoulder joint in its base frame [m] (DH d1)."""
UR5_REACH = 1.0
"""Approximate reach of the TCP from the UR5 shoulder [m]: the arm's 0.85 m to the tool flange plus the gripper
(its base and ``TCP_OFFSET_POS`` 0.11 m). A feature, not a limit: the policy learns what the margin means."""


def _interp_weights(knots: tuple[float, ...], times: tuple[float, ...], device) -> torch.Tensor:
    """(len(times), len(knots)) linear interpolation weights (clamped at the ends)."""
    w = torch.zeros(len(times), len(knots), device=device)
    for i, t in enumerate(times):
        if t >= knots[-1]:
            w[i, -1] = 1.0
            continue
        j = max(k for k in range(len(knots) - 1) if knots[k] <= t)
        f = (t - knots[j]) / (knots[j + 1] - knots[j])
        w[i, j], w[i, j + 1] = 1.0 - f, f
    return w


def intercept_candidates(
    env: ManagerBasedEnv,
    source: str = "marker",
    times: tuple[float, ...] = CANDIDATE_TIMES,
    max_tcp_speed: float = 0.5,
    drone_speed_std: float = 0.05,
) -> torch.Tensor:
    """Intercept-point candidate tokens, shape (N, len(times) * :data:`CANDIDATE_FEATURES`).

    ``source="marker"`` (deployable): the drone from the last ArUco reading (``_drone_grasp_marker_term``: grasp point
    in the base frame, world velocity estimate, reading age), the platform now from the leg-encoder FK and its future
    from the predictor (``_drone_grasp_predictor_term``, mean and ensemble spread, interpolated to ``times``).
    ``source="true"`` (teacher): the true drone state, the true plate pose and the exact future command, no
    uncertainty. Run it after the groups that hold the marker, FK, IMU and predictor terms.
    """
    dev = env.device
    n = env.num_envs
    times_t = torch.tensor(times, device=dev)
    k = len(times)
    offset = torch.tensor(GRASP_OFFSET, device=dev).expand(n, 3)
    if source == "true":
        term = env.action_manager.get_term("base_motion")
        now = term.command - stewart_future_pose(env, horizons=(0.0,), source="true")
        delta = stewart_future_pose(env, horizons=tuple(times), source="true").view(n, k, 6)
        sigma_base = torch.zeros(n, k, device=dev)
        pos_b, quat_b = frame_pose_b(env, "drone")
        grasp_b = pos_b + math_utils.quat_apply(quat_b, offset)
        vel_w = env.scene["drone"].data.root_lin_vel_w.torch
        age = torch.zeros(n, device=dev)
    else:
        now = env.__dict__["_drone_grasp_fk_term"]._pose
        pred = env.__dict__["_drone_grasp_predictor_term"]
        knots = (0.0, *FUTURE_HORIZONS)
        w = _interp_weights(knots, tuple(times), dev)  # (k, 6 knots)
        mean = torch.cat([torch.zeros(n, 1, 6, device=dev), pred.mean.view(n, -1, 6) / 5.0], dim=1)
        std = torch.cat([torch.zeros(n, 1, 6, device=dev), pred.std.view(n, -1, 6) / 5.0], dim=1)
        delta = torch.einsum("kj,njc->nkc", w, mean)
        std_k = torch.einsum("kj,njc->nkc", w, std)
        marker = env.__dict__["_drone_grasp_marker_term"]
        last = marker._last
        grasp_b = last[:, :3] + math_utils.quat_apply(last[:, 3:7], offset)
        vel_w = marker.drone_vel_w_est
        age = marker._age
        sigma_base = std_k[..., :3].norm(dim=-1) + std_k[..., 3:].norm(dim=-1) * grasp_b.norm(dim=-1, keepdim=True)
    # platform frame (world axes at the base plate): grasp point now, then where it will be
    height = torch.tensor([0.0, 0.0, st.HEIGHT], device=dev)
    r0 = st.rotation(now[:, 3:])
    t0 = now[:, :3] + height
    grasp_p = torch.einsum("nij,nj->ni", r0, grasp_b) + t0  # (n, 3)
    future_p = grasp_p[:, None] + vel_w[:, None] * times_t[None, :, None]  # (n, k, 3)
    plate = now[:, None] + delta  # (n, k, 6)
    rk = st.rotation(plate[..., 3:])  # (n, k, 3, 3)
    p_rel = torch.einsum("nkji,nkj->nki", rk, future_p - (plate[..., :3] + height))
    tcp_pos, tcp_quat = frame_pose_b(env, "tcp")
    d = p_rel - tcp_pos[:, None]
    dist = d.norm(dim=-1, keepdim=True)
    speed = (dist / times_t[None, :, None] / max_tcp_speed).clamp(max=10.0)
    r = (p_rel - torch.tensor(UR5_SHOULDER, device=dev)).norm(dim=-1, keepdim=True)
    reach = torch.cat([UR5_REACH - r, r - 0.2], dim=-1)
    axis = math_utils.quat_apply(tcp_quat, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3))
    approach = (d * axis[:, None]).sum(-1, keepdim=True) / (dist + 0.01)
    sigma = (sigma_base + (age[:, None] + times_t[None]) * drone_speed_std * (source != "true"))[..., None]
    tau = times_t[None, :, None].expand(n, k, 1)
    return torch.cat([p_rel, d, dist, speed, reach, approach, sigma, tau], dim=-1).reshape(n, -1)


def belief_targets(env: ManagerBasedEnv) -> torch.Tensor:
    """Privileged targets of the belief encoder's auxiliary decoders, (N, 36): the true grasp point in the robot base
    frame 3 and the drone's linear velocity in it 3, then the exact future platform motion relative to the FK pose
    (x5, :func:`stewart_future_pose`, 30). Not a policy input (``BeliefDistillation.aux_group``)."""
    n = env.num_envs
    pos_b, quat_b = frame_pose_b(env, "drone")
    grasp_b = pos_b + math_utils.quat_apply(quat_b, torch.tensor(GRASP_OFFSET, device=env.device).expand(n, 3))
    return torch.cat(
        [grasp_b, drone_vel_b(env)[:, :3], 5.0 * stewart_future_pose(env, source="fk")],
        dim=-1,
    )
