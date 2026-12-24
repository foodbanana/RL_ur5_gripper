"""RB10-1300E reach map in the arm base frame (design tex, sec:reach): R_reach, R_core per curriculum level, R_warn.

Kinematics only (no simulator). For every point of a grid in ``link0`` the TCP pose "gripper up" (the task's start
orientation, tool z up) is solved by damped least squares IK from a few seeds around the start pose with the base
joint turned toward the point. A point is in R_reach when

1. the IK converges (1 mm, 0.01 rad) on the start pose's branch (elbow > 0, wrist2 < 0),
2. every joint keeps ``--joint_margin_deg`` from its URDF limits,
3. the manipulability sqrt(det(J J^T)) is at least ``--w_frac`` of the largest over the converged points,
4. the flange is within ``--rho`` x the nominal reach (1.3 m) of the shoulder joint,
5. the elbow and wrist joints stay above the top plate plane (z > ``--z_min_joints`` in ``link0``).

Self collision and the platform legs are not checked (the gripper-up poses keep the arm above the plate).

R_core(level) = R_reach shrunk by the relative motion a world-fixed drone point makes in ``link0`` under that level's
base motion (worst case over the 64 corners of the per-axis amplitude box, rotation about the top plate center =
``link0`` origin) + the level's hover drift amplitude, and the pre-grasp point ``--approach`` below it must be in
R_reach shrunk by the same motion. R_warn = R_reach - R_core. The typical motion (95th percentile over random sine
phases) is reported too.

The task's drone start box (``env_cfg.GRASP_REGION``, grasp point in ``link0``) and the safety filter's workspace box
(``TcpIncrementActionCfg.workspace_lower/upper``) are checked against the maps.

Usage (from the repository root):
    uv run --no-sync python scripts/reach_map.py [--res 0.02] [--device cuda] [--name rb10_v1]

Output: outputs/reach_map/<name>/ summary.json, maps.npz (grids and masks), slices.png.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time

import numpy as np
import torch
from scipy import ndimage

from drone_grasp_rl.assets.arms import RB10_1300E_JOINT_NAMES, RB10_1300E_RH_P12_D456_URDF_PATH
from drone_grasp_rl.tasks.grasp.mdp.drone_control import HOVER_PRESETS
from drone_grasp_rl.tasks.grasp_v2.kinematics import SerialArmKinematics
from drone_grasp_rl.tasks.grasp_v2.mdp import curriculum as cur

# task values (env_cfg / actions defaults; env_cfg itself needs the simulator to import)
START_JOINT_POS_DEG = {"base": 16.5, "shoulder": 5.42, "elbow": 136.44, "wrist1": -51.76, "wrist2": -90.0,
                       "wrist3": -163.5}  # fmt: skip
GRASP_REGION = ((0.45, -0.20, 0.70), (0.65, 0.20, 0.80))
WORKSPACE = ((0.30, -0.45, 0.40), (0.90, 0.45, 1.00))
NOMINAL_REACH = 1.3

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--res", type=float, default=0.02, help="grid step [m]")
parser.add_argument("--x", type=float, nargs=2, default=(-0.2, 1.4))
parser.add_argument("--y", type=float, nargs=2, default=(-1.0, 1.0))
parser.add_argument("--z", type=float, nargs=2, default=(-0.2, 1.5))
parser.add_argument("--joint_margin_deg", type=float, default=10.0)
parser.add_argument("--w_frac", type=float, default=0.25)
parser.add_argument("--rho", type=float, default=0.85)
parser.add_argument("--z_min_joints", type=float, default=0.0)
parser.add_argument("--approach", type=float, default=0.08, help="pre-grasp point below the grasp point [m]")
parser.add_argument("--iters", type=int, default=80)
parser.add_argument("--chunk", type=int, default=200000)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--name", default="rb10_v1")
args = parser.parse_args()


def axis_grid(lo, hi, res):
    n = int(round((hi - lo) / res)) + 1
    return lo + res * np.arange(n)


def solve_points(kin: SerialArmKinematics, pts: torch.Tensor, q_start: torch.Tensor, rot_up: torch.Tensor):
    """IK for every point from three seeds; returns ok, margin_ok, w, flange distance, joint heights ok, q."""
    n = pts.shape[0]
    dt = pts.dtype
    az0 = math.atan2(0.0, 0.5502)  # start TCP azimuth (y = 0)
    best = {}
    seeds = ((0.0, 0.0), (-0.35, -0.5), (0.35, 0.35))  # shoulder, elbow offsets [rad]
    lo, hi = kin.lower, kin.upper
    margin = math.radians(args.joint_margin_deg)
    for ds, de in seeds:
        q = q_start.expand(n, -1).clone()
        q[:, 0] += torch.atan2(pts[:, 1], pts[:, 0]) - az0
        q[:, 1] += ds
        q[:, 2] += de
        q = torch.maximum(torch.minimum(q, hi), lo)
        q, pe, re = kin.ik(q, pts, rot_up.expand(n, 3, 3), iterations=args.iters, damping=0.02, max_step=0.15)
        conv = (pe < 1e-3) & (re < 1e-2) & (q[:, 2] > 0.0) & (q[:, 4] < 0.0)
        mar = torch.minimum(q - lo, hi - q).min(dim=1).values
        jac, _, _ = kin.jacobian(q)
        w = torch.sqrt(torch.clamp(torch.linalg.det(jac @ jac.transpose(1, 2)), min=0.0))
        _, _, origins, _ = kin.forward(q)
        flange = (origins[:, 5] - origins[:, 1]).norm(dim=-1)  # shoulder joint -> wrist3 joint (flange)
        heights = origins[:, 2:, 2].min(dim=1).values  # elbow .. wrist3
        score = conv.to(dt) * 10 + (mar >= margin).to(dt) * 5 + w  # prefer converged, then margin, then w
        if not best:
            best = dict(score=score, conv=conv, mar=mar, w=w, flange=flange, heights=heights, q=q)
            continue
        take = score > best["score"]
        for k, v in dict(score=score, conv=conv, mar=mar, w=w, flange=flange, heights=heights, q=q).items():
            best[k] = torch.where(take[:, None] if v.dim() == 2 else take, v, best[k])
    return best


def base_poses_corners(amp):
    """64 corner base poses (x, y, z, roll, pitch, yaw) of the amplitude box."""
    return torch.tensor(list(itertools.product(*[(-a, a) for a in amp])), dtype=torch.float64)


def rpy_to_matrix(rpy: torch.Tensor) -> torch.Tensor:
    r, p, y = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    m = torch.stack(
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
         sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
         -sp, cp * sr, cp * cr], dim=-1)  # fmt: skip
    return m.view(-1, 3, 3)


def relative_motion(pts: torch.Tensor, poses: torch.Tensor, q: float | None, chunk: int = 20000) -> torch.Tensor:
    """Displacement in link0 of world-fixed points (their link0 position at the zero pose) over the base poses: max
    (q None) or the q-quantile per point."""
    t = poses[:, :3].to(pts)
    rt = rpy_to_matrix(poses[:, 3:]).to(pts).transpose(1, 2)  # R^T
    out = []
    for i in range(0, pts.shape[0], chunk):
        p = pts[i : i + chunk]
        moved = torch.einsum("sij,nsj->nsi", rt, p[:, None, :] - t[None])  # (n, S, 3)
        d = (moved - p[:, None, :]).norm(dim=-1)
        out.append(d.max(dim=1).values if q is None else torch.quantile(d, q, dim=1))
    return torch.cat(out)


def time_in_reach(box, amp, reach, grid, res, approach, n_poses=1000, step=0.04, seed=0):
    """Share of random-phase base poses (each axis amp * sin(phase)) at which the drone's grasp point and pre-grasp
    point, world-fixed and starting at points of ``box`` (``link0`` at the zero pose), lie in R_reach: mean over the box
    points and their 10th percentile."""
    (x0, y0, z0), (x1, y1, z1) = box
    bx, by, bz = (np.arange(a, b + 1e-9, step) for a, b in ((x0, x1), (y0, y1), (z0, z1)))
    p = torch.tensor(np.stack(np.meshgrid(bx, by, bz, indexing="ij"), -1).reshape(-1, 3), dtype=torch.float64)
    rng = np.random.default_rng(seed)
    poses = torch.tensor(np.asarray(amp)[None] * np.sin(rng.uniform(0, 2 * math.pi, size=(n_poses, 6))))
    t, rt = poses[:, :3], rpy_to_matrix(poses[:, 3:]).transpose(1, 2)
    origin = np.array([g[0] for g in grid])
    dims = np.array(reach.shape)
    ok = np.ones((p.shape[0], n_poses), dtype=bool)
    for dz in (0.0, -approach):
        q = p + torch.tensor([0.0, 0.0, dz], dtype=torch.float64)
        moved = torch.einsum("sij,nsj->nsi", rt, q[:, None, :] - t[None]).numpy()  # (n, S, 3)
        idx = np.rint((moved - origin) / res).astype(int)
        inside = ((idx >= 0) & (idx < dims)).all(-1)
        idx = np.clip(idx, 0, dims - 1)
        ok &= inside & reach[idx[..., 0], idx[..., 1], idx[..., 2]]
    frac = ok.mean(axis=1)
    return float(frac.mean()), float(np.quantile(frac, 0.1))


def box_mask(gx, gy, gz, box):
    (x0, y0, z0), (x1, y1, z1) = box
    e = 1e-9
    return (
        ((gx >= x0 - e) & (gx <= x1 + e))[:, None, None]
        & ((gy >= y0 - e) & (gy <= y1 + e))[None, :, None]
        & ((gz >= z0 - e) & (gz <= z1 + e))[None, None, :]
    )


def main():
    t0 = time.time()
    dev = torch.device(args.device)
    kin = SerialArmKinematics(
        RB10_1300E_RH_P12_D456_URDF_PATH, "link0", "rh_p12_rn_tcp", RB10_1300E_JOINT_NAMES, device=dev,
        dtype=torch.float64,
    )  # fmt: skip
    q_start = torch.tensor([math.radians(START_JOINT_POS_DEG[n]) for n in RB10_1300E_JOINT_NAMES], device=dev,
                           dtype=torch.float64)[None]  # fmt: skip
    p_start, rot_up = kin.fk(q_start)
    gx, gy, gz = (axis_grid(*r, args.res) for r in (args.x, args.y, args.z))
    shape = (len(gx), len(gy), len(gz))
    pts_np = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    pts = torch.tensor(pts_np, device=dev, dtype=torch.float64)
    print(f"grid {shape} = {pts.shape[0]} points, start TCP {p_start[0].cpu().numpy().round(4)}", flush=True)

    fields = {k: [] for k in ("conv", "mar", "w", "flange", "heights")}
    for i in range(0, pts.shape[0], args.chunk):
        b = solve_points(kin, pts[i : i + args.chunk], q_start, rot_up)
        for k in fields:
            fields[k].append(b[k])
        print(f"  IK {min(i + args.chunk, pts.shape[0])}/{pts.shape[0]} ({time.time() - t0:.0f} s)", flush=True)
    f = {k: torch.cat(v) for k, v in fields.items()}
    conv = f["conv"]
    w_max = float(f["w"][conv].max())
    margin_ok = f["mar"] >= math.radians(args.joint_margin_deg)
    w_ok = f["w"] >= args.w_frac * w_max
    dist_ok = f["flange"] <= args.rho * NOMINAL_REACH
    height_ok = f["heights"] > args.z_min_joints
    reach = conv & margin_ok & w_ok & dist_ok & height_ok
    reach_np = reach.cpu().numpy().reshape(shape)
    reasons = {
        "points": int(pts.shape[0]),
        "converged": int(conv.sum()),
        "converged_and_joint_margin": int((conv & margin_ok).sum()),
        "converged_and_manipulability": int((conv & w_ok).sum()),
        "converged_and_distance": int((conv & dist_ok).sum()),
        "converged_and_heights": int((conv & height_ok).sum()),
        "reach": int(reach.sum()),
    }

    # distance inside R_reach to its boundary, and the reach of the pre-grasp point
    dist_in = ndimage.distance_transform_edt(reach_np, sampling=args.res)
    k = int(round(args.approach / args.res))
    shifted = np.zeros_like(dist_in)
    shifted[:, :, k:] = dist_in[:, :, :-k]  # value at (z - approach)

    gxx, gyy, gzz = np.meshgrid(gx, gy, gz, indexing="ij")
    roi = (gxx > 0.1) & (gxx < 1.2) & (np.abs(gyy) < 0.7) & (gzz > 0.2) & (gzz < 1.3) & reach_np
    roi_idx = np.flatnonzero(roi)
    roi_pts = pts[torch.tensor(roi_idx, device=dev)]
    rng = np.random.default_rng(0)
    levels = {}
    core_masks = {}
    gr = box_mask(gx, gy, gz, GRASP_REGION)
    ws = box_mask(gx, gy, gz, WORKSPACE)
    for lev in (1, 2, 3):
        amp = cur.BASE_AMPLITUDE[lev]
        drift = float(np.linalg.norm(HOVER_PRESETS[cur.HOVER_PRESET[lev]][0]))
        a_worst = np.zeros(reach_np.size)
        a_worst[roi_idx] = relative_motion(roi_pts, base_poses_corners(amp), None).cpu().numpy()
        phases = rng.uniform(0, 2 * math.pi, size=(2000, 6))
        typ = torch.tensor(np.asarray(amp)[None] * np.sin(phases), dtype=torch.float64)
        a_typ = np.zeros(reach_np.size)
        a_typ[roi_idx] = relative_motion(roi_pts, typ, 0.95).cpu().numpy()
        a_worst, a_typ = a_worst.reshape(shape), a_typ.reshape(shape)
        core = roi & (dist_in >= a_worst + drift) & (shifted >= a_worst)
        core_typ = roi & (dist_in >= a_typ + drift) & (shifted >= a_typ)
        core_masks[f"core_C{lev}"] = core
        core_masks[f"core_typ_C{lev}"] = core_typ
        sel = gr & roi
        levels[f"C{lev}"] = {
            "amplitude": [round(float(a), 4) for a in amp],
            "drift_margin_m": round(drift, 4),
            "rel_motion_worst_m_at_grasp_region": [
                round(float(a_worst[sel].min()), 4),
                round(float(a_worst[sel].max()), 4),
            ],  # fmt: skip
            "rel_motion_p95_m_at_grasp_region": [round(float(a_typ[sel].min()), 4), round(float(a_typ[sel].max()), 4)],
            "core_voxels": int(core.sum()),
            "core_typ_voxels": int(core_typ.sum()),
            "grasp_region_in_core": round(float((gr & core).sum() / gr.sum()), 4),
            "grasp_region_in_core_typ": round(float((gr & core_typ).sum() / gr.sum()), 4),
        }
    # share of the base motion with the drone (grasp and pre-grasp point) in R_reach, for the start box and shifted
    # boxes of the same size
    grid = (gx, gy, gz)
    tir = {}
    for lev in (1, 2, 3):
        m, p10 = time_in_reach(GRASP_REGION, cur.BASE_AMPLITUDE[lev], reach_np, grid, args.res, args.approach)
        tir[f"C{lev}"] = {"mean": round(m, 4), "p10_over_box": round(p10, 4)}
    size = np.subtract(GRASP_REGION[1], GRASP_REGION[0])
    sweep = []
    for cx in np.arange(0.45, 0.901, 0.05):
        for cz in np.arange(0.55, 1.001, 0.05):
            box = (tuple(np.round([cx - size[0] / 2, -size[1] / 2, cz - size[2] / 2], 3)),
                   tuple(np.round([cx + size[0] / 2, size[1] / 2, cz + size[2] / 2], 3)))  # fmt: skip
            row = {"center_x": round(float(cx), 3), "center_z": round(float(cz), 3)}
            for lev in (1, 2, 3):
                m, p10 = time_in_reach(box, cur.BASE_AMPLITUDE[lev], reach_np, grid, args.res, args.approach,
                                       n_poses=400)  # fmt: skip
                row[f"C{lev}_mean"], row[f"C{lev}_p10"] = round(m, 4), round(p10, 4)
            sweep.append(row)
    sweep.sort(key=lambda r: (-r["C3_mean"], -r["C3_p10"]))
    summary = {
        "args": vars(args),
        "start_tcp_m": [round(float(v), 4) for v in p_start[0]],
        "w_max": round(w_max, 5),
        "counts": reasons,
        "grasp_region": {
            "box": GRASP_REGION,
            "in_reach": round(float((gr & reach_np).sum() / gr.sum()), 4),
            "dist_to_reach_boundary_m": [round(float(dist_in[gr].min()), 4), round(float(dist_in[gr].max()), 4)],
        },
        "workspace_box": {
            "box": WORKSPACE,
            "in_reach": round(float((ws & reach_np).sum() / ws.sum()), 4),
        },
        "levels": levels,
        "time_in_reach_start_box": tir,
        "box_sweep_top": sweep[:8],
        "reach_extent_m": {
            ax: [
                round(float(g[reach_np.any(axis=tuple(j for j in range(3) if j != i))].min()), 3),
                round(float(g[reach_np.any(axis=tuple(j for j in range(3) if j != i))].max()), 3),
            ]
            for i, (ax, g) in enumerate(zip("xyz", (gx, gy, gz), strict=True))
        },  # fmt: skip
        "seconds": round(time.time() - t0, 1),
    }
    # the workspace box faces outside R_reach (where the clip allows unreachable targets)
    out_ws = ws & ~reach_np
    if out_ws.any():
        summary["workspace_box"]["outside_reach_extent_m"] = {
            ax: [round(float(g[out_ws.any(axis=tuple(j for j in range(3) if j != i))].min()), 3),
                 round(float(g[out_ws.any(axis=tuple(j for j in range(3) if j != i))].max()), 3)]
            for i, (ax, g) in enumerate(zip("xyz", (gx, gy, gz), strict=True))
        }  # fmt: skip
    out_dir = os.path.join("outputs", "reach_map", args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    flags = {k: v.cpu().numpy().reshape(shape) for k, v in
             dict(conv=conv, margin_ok=margin_ok, w_ok=w_ok, dist_ok=dist_ok, height_ok=height_ok).items()}  # fmt: skip
    np.savez_compressed(os.path.join(out_dir, "maps.npz"), x=gx, y=gy, z=gz, reach=reach_np, dist_in=dist_in,
                        w=f["w"].cpu().numpy().reshape(shape), **core_masks, **flags)  # fmt: skip
    with open(os.path.join(out_dir, "box_sweep.json"), "w") as fh:
        json.dump(sweep, fh, indent=1)
    plot(out_dir, gx, gy, gz, reach_np, core_masks)
    print(json.dumps(summary, indent=1))


def plot(out_dir, gx, gy, gz, reach, cores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    iy = int(np.argmin(np.abs(gy)))
    iz = int(np.argmin(np.abs(gz - 0.75)))
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, sl, ext, lab, boxes in (
        (axs[0], np.s_[:, iy, :], (gx[0], gx[-1], gz[0], gz[-1]), ("x [m]", "z [m]"), ((0, 2),)),
        (axs[1], np.s_[:, :, iz], (gx[0], gx[-1], gy[0], gy[-1]), ("x [m]", "y [m]"), ((0, 1),)),
    ):
        img = reach[sl].astype(float)
        for lev, v in ((1, 2.0), (2, 3.0), (3, 4.0)):
            img = np.where(cores[f"core_C{lev}"][sl], v, img)
        ax.imshow(img.T, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=4, aspect="equal")
        ((i, j),) = boxes
        for box, col, name in ((GRASP_REGION, "r", "drone start box"), (WORKSPACE, "w", "workspace box")):
            ax.add_patch(Rectangle((box[0][i], box[0][j]), box[1][i] - box[0][i], box[1][j] - box[0][j], fill=False,
                                   ec=col, lw=1.5, label=name))  # fmt: skip
        ax.set_xlabel(lab[0])
        ax.set_ylabel(lab[1])
    axs[0].set_title("y = 0: R_reach (teal), R_core C1/C2/C3 (worst case, lighter = higher level)")
    axs[1].set_title("z = 0.75 m")
    axs[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "slices.png"), dpi=130)


if __name__ == "__main__":
    main()
