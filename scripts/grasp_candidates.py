# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline trials of grasp candidates (Step 0: grasp-candidate memory M).

Candidates come only from the regions the user allows on the drone (SPRY+: the waist; the rear bottom pad, second in
the first map over the body, is not realistic to grasp on the real drone); the sim trials rank the details inside them
(x along the straight part, TCP height, yaw), they do not choose the region. The default grid covers the waist.

A candidate is a TCP target in the drone body frame ``(x, y, z)`` and the yaw ``psi`` of the drone about the vertical
relative to the gripper (0: the fingers close along the body y axis, across the waist; the gripper yaw is not an action,
so the drone is turned instead). Every candidate is tried ``--trials`` times on a still base (C0: hover without drift)
by the scripted grasp of ``check_v2_task``: to 8 cm below the target, straight up into it, close with the target held
in the base frame, hold; each trial adds
a uniform horizontal aiming error of up to ``--jitter`` [m], so the quality includes the capture margin.

The judge's grip angle range is opened to (``--angle_lo``, ``--angle_hi``): a grasp counts if the fingers stop on the
body and the drone stays in the hand with its motors off for T_hold, wherever on the body. Each trial records its end,
the angle the fingers stopped at, and the slip, so the judge range of a chosen candidate comes from its own trials.
The propeller and collision terminations stay: a candidate whose approach touches the body or the propellers fails.
While the drone is held (motors off) each trial also records its tilt (``mdp.HeldTilt``): the drone's +z from the world
vertical and its rotation relative to the gripper since the confirmation (a pivot in the grip, which the slip check of
the grasp point's position does not see), max and median; a grasp that holds but lets the drone tilt far is not stable.

Usage (desktop, a few minutes per yaw):

    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync --extra isaacsim python scripts/grasp_candidates.py --name spry_grid

Output: ``outputs/grasp_candidates/<name>/trials.csv`` (one row per trial) and ``candidates.csv`` (per candidate:
success rate with its Wilson interval, stop angle median and spread, ends).
"""

import argparse
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10")
parser.add_argument("--name", default="candidates")
# default: the straight part of the waist (spry_plus.GRASP_X -20..12 mm), TCP heights around the grasp point (z -8.3)
parser.add_argument("--x", type=float, nargs=3, default=(-0.020, 0.0121, 0.004), help="start stop step, body x [m]")
parser.add_argument("--y", type=float, nargs="+", default=[0.0], help="body y values [m]")
parser.add_argument("--z", type=float, nargs=3, default=(-0.030, 0.0101, 0.005), help="start stop step, body z [m]")
parser.add_argument("--psi_deg", type=float, nargs="+", default=[-20.0, -10.0, 0.0, 10.0, 20.0])
parser.add_argument("--trials", type=int, default=32)
parser.add_argument("--jitter", type=float, default=0.005, help="largest horizontal aiming error per trial [m]")
parser.add_argument("--angle_lo", type=float, default=0.05)
parser.add_argument("--angle_hi", type=float, default=1.0)
parser.add_argument("--max_envs", type=int, default=1024, help="envs per batch (one yaw per batch)")
parser.add_argument("--yaw_follow", action="store_true", help="the arm's yaw rule layer turns the gripper to the drone")
parser.add_argument("--seed", type=int, default=1)
add_launcher_args(parser)
args_cli, rest = parser.parse_known_args()
sys.argv = [sys.argv[0]] + rest


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def main():
    import csv
    import math
    import os
    import statistics

    import gymnasium as gym
    import numpy as np
    import torch

    import isaaclab.utils.math as math_utils

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config

    import drone_grasp_rl.tasks  # noqa: F401
    from drone_grasp_rl.tasks.grasp_v2 import mdp

    xs = np.arange(*args_cli.x)
    zs = np.arange(*args_cli.z)
    cands = [(float(x), float(y), float(z)) for x in xs for y in args_cli.y for z in zs]
    per_psi = len(cands) * args_cli.trials
    n = min(per_psi, args_cli.max_envs)
    print(f"{len(cands)} positions x {len(args_cli.psi_deg)} yaws, {args_cli.trials} trials each; {n} envs per batch")

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = n
    env_cfg.seed = args_cli.seed
    env_cfg.curriculum.level.params["fixed_level"] = 0
    env_cfg.terminations.grasp_success.params["angle_range"] = (args_cli.angle_lo, args_cli.angle_hi)
    env_cfg.episode_length_s = 30.0
    env_cfg.actions.arm_action.yaw_follow = args_cli.yaw_follow
    ev = env_cfg.events.reset_drone
    rows = []
    out_dir = os.path.join("outputs", "grasp_candidates", args_cli.name)
    os.makedirs(out_dir, exist_ok=True)

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        arm = u.action_manager.get_term("arm_action")
        judge = mdp.get_judge(u)
        drone = u.scene["drone"]
        tm = u.termination_manager
        names = list(tm.active_terms)
        gen = torch.Generator(device=dev).manual_seed(args_cli.seed)
        held_tilt = mdp.HeldTilt(u)

        def act(arm_a, close):
            a = torch.zeros(n, 4, device=dev)
            a[:, :3] = arm_a
            a[:, 3] = -2.0 if close else 1.0
            return env.step(a)

        for psi_deg in args_cli.psi_deg:
            psi = math.radians(psi_deg)
            ev.params["yaw_range"] = (psi, psi)
            u.event_manager.get_term_cfg("reset_drone").params["yaw_range"] = (psi, psi)
            # the trials of this yaw, in batches of n envs (the last batch repeats the first trials to fill)
            jobs = [(c, t) for c in range(len(cands)) for t in range(args_cli.trials)]
            for b0 in range(0, len(jobs), n):
                batch = jobs[b0 : b0 + n]
                k = len(batch)
                fill = batch + batch[: n - k] if k < n else batch
                off = torch.tensor([cands[c] for c, _ in fill], device=dev)
                ang = 2 * math.pi * torch.rand(n, device=dev, generator=gen)
                rad = args_cli.jitter * torch.sqrt(torch.rand(n, device=dev, generator=gen))
                jit = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang), torch.zeros_like(rad)], dim=-1)
                env.reset()

                def goal_b(dz=0.0, off=off, jit=jit):
                    dpos = drone.data.root_pos_w.torch
                    dq = drone.data.root_quat_w.torch
                    tgt_w = dpos + math_utils.quat_apply(dq, off)
                    bpos, bq = arm.base_pose_w()
                    g = math_utils.quat_apply_inverse(bq, tgt_w - bpos) + jit
                    g[:, 2] += dz
                    return g

                def track(goal, close=False):
                    return act(((goal - arm.pos_target) / arm.cfg.max_step).clamp(-1.0, 1.0), close)

                end = torch.full((n,), -1, dtype=torch.long, device=dev)
                stop_angle = torch.full((n,), float("nan"), device=dev)
                success = torch.zeros(n, dtype=torch.bool, device=dev)
                slip = torch.zeros(n, device=dev)
                tilt = {key: torch.full((n,), float("nan"), device=dev) for key in ("world_max", "pivot_max")}
                held_tilt.pop(torch.arange(n, device=dev))
                closed = torch.zeros(n, dtype=torch.bool, device=dev)
                live = torch.ones(n, dtype=torch.bool, device=dev)
                prev = judge.gripper_angle().clone()
                phases = [(15, None, False), (60, -0.08, False), (45, 0.0, False), (200, 0.0, True)]
                for steps, dz, close in phases:
                    # the target is frozen at the close (base frame; the base is still): with the drone in the hand,
                    # a target that follows the drone walks the arm off with it
                    held_goal = goal_b(0.0) if close else None
                    for _ in range(steps):
                        if dz is None:
                            act(torch.zeros(n, 3, device=dev), False)
                        else:
                            track(held_goal if close else goal_b(dz), close)
                        angle = judge.gripper_angle()
                        moving = (angle - prev).abs() / u.step_dt
                        prev = angle.clone()
                        first_stop = live & close & torch.isnan(stop_angle) & (angle > 0.05) & (moving < 0.05)
                        stop_angle = torch.where(first_stop, angle, stop_angle)
                        closed |= live & close
                        dn = tm.terminated | tm.time_outs
                        held_tilt.update(dn)
                        new = live & dn
                        if bool(new.any()):
                            ht = held_tilt.pop(new.nonzero().flatten())
                            for key in tilt:
                                tilt[key][new] = ht[key]
                            for i, t in enumerate(names):
                                hit = new & tm.get_term(t).bool() & (end < 0)
                                end = torch.where(hit, i, end)
                            success |= new & (judge.last_phase == mdp.SUCCESS)
                            slip = torch.where(new, judge.last_slip, slip)
                            live &= ~new
                        if not bool(live.any()):
                            break
                    if not bool(live.any()):
                        break
                for j in range(k):
                    c, t = batch[j]
                    rows.append(
                        {
                            "x_mm": round(cands[c][0] * 1000, 1),
                            "y_mm": round(cands[c][1] * 1000, 1),
                            "z_mm": round(cands[c][2] * 1000, 1),
                            "psi_deg": psi_deg,
                            "trial": t,
                            "jitter_x_mm": round(float(jit[j, 0]) * 1000, 2),
                            "jitter_y_mm": round(float(jit[j, 1]) * 1000, 2),
                            "success": int(success[j]),
                            "end": names[int(end[j])] if int(end[j]) >= 0 else "unfinished",
                            "stop_angle": round(float(stop_angle[j]), 4),
                            "slip_mm": round(float(slip[j]) * 1000, 2),
                            "held_tilt_max_deg": round(math.degrees(float(tilt["world_max"][j])), 2),
                            "held_pivot_max_deg": round(math.degrees(float(tilt["pivot_max"][j])), 2),
                        }
                    )
                done_now = sum(r["psi_deg"] == psi_deg for r in rows)
                print(f"psi {psi_deg:5.1f} deg: {done_now}/{len(jobs)} trials", flush=True)
        with open(os.path.join(out_dir, "trials.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        groups: dict[tuple, list] = {}
        for r in rows:
            groups.setdefault((r["x_mm"], r["y_mm"], r["z_mm"], r["psi_deg"]), []).append(r)
        summary = []
        for key, rs in groups.items():
            ks = sum(r["success"] for r in rs)
            lo, hi = wilson(ks, len(rs))
            ang = [r["stop_angle"] for r in rs if r["success"] and not math.isnan(r["stop_angle"])]
            tw = [r["held_tilt_max_deg"] for r in rs if r["success"] and not math.isnan(r["held_tilt_max_deg"])]
            tp = [r["held_pivot_max_deg"] for r in rs if r["success"] and not math.isnan(r["held_pivot_max_deg"])]
            ends: dict[str, int] = {}
            for r in rs:
                if not r["success"]:
                    ends[r["end"]] = ends.get(r["end"], 0) + 1
            summary.append(
                {
                    "x_mm": key[0],
                    "y_mm": key[1],
                    "z_mm": key[2],
                    "psi_deg": key[3],
                    "trials": len(rs),
                    "success_rate": round(ks / len(rs), 3),
                    "ci_lo": round(lo, 3),
                    "ci_hi": round(hi, 3),
                    "stop_angle_median": round(statistics.median(ang), 4) if ang else float("nan"),
                    "stop_angle_spread": round(max(ang) - min(ang), 4) if ang else float("nan"),
                    # held drone (successes): median and largest of the per-trial max tilt / pivot [deg]
                    "held_tilt_max_median": round(statistics.median(tw), 2) if tw else float("nan"),
                    "held_tilt_max_worst": round(max(tw), 2) if tw else float("nan"),
                    "held_pivot_max_median": round(statistics.median(tp), 2) if tp else float("nan"),
                    "held_pivot_max_worst": round(max(tp), 2) if tp else float("nan"),
                    "ends": ";".join(f"{e}:{v}" for e, v in sorted(ends.items(), key=lambda x: -x[1])),
                }
            )
        summary.sort(key=lambda s: (-s["ci_lo"], -s["success_rate"]))
        with open(os.path.join(out_dir, "candidates.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print(f"\n==== grasp candidates {args_cli.name}: {len(summary)} candidates, {len(rows)} trials ====")
        for s in summary[:25]:
            print(
                f"x {s['x_mm']:6.1f} y {s['y_mm']:5.1f} z {s['z_mm']:5.1f} mm psi {s['psi_deg']:5.1f}: "
                f"{s['success_rate'] * 100:5.1f} % [{s['ci_lo'] * 100:4.1f}, {s['ci_hi'] * 100:4.1f}] stop angle "
                f"{s['stop_angle_median']:.3f} (spread {s['stop_angle_spread']:.3f}) held tilt "
                f"{s['held_tilt_max_median']:.1f}/{s['held_tilt_max_worst']:.1f} pivot "
                f"{s['held_pivot_max_median']:.1f}/{s['held_pivot_max_worst']:.1f} deg {s['ends']}"
            )
        print(f"saved {out_dir}/trials.csv, candidates.csv")
        env.close()


if __name__ == "__main__":
    main()
