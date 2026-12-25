"""Can the arm hold a world-fixed TCP point under the base motion of each evaluation grid cell? (v2 plan, Step 0)

The arm gets zero TCP increments, so the target stays still in the rest frame (option (a): L1 with the full base pose,
L2 with the tilt only), and the safety filter (joint speed and acceleration limits) passes it to the arm. The base
ramps in from rest, so the held point is the start TCP; the drone hovers far above. Per cell (still, and one sine per
axis at 0.2-2.0 Hz with the small / mid / big amplitude bounds and random phases, as ``eval_v2.py``) it reports the
world TCP distance from the held point after ``--settle`` s: RMS, 95th percentile, and the share of time within 12 and
20 mm (closing within the capture radius needs the fingers on the waist).

Usage (from the repository root):
    uv run --extra isaacsim python scripts/hold_feasibility.py --level L1   (or L2)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import drone_grasp_rl.tasks  # noqa: F401
from drone_grasp_rl.assets.arms import RB10_1300E_RATED_TORQUE

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab")
parser.add_argument("--level", choices=("L1", "L2"), default="L1")
parser.add_argument("--envs_per_cell", type=int, default=32)
parser.add_argument("--duration", type=float, default=8.0, help="[s] (the motion ramps in over 1 s)")
parser.add_argument("--settle", type=float, default=2.0, help="time excluded at the start [s]")
parser.add_argument("--name", default=None)
parser.add_argument("--arm", nargs="*", default=[], help="TcpIncrementActionCfg overrides key=value (str/float/bool)")
parser.add_argument(
    "--diag",
    action="store_true",
    help="also report per cell where the motion is lost: IK goal motion, command - goal, joint - command, torque at "
    "its limit",
)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args

FREQS = (0.2, 0.5, 1.0, 1.5, 2.0)
AMPS = (("small", 1), ("mid", 2), ("big", 3))


def main():
    import isaaclab.utils.math as math_utils

    from drone_grasp_rl.tasks.grasp_v2 import mdp

    k = args_cli.envs_per_cell
    cells = [("still", 0, 0.0)] + [(a, lev, f) for a, lev in AMPS for f in FREQS]
    n = len(cells) * k
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = n
    env_cfg.seed = 1
    env_cfg.episode_length_s = args_cli.duration + 2.0
    env_cfg.curriculum.level.params["fixed_level"] = 2
    env_cfg.actions.base_motion.warm_start = False
    for kv in args_cli.arm:
        key, val = kv.split("=", 1)
        old = getattr(env_cfg.actions.arm_action, key)
        setattr(env_cfg.actions.arm_action, key, val == "True" if isinstance(old, bool) else type(old)(val))
    env_cfg.observations.policy.base.params["l2_prob"] = 0.0 if args_cli.level == "L1" else 1.0
    for name in list(vars(env_cfg.terminations)):
        if not name.startswith("_") and name not in ("time_out", "grasp_success"):  # the judge lives in grasp_success
            setattr(env_cfg.terminations, name, None)
    lo, hi = env_cfg.events.reset_drone.params["lower"], env_cfg.events.reset_drone.params["upper"]
    env_cfg.events.reset_drone.params["lower"] = (lo[0], lo[1], lo[2] + 0.6)  # drone far above the arm
    env_cfg.events.reset_drone.params["upper"] = (hi[0], hi[1], hi[2] + 0.6)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(env.close)
        u = env.unwrapped
        dev = u.device
        arm = u.action_manager.get_term("arm_action")
        base = u.action_manager.get_term("base_motion")
        m = base.motion
        m.a.zero_()
        m.w.zero_()
        for c, (_, lev, f) in enumerate(cells):
            if lev:
                m.a[c * k : (c + 1) * k, :, 0] = torch.tensor(mdp.curriculum.BASE_AMPLITUDE[lev], device=dev)
                m.w[c * k : (c + 1) * k, :, 0] = 2.0 * math.pi * f
        m.phase[:, :, 0] = 2.0 * math.pi * torch.rand(n, 6, device=dev)
        base.keep_motion = True
        env.reset()

        dt = u.step_dt
        steps = int(round(args_cli.duration / dt))
        t0 = int(round(args_cli.settle / dt))
        act = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
        dist = torch.zeros(steps, n, device=dev)
        held = None
        diag = {key: torch.zeros(steps, n, device=dev) for key in ("goal", "cmd_goal", "joint_cmd", "sat", "speed")}
        nj = len(arm._joint_ids_t)
        sat_j = torch.zeros(steps, n, nj, device=dev)
        rated_j = torch.zeros(steps, n, nj, device=dev)
        names = [u.scene["robot"].joint_names[i] for i in arm._joint_ids_t.tolist()]
        rated = None
        if all(nm in RB10_1300E_RATED_TORQUE for nm in names):
            rated = torch.tensor([RB10_1300E_RATED_TORQUE[nm] for nm in names], device=dev)
        robot = u.scene["robot"]
        jid = arm._joint_ids_t
        q_goal0 = None
        with torch.inference_mode():
            for s in range(steps):
                env.step(act)
                bp, bq = arm.base_pose_w()
                tcp_b, _ = arm.tcp_pose_b()
                tcp = bp + math_utils.quat_apply(bq, tcp_b) - u.scene.env_origins
                if held is None:
                    held = tcp.clone()  # first step: the base is still at rest
                dist[s] = (tcp - held).norm(dim=-1)
                if args_cli.diag:
                    if q_goal0 is None:
                        q_goal0 = arm.q_goal.clone()
                    q = robot.data.joint_pos.torch[:, jid]
                    lim = robot.data.joint_effort_limits.torch[:, jid]
                    diag["goal"][s] = (arm.q_goal - q_goal0).abs().max(dim=-1).values
                    diag["cmd_goal"][s] = (arm.q_cmd - arm.q_goal).abs().max(dim=-1).values
                    diag["joint_cmd"][s] = (q - arm.q_cmd).abs().max(dim=-1).values
                    tq = arm.drive_torque().abs()
                    diag["sat"][s] = (tq >= 0.99 * lim).any(dim=-1).float()
                    sat_j[s] = (tq >= 0.99 * lim).float()
                    if rated is not None:
                        rated_j[s] = (tq > rated).float()
                    diag["speed"][s] = arm.qd_cmd.abs().max(dim=-1).values
        d = dist[t0:]
        rows = []
        for c, (a, _, f) in enumerate(cells):
            x = d[:, c * k : (c + 1) * k]
            rows.append({
                "cell": "still" if a == "still" else f"{a} {f}Hz",
                "rms_mm": round(float(x.pow(2).mean().sqrt()) * 1000, 2),
                "p95_mm": round(float(torch.quantile(x.flatten(), 0.95)) * 1000, 2),
                "within_12mm": round(float((x < 0.012).float().mean()), 3),
                "within_20mm": round(float((x < 0.020).float().mean()), 3),
            })  # fmt: skip
        print(f"held world point, {args_cli.level}, after {args_cli.settle} s: RMS / p95 [mm], share within 12 / 20 mm")
        print(f"{'':7s}" + "".join(f"{f:>22.1f}Hz" for f in FREQS))
        print(f"still  {rows[0]['rms_mm']:.1f} / {rows[0]['p95_mm']:.1f} mm, {rows[0]['within_12mm']:.2f} / "
              f"{rows[0]['within_20mm']:.2f}")  # fmt: skip
        for i, (a, _) in enumerate(AMPS):
            r = rows[1 + i * len(FREQS) : 1 + (i + 1) * len(FREQS)]
            cols = [f"{x['rms_mm']:>7.1f}/{x['p95_mm']:<6.1f} {x['within_12mm']:.2f}/{x['within_20mm']:.2f}" for x in r]
            print(f"{a:7s}" + "".join(cols))
        if args_cli.diag:
            print("diag per cell (max over joints, RMS over time and envs): goal motion from start, |q_cmd - q_goal|,"
                  " |q - q_cmd| [deg]; torque at limit [share of steps]; |qd_cmd| [rad/s] RMS / max")  # fmt: skip
            for c in range(len(cells)):
                sl = slice(c * k, (c + 1) * k)

                def rms(key, sl=sl):
                    return float(diag[key][t0:, sl].pow(2).mean().sqrt())

                rows[c]["diag"] = {
                    "goal_deg": round(math.degrees(rms("goal")), 2),
                    "cmd_minus_goal_deg": round(math.degrees(rms("cmd_goal")), 2),
                    "joint_minus_cmd_deg": round(math.degrees(rms("joint_cmd")), 3),
                    "torque_at_limit": round(float(diag["sat"][t0:, sl].mean()), 3),
                    "cmd_speed_rms": round(rms("speed"), 3),
                    "cmd_speed_max": round(float(diag["speed"][t0:, sl].max()), 3),
                    "torque_limit_share_j": [round(v, 4) for v in sat_j[t0:, sl].mean(dim=(0, 1)).tolist()],
                    "torque_rated_share_j": [round(v, 4) for v in rated_j[t0:, sl].mean(dim=(0, 1)).tolist()],
                }
                print(f"  {rows[c]['cell']:14s} {rows[c]['diag']}")
        name = args_cli.name or f"hold_{args_cli.level}"
        out_dir = os.path.join("outputs", "hold_feasibility", name)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump({"args": vars(args_cli), "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
