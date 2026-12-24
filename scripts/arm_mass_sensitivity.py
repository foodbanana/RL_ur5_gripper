"""Arm mass sensitivity (v2 plan, Step 0): does the arm's link mass at the real N nameplate (33 kg) instead of the
E model URDF (37.1 kg) change the closed-loop TCP motion? The sim keeps 37.1 kg if the difference stays within 1 mm.

Three groups of environments see the same base motion and the same scripted arm commands: A with the URDF masses, B
with every arm link (``link0`` .. ``link6``) scaled by ``--scale`` (33/37.1, inertia scaled alike), and C again with
the URDF masses (the simulator's own run-to-run floor). Cells: a still base and the C3 amplitude bound on all six axes
at once, one sine per axis at 0.5, 1.0, 1.5 Hz with random phases (the same phases in the three groups). The base ramps
in from rest (identical start); the arm holds its target in the rest frame (option (a), L1) for ``--hold`` s, then
follows scripted TCP increments (a circle of about 9 cm at 0.5 Hz and a vertical sine at 0.25 Hz). The drone hovers far
above the arm.

Reported per cell and phase: the world TCP difference B - A and C - A (RMS / max over envs and time) and the TCP
tracking error |TCP - target| of A and B (RMS).

Usage (from the repository root):
    uv run --extra isaacsim python scripts/arm_mass_sensitivity.py [--envs_per_cell 32] [--scale 0.8895]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import drone_grasp_rl.tasks  # noqa: F401

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab")
parser.add_argument("--envs_per_cell", type=int, default=32)
parser.add_argument("--scale", type=float, default=33.0 / 37.1, help="link mass scale of group B")
parser.add_argument("--hold", type=float, default=6.0, help="hold phase length [s] (the motion ramps in over 1 s)")
parser.add_argument("--move", type=float, default=6.0, help="scripted motion phase length [s]")
parser.add_argument("--settle", type=float, default=2.0, help="time excluded at the start [s]")
parser.add_argument("--name", default="arm_mass_v1")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args

CELLS = (0.0, 0.5, 1.0, 1.5)  # base frequency [Hz]; 0 = still


def main():
    import isaaclab.utils.math as math_utils

    from drone_grasp_rl.tasks.grasp_v2 import mdp

    k = args_cli.envs_per_cell
    g = len(CELLS) * k  # envs per group
    n = 3 * g
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = n
    env_cfg.seed = 1
    env_cfg.episode_length_s = args_cli.hold + args_cli.move + 2.0
    env_cfg.curriculum.level.params["fixed_level"] = 2
    env_cfg.actions.base_motion.warm_start = False
    env_cfg.observations.policy.base.params["l2_prob"] = 0.0  # option (a) with the full pose (L1) everywhere
    for name in list(vars(env_cfg.terminations)):
        if not name.startswith("_") and name not in ("time_out", "grasp_success"):  # the judge lives in grasp_success
            setattr(env_cfg.terminations, name, None)
    lo, hi = env_cfg.events.reset_drone.params["lower"], env_cfg.events.reset_drone.params["upper"]
    env_cfg.events.reset_drone.params["lower"] = (lo[0], lo[1], lo[2] + 0.6)  # drone far above the arm
    env_cfg.events.reset_drone.params["upper"] = (hi[0], hi[1], hi[2] + 0.6)

    out = {}
    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(env.close)
        u = env.unwrapped
        dev = u.device
        robot = u.scene["robot"]
        arm = u.action_manager.get_term("arm_action")
        base = u.action_manager.get_term("base_motion")

        # group B: arm link masses and inertias scaled
        body_ids = [i for i, b in enumerate(robot.body_names) if re.fullmatch(r"link[0-6]", b)]
        if len(body_ids) != 7:
            raise SystemExit(f"expected link0..link6 among the robot bodies, found {robot.body_names}")
        env_b = torch.arange(g, 2 * g, device=dev)
        bid = torch.tensor(body_ids, device=dev)
        masses = robot.data.body_mass.torch.clone()
        inert = robot.data.body_inertia.torch.clone()
        arm_mass = float(masses[0, bid].sum())
        robot.set_masses_index(masses=masses[env_b][:, bid] * args_cli.scale, body_ids=bid, env_ids=env_b)
        robot.set_inertias_index(inertias=inert[env_b][:, bid] * args_cli.scale, body_ids=bid, env_ids=env_b)
        print(f"arm links {[robot.body_names[i] for i in body_ids]}: {arm_mass:.2f} kg -> group B "
              f"{arm_mass * args_cli.scale:.2f} kg", flush=True)  # fmt: skip

        # the same cell motion in the three groups
        m = base.motion
        amp = torch.zeros(g, 6, device=dev)
        freq = torch.zeros(g, device=dev)
        for c, f in enumerate(CELLS):
            if f > 0:
                amp[c * k : (c + 1) * k] = torch.tensor(mdp.curriculum.BASE_AMPLITUDE[3], device=dev)
                freq[c * k : (c + 1) * k] = f
        phase = 2.0 * math.pi * torch.rand(g, 6, device=dev)
        m.a.zero_()
        m.w.zero_()
        for i in range(3):
            sl = slice(i * g, (i + 1) * g)
            m.a[sl, :, 0] = amp
            m.w[sl, :, 0] = 2.0 * math.pi * freq[:, None]
            m.phase[sl, :, 0] = phase
        base.keep_motion = True
        env.reset()

        dt = u.step_dt
        steps = int(round((args_cli.hold + args_cli.move) / dt))
        t_hold = int(round(args_cli.hold / dt))
        t_settle = int(round(args_cli.settle / dt))
        act = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
        tcp_w = torch.zeros(steps, n, 3, device=dev)
        err = torch.zeros(steps, n, device=dev)
        with torch.inference_mode():
            for s in range(steps):
                t = s * dt
                if s >= t_hold:
                    tm = t - args_cli.hold
                    act[:, 0] = 0.6 * math.sin(2 * math.pi * 0.5 * tm)
                    act[:, 1] = 0.6 * math.cos(2 * math.pi * 0.5 * tm)
                    act[:, 2] = 0.3 * math.sin(2 * math.pi * 0.25 * tm)
                env.step(act)
                bp, bq = arm.base_pose_w()
                tcp_b, _ = arm.tcp_pose_b()
                tcp_w[s] = bp + math_utils.quat_apply(bq, tcp_b) - u.scene.env_origins
                err[s] = (tcp_b - arm.pos_target).norm(dim=-1)

        def stats(x):  # (T, envs) -> RMS, max [mm]
            return round(float(x.pow(2).mean().sqrt()) * 1000, 3), round(float(x.max()) * 1000, 3)

        rows = []
        for c, f in enumerate(CELLS):
            ia = torch.arange(c * k, (c + 1) * k, device=dev)
            for phase_name, ts in (("hold", slice(t_settle, t_hold)), ("move", slice(t_hold + 15, steps))):
                d_ba = (tcp_w[ts][:, ia + g] - tcp_w[ts][:, ia]).norm(dim=-1)
                d_ca = (tcp_w[ts][:, ia + 2 * g] - tcp_w[ts][:, ia]).norm(dim=-1)
                rows.append({
                    "cell": "still" if f == 0 else f"C3 {f} Hz",
                    "phase": phase_name,
                    "tcp_diff_B_minus_A_mm": stats(d_ba),
                    "tcp_diff_C_minus_A_mm": stats(d_ca),
                    "tracking_A_mm": stats(err[ts][:, ia]),
                    "tracking_B_mm": stats(err[ts][:, ia + g]),
                })  # fmt: skip
        out = {"args": vars(args_cli), "arm_mass_kg": round(arm_mass, 3), "scale": args_cli.scale, "rows": rows}
        print(f"{'cell':12s} {'phase':5s} {'B-A rms/max':>16s} {'C-A rms/max':>16s} {'track A rms/max':>18s} "
              f"{'track B rms/max':>18s}  [mm]")  # fmt: skip

        def pair(v, nd):
            return f"{v[0]:.{nd}f} / {v[1]:.{nd}f}"

        for r in rows:
            cols = (pair(r["tcp_diff_B_minus_A_mm"], 3), pair(r["tcp_diff_C_minus_A_mm"], 3))
            cols += (pair(r["tracking_A_mm"], 2), pair(r["tracking_B_mm"], 2))
            print(f"{r['cell']:12s} {r['phase']:5s} {cols[0]:>16s} {cols[1]:>16s} {cols[2]:>18s} {cols[3]:>18s}")
        out_dir = os.path.join("outputs", "arm_mass", args_cli.name)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
