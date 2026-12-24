"""Evaluate a v2 grasp policy on the condition grid (design tex, "조건 격자" and "지표").

Every env plays one episode in one cell; all cells run in one batch (env i -> cell i // envs_per_cell). Cells: the
still base, then base frequency {0.2, 0.5, 1.0, 1.5, 2.0} Hz x amplitude {small, mid, big} (the curriculum's C1 / C2 /
C3 amplitude bounds on all six axes at once: heave 3 / 6 / 10 cm, roll and pitch 2 / 4 / 6 deg, ...), one sine per
axis at the cell frequency with a random phase, every episode starting inside that motion (the task's warm start;
``--ramp_start``: from a still base ramping in over 1 s, as the runs up to v2_teacher_d were trained and evaluated).
Training covers up to 1.5 Hz, so the 2 Hz
column is unseen. The drone drifts at the curriculum's C2 preset without gusts, T_hold = 1 s, and the measurement
errors and mass / COM randomization stay as in training.

Per cell: success rate with its 95 % Wilson interval, median closing error (grasp point from the TCP at the close
command; the error when the closing ends goes to the csv), contact speed (episodes that reached a contact), slip and
time of the close command, the gripper approach axis at the close command (angle from the world vertical / from the
drone axis: base tilt carried to the gripper, apart from position lag), and how the failures ended. Summary: A80
(share of the 15 moving cells at >= 80 % success) and f50 per amplitude (frequency where success falls below 50 %,
linear between grid points). Results go to
``outputs/eval/<name>/`` (cells.csv, summary.json) and the short table to stdout (paste it from the server).

``--drone_meas`` changes the actor's drone estimate at evaluation time only, to split a measured-input policy's gap to
the true-state one: ``no_view`` (marker never lost: no view geometry, no random misses), ``no_delay``, ``no_noise``
(white noise on position, rate and yaw), ``no_calib`` (hand-eye offset and yaw offset), ``perfect`` (all four). The
policy was trained with the errors, so a variant shows what that error costs this policy, not what a policy trained
without it would reach. The output name gets ``_<variant>``.

``--controller pid|mpc|mpc_grasp`` runs a gate 0 baseline of ``tasks/grasp_v2/baselines.py`` instead of a checkpoint
(the task needs the predictor slot), with ``--baseline_params key=value ...`` overriding ``BaselineCfg``.

Usage (from the repository root; on the server after ``source scripts/server/env.sh <gpu>``, add
``--kit_args "$DGR_KIT_ARGS"``):

    uv run --extra isaacsim python scripts/eval_v2.py --checkpoint logs/rsl_rl/<exp>/<run>/model_2999.pt \\
        --name teacher_b [--task DroneGraspRl-V2-Grasp-RB10-TrueObs] [--envs_per_cell 256] [--level L1|L2]
"""

import argparse
import contextlib
import csv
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

FREQS = (0.2, 0.5, 1.0, 1.5, 2.0)
AMPS = ("small", "mid", "big")
TRAIN_MAX_HZ = 1.5

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10")
parser.add_argument("--checkpoint", default=None, help="RSL-RL checkpoint (model_<it>.pt), for --controller policy")
parser.add_argument(
    "--controller",
    choices=("policy", "pid", "mpc", "mpc_grasp"),
    default="policy",
    help="the checkpoint's policy or a gate 0 baseline of tasks/grasp_v2/baselines.py: (1) pid, (3) mpc, "
    "(3+) mpc_grasp",
)
parser.add_argument(
    "--baseline_params",
    nargs="*",
    default=[],
    metavar="KEY=VALUE",
    help="BaselineCfg overrides for a baseline controller, e.g. kp=3 r_c=0.015",
)
parser.add_argument("--name", default=None, help="output folder under outputs/eval (default: checkpoint run name)")
parser.add_argument("--envs_per_cell", type=int, default=256)
parser.add_argument("--level", choices=("mixed", "L1", "L2"), default="mixed", help="base input level")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument(
    "--ramp_start",
    action="store_true",
    help="start episodes from a still base that ramps in over 1 s (as before the warm start; runs up to v2_teacher_d "
    "trained this way) instead of the task's warm start",
)
parser.add_argument(
    "--grasp_point",
    choices=("pad", "waist"),
    default="pad",
    help="grasp point (TCP target, also what the drone estimate measures): 'pad' the task's, 7.8 mm under the waist "
    "middle (env_cfg.PAD_ABOVE_TCP, from v2_teacher_e on); 'waist' the waist middle the runs up to v2_teacher_d were "
    "trained with",
)
parser.add_argument(
    "--gripped_push_end",
    action="store_true",
    help="drone_pushed_gripped ends the episode, as in the runs up to v2_teacher_d (from v2_teacher_e on the task only "
    "logs it: how the episodes it would cut end, one more line at the end)",
)
parser.add_argument("--gripped_push_log", action="store_true", help="the default now (kept for old commands)")
parser.add_argument(
    "--arm",
    nargs="*",
    default=[],
    help="arm action (TcpIncrementActionCfg) overrides key=value, e.g. leash_mode=cap ik_seed=goal",
)
parser.add_argument(
    "--drone_yaw",
    type=float,
    default=None,
    help="drone yaw at the reset uniform in +-DEG about the vertical (task default: none); pair with --arm "
    "yaw_follow=True for the yaw rule layer",
)
parser.add_argument(
    "--start_region",
    choices=("task", "v2"),
    default="task",
    help="'v2': drone start box 15 cm farther out with its start pose and workspace box (env_cfg.use_start_region_v2, "
    "reach map)",
)
parser.add_argument(
    "--no_future",
    action="store_true",
    help="drop the predictor slot terms from the actor and critic, for checkpoints trained before them (runs up to "
    "v2_teacher_d)",
)
parser.add_argument(
    "--drone_meas",
    choices=("default", "no_view", "no_delay", "no_noise", "no_calib", "perfect"),
    default="default",
    help="evaluation-time change of the drone estimate (see the module docstring)",
)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


# drone_estimate params per --drone_meas variant (sensors.drone_estimate argument names)
DRONE_MEAS = {
    "no_view": {
        "view_depth": (-100.0, 100.0),
        "view_max_angle": math.pi,
        "view_margin_px": -1.0e6,
        "drop_prob": (0.0, 0.0),
    },
    "no_delay": {"delay": (0.0, 0.0)},
    "no_noise": {"noise_scale": (0.0, 0.0), "vel_noise": (0.0, 0.0), "vel_noise_r": 0.0, "yaw_noise": (0.0, 0.0)},
    "no_calib": {"calib_pos": 0.0, "calib_rot": 0.0, "yaw_offset": 0.0},
}
DRONE_MEAS["perfect"] = {k: v for d in DRONE_MEAS.values() for k, v in d.items()}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def median(x: torch.Tensor) -> float:
    x = x[~torch.isnan(x)]
    return float(x.median()) if x.numel() else float("nan")


def f50(rates: list[float]) -> float:
    """First frequency where the success rate falls below 50 % (linear between grid points); inf if never."""
    if rates[0] < 0.5:
        return FREQS[0]
    for i in range(1, len(FREQS)):
        if rates[i] < 0.5:
            r0, r1 = rates[i - 1], rates[i]
            return FREQS[i - 1] + (r0 - 0.5) / (r0 - r1) * (FREQS[i] - FREQS[i - 1])
    return math.inf


def main():
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )

    from drone_grasp_rl.tasks.grasp_v2 import mdp

    cells = [("still", 0.0)] + [(a, f) for a in AMPS for f in FREQS]
    k = args_cli.envs_per_cell
    n = k * len(cells)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = n
    env_cfg.seed = args_cli.seed
    env_cfg.curriculum.level.params["fixed_level"] = 2  # drone drift preset, no gusts, T_hold 1 s; base set below
    if hasattr(env_cfg.observations.policy, "base"):
        env_cfg.observations.policy.base.params["l2_prob"] = {"mixed": 0.5, "L1": 0.0, "L2": 1.0}[args_cli.level]
    if args_cli.ramp_start:
        env_cfg.actions.base_motion.warm_start = False
    if args_cli.gripped_push_end:
        from isaaclab.managers import TerminationTermCfg as DoneTerm

        env_cfg.terminations.drone_pushed_gripped = DoneTerm(func=mdp.drone_pushed, params={"stage": "gripped"})
    gp_log = env_cfg.terminations.drone_pushed_gripped is None  # log how the episodes it would cut end
    for kv in args_cli.arm:
        key, val = kv.split("=", 1)
        old = getattr(env_cfg.actions.arm_action, key)
        setattr(env_cfg.actions.arm_action, key, val == "True" if isinstance(old, bool) else type(old)(val))
    if args_cli.drone_yaw is not None:
        y = math.radians(args_cli.drone_yaw)
        env_cfg.events.reset_drone.params["yaw_range"] = (-y, y)
    if args_cli.start_region == "v2":
        from drone_grasp_rl.tasks.grasp_v2.env_cfg import use_start_region_v2

        use_start_region_v2(env_cfg)
    if args_cli.grasp_point == "waist":
        from drone_grasp_rl.tasks.grasp_v2.env_cfg import PAD_ABOVE_TCP, SPRY_GRASP_OFFSET

        waist = (SPRY_GRASP_OFFSET[0], SPRY_GRASP_OFFSET[1], SPRY_GRASP_OFFSET[2] + PAD_ABOVE_TCP)
        env_cfg.terminations.grasp_success.params["grasp_offset"] = waist
        env_cfg.events.reset_drone.params["grasp_offset"] = waist
    if args_cli.no_future:
        if args_cli.controller != "policy":
            raise SystemExit("the baselines read the predictor slot; drop --no_future")
        env_cfg.observations.policy.future = None
        env_cfg.observations.critic.true_future = None
    if args_cli.drone_meas != "default":
        if not hasattr(env_cfg.observations.policy, "drone"):
            raise SystemExit(f"--drone_meas needs a task with a measured drone estimate, not {args_cli.task}")
        env_cfg.observations.policy.drone.params.update(DRONE_MEAS[args_cli.drone_meas])
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    if args_cli.controller == "policy":
        if args_cli.checkpoint is None:
            raise SystemExit("--checkpoint is needed for --controller policy")
        name = args_cli.name or os.path.basename(os.path.dirname(os.path.abspath(args_cli.checkpoint)))
    else:
        name = args_cli.name or "_".join(["baseline", args_cli.controller] + args_cli.baseline_params)
    if args_cli.drone_meas != "default":
        name = f"{name}_{args_cli.drone_meas}"
    if args_cli.ramp_start:
        name = f"{name}_ramp"
    if args_cli.gripped_push_end:
        name = f"{name}_gpend"
    if args_cli.start_region != "task":
        name = f"{name}_start{args_cli.start_region}"
    if args_cli.drone_yaw is not None:
        name = f"{name}_yaw{args_cli.drone_yaw:g}"
    for kv in args_cli.arm:
        name = f"{name}_{kv.replace('=', '-')}"
    if args_cli.grasp_point == "waist":
        name = f"{name}_waistgp"
    out_dir = os.path.join("outputs", "eval", name)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(env.close)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        u = env.unwrapped
        dev = u.device
        if args_cli.controller == "policy":
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=dev)
        else:
            from drone_grasp_rl.tasks.grasp_v2.baselines import BASELINES, BaselineCfg

            bcfg = BaselineCfg()
            for kv in args_cli.baseline_params:
                key, val = kv.split("=", 1)
                setattr(bcfg, key, type(getattr(bcfg, key))(val))
            policy = BASELINES[args_cli.controller](u, bcfg)

        # cell motion: one sine per axis at the cell frequency, the level's full amplitude bound, random phases
        base = u.action_manager.get_term("base_motion")
        m = base.motion
        amp = torch.zeros(n, 6, device=dev)
        freq = torch.zeros(n, device=dev)
        level_of = {"small": 1, "mid": 2, "big": 3}
        for c, (a, f) in enumerate(cells):
            if a != "still":
                amp[c * k : (c + 1) * k] = torch.tensor(mdp.curriculum.BASE_AMPLITUDE[level_of[a]], device=dev)
                freq[c * k : (c + 1) * k] = f
        m.a.zero_()
        m.a[:, :, 0] = amp
        m.w.zero_()
        m.w[:, :, 0] = 2.0 * math.pi * freq[:, None]
        m.phase[:, :, 0] = 2.0 * math.pi * torch.rand(n, 6, device=dev)
        # restart every env inside its cell motion (the reset keeps these sines; with the task's warm start the
        # platform starts moving, else it ramps in from rest)
        base.keep_motion = True
        env.reset()

        judge = mdp.get_judge(u)
        tm = u.termination_manager
        names = list(tm.active_terms)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        rec = {
            key: torch.zeros(n, device=dev)
            for key in ("success", "close_error", "close_end_error", "contact_speed", "slip", "t_close", "closed")
            + ("tilt_w", "tilt_d", "hold_world_max", "hold_world_med", "hold_pivot_max", "hold_pivot_med")
        }
        end_term = torch.full((n,), -1, dtype=torch.long, device=dev)
        fail_reason = torch.zeros(n, dtype=torch.long, device=dev)
        held_tilt = mdp.HeldTilt(u)
        gp_flag = torch.zeros(n, dtype=torch.bool, device=dev)  # gp_log: the gripped push condition was met
        heave = torch.zeros(n, device=dev)  # peak commanded heave per env (shows the cell motion took effect)
        obs = env.get_observations()
        max_steps = int(u.max_episode_length) + 5
        with torch.inference_mode():
            for _ in range(max_steps):
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                held_tilt.update(dones)
                heave = torch.where(done, heave, torch.maximum(heave, base.command[:, 2].abs()))
                new = dones.bool() & ~done
                if gp_log:  # this episode's state (envs ended now were reset already)
                    gp_flag |= mdp.drone_pushed(u, stage="gripped") & ~done & ~dones.bool()
                if bool(new.any()):
                    ids = new.nonzero().flatten()
                    rec["success"][ids] = (judge.last_phase[ids] == mdp.SUCCESS).float()
                    rec["close_error"][ids] = judge.last_dist_close[ids]
                    rec["close_end_error"][ids] = judge.last_close_error[ids]
                    rec["contact_speed"][ids] = judge.last_contact_speed[ids]
                    rec["slip"][ids] = judge.last_slip[ids]
                    rec["t_close"][ids] = judge.last_t_close[ids]
                    rec["closed"][ids] = (judge.last_t_close[ids] > 0).float()
                    rec["tilt_w"][ids] = judge.last_tilt_close[ids, 0]
                    rec["tilt_d"][ids] = judge.last_tilt_close[ids, 1]
                    ht = held_tilt.pop(ids)
                    for key in ("world_max", "world_med", "pivot_max", "pivot_med"):
                        rec[f"hold_{key}"][ids] = ht[key]
                    fail_reason[ids] = judge.last_fail_reason[ids]
                    for t_i, t in enumerate(names):
                        hit = tm.get_term(t)[ids].bool() & (end_term[ids] < 0)
                        end_term[ids[hit]] = t_i
                    done |= new
                if bool(done.all()):
                    break

        rows = []
        print(
            f"\n==== eval_v2 {name} ({args_cli.task}, level {args_cli.level}, drone estimate {args_cli.drone_meas}, "
            f"start {'warm' if env_cfg.actions.base_motion.warm_start else 'ramp'}, "
            f"{k} episodes per cell) ===="
        )
        head = ("cell", "z cm", "succ %", "95% CI", "e_c mm", "v_c cm/s", "t_cl s", "tilt w/d deg")
        print("{:12s} {:>5s} {:>7s} {:>13s} {:>7s} {:>8s} {:>6s} {:>12s}  ends".format(*head))
        rate = {}
        for c, (a, f) in enumerate(cells):
            sl = slice(c * k, (c + 1) * k)
            fin = done[sl]
            s = rec["success"][sl][fin]
            closed = rec["closed"][sl][fin] > 0
            succ = s > 0
            ns, nf = int(succ.sum()), int(fin.sum())
            lo, hi = wilson(ns, nf)
            et = end_term[sl][fin]
            ends = {names[i]: int((et == i).sum()) for i in range(len(names)) if int((et == i).sum())}
            ends.pop("grasp_success", None)
            if int((~fin).sum()):
                ends["unfinished"] = int((~fin).sum())
            row = {
                "amplitude": a,
                "freq_hz": f,
                "unseen": f > TRAIN_MAX_HZ,
                "episodes": nf,
                "success": ns,
                "success_rate": ns / max(nf, 1),
                "ci_lo": lo,
                "ci_hi": hi,
                "close_error_mm": median(rec["close_error"][sl][fin][closed]) * 1000,
                "close_end_error_mm": median(
                    rec["close_end_error"][sl][fin][closed & (rec["close_end_error"][sl][fin] > 0)]
                )
                * 1000,
                "contact_speed_cms": median(rec["contact_speed"][sl][fin][closed & (rec["contact_speed"][sl][fin] > 0)])
                * 100,
                "slip_mm": median(rec["slip"][sl][fin][succ]) * 1000,
                "t_close_s": median(rec["t_close"][sl][fin][closed]),
                "tilt_world_deg": math.degrees(median(rec["tilt_w"][sl][fin][closed])),
                "tilt_drone_deg": math.degrees(median(rec["tilt_d"][sl][fin][closed])),
                # held drone (successes, motors off): per-episode max / median over the hold, median over episodes
                "held_world_max_deg": math.degrees(median(rec["hold_world_max"][sl][fin][succ])),
                "held_world_med_deg": math.degrees(median(rec["hold_world_med"][sl][fin][succ])),
                "held_pivot_max_deg": math.degrees(median(rec["hold_pivot_max"][sl][fin][succ])),
                "held_pivot_med_deg": math.degrees(median(rec["hold_pivot_med"][sl][fin][succ])),
                "peak_heave_cm": float(heave[sl].max()) * 100,
                "ends": ends,
            }
            rows.append(row)
            rate[(a, f)] = row["success_rate"]
            label = "still" if a == "still" else f"{a} {f:.1f}Hz" + ("*" if f > TRAIN_MAX_HZ else "")
            top = ", ".join(f"{t} {v}" for t, v in sorted(ends.items(), key=lambda x: -x[1])[:3])
            print(
                f"{label:12s} {row['peak_heave_cm']:5.1f} {row['success_rate'] * 100:7.1f} "
                f"[{lo * 100:5.1f},{hi * 100:5.1f}] {row['close_error_mm']:7.1f} "
                f"{row['contact_speed_cms']:8.1f} {row['t_close_s']:6.2f} "
                f"{row['tilt_world_deg']:5.1f} /{row['tilt_drone_deg']:5.1f}  {top}"
            )
        print(
            "held drone, successes, motors off (median over episodes of each hold's max / median) [deg]: "
            + "; ".join(
                ("still" if r["amplitude"] == "still" else f"{r['amplitude']} {r['freq_hz']:.1f}")
                + f" tilt {r['held_world_max_deg']:.1f}/{r['held_world_med_deg']:.1f}"
                f" pivot {r['held_pivot_max_deg']:.1f}/{r['held_pivot_med_deg']:.1f}"
                for r in rows
            )
        )
        moving = [rate[(a, f)] for a in AMPS for f in FREQS]
        a80 = sum(r >= 0.8 for r in moving) / len(moving)
        f50s = {a: f50([rate[(a, f)] for f in FREQS]) for a in AMPS}
        total_ends = {}
        for row in rows:
            for t, v in row["ends"].items():
                total_ends[t] = total_ends.get(t, 0) + v
        fr = fail_reason[done & (rec["closed"] > 0) & (rec["success"] == 0)]
        judge_fails = {
            r: int((fr == i).sum()) for i, r in enumerate(("none", "missed", "timeout", "slip", "opened")) if i > 0
        }
        summary = {
            "checkpoint": os.path.abspath(args_cli.checkpoint) if args_cli.checkpoint else None,
            "controller": args_cli.controller,
            "baseline_params": args_cli.baseline_params,
            "task": args_cli.task,
            "level": args_cli.level,
            "episodes_per_cell": k,
            "A80": a80,
            "f50_hz": f50s,
            "success_seen": sum(rate[(a, f)] for a in AMPS for f in FREQS if f <= TRAIN_MAX_HZ)
            / sum(1 for f in FREQS if f <= TRAIN_MAX_HZ)
            / len(AMPS),
            "success_unseen": sum(rate[(a, f)] for a in AMPS for f in FREQS if f > TRAIN_MAX_HZ)
            / sum(1 for f in FREQS if f > TRAIN_MAX_HZ)
            / len(AMPS),
            "failure_ends": total_ends,
            "judge_failures_after_close": judge_fails,
        }
        print(
            f"A80 {a80 * 100:.0f} % of 15 moving cells; f50 "
            + ", ".join(
                f"{a} >2.0 Hz" if not math.isfinite(v) else (f"{a} <=0.2 Hz" if v <= FREQS[0] else f"{a} {v:.2f} Hz")
                for a, v in f50s.items()
            )
            + f"; mean success seen {summary['success_seen'] * 100:.1f} %, unseen (2 Hz, *) "
            f"{summary['success_unseen'] * 100:.1f} %"
        )
        print(f"failure ends: {total_ends}; judge failures after the close: {judge_fails}")
        if gp_log:
            gp = gp_flag & done
            gp_succ = int((gp & (rec["success"] > 0)).sum())
            gp_fr = fail_reason[gp & (rec["success"] == 0)]
            gp_judge = {
                r: int((gp_fr == i).sum()) for i, r in enumerate(("none", "missed", "timeout", "slip", "opened")) if i
            }
            gp_ends = {names[i]: int((end_term[gp] == i).sum()) for i in range(len(names)) if (end_term[gp] == i).any()}
            gp_ok = gp & (rec["success"] > 0)
            per_cell = {}
            for c, (a, f) in enumerate(cells):
                sl = slice(c * k, (c + 1) * k)
                if int(gp[sl].sum()):
                    per_cell["still" if a == "still" else f"{a} {f}Hz"] = f"{int(gp_ok[sl].sum())}/{int(gp[sl].sum())}"
            print(
                f"gripped push (log only): {int(gp.sum())} episodes met it, {gp_succ} of them succeeded; their ends "
                f"{gp_ends}; judge failures among them {gp_judge}; succeeded/met per cell {per_cell}"
            )
            summary["gripped_push_log"] = {
                "met": int(gp.sum()),
                "succeeded": gp_succ,
                "ends": gp_ends,
                "judge_failures": gp_judge,
                "per_cell": per_cell,
            }
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "cells.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for row in rows:
                w.writerow({**row, "ends": json.dumps(row["ends"])})
        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"saved {out_dir}/cells.csv, summary.json", flush=True)


if __name__ == "__main__":
    main()
