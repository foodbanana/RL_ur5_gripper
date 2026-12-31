"""Fixed-budget tuning of a gate 0 baseline (design: the baselines get a recorded tuning budget, reported in the
appendix). Random search over ``BaselineCfg`` parameters and option (a) (``stabilize``), each trial one
``scripts/eval_v2.py --grid train`` run: the still cell and the moving cells up to 1.5 Hz (the training conditions; no
2 Hz, no evaluation-only conditions), ``--envs_per_cell`` episodes each, tuning seed ``--seed``. Selection metric: mean
success over those 13 cells. Trial 0 is the current defaults. Every trial is appended to
``outputs/tune_baselines/<name>/trials.jsonl`` (a rerun continues after the trials already there); the best is printed.
Evaluate the chosen values afterwards on the full grid with another seed (selection bias): ``--confirm`` runs the
defaults and ``best.json`` on all 16 cells with ``--confirm_seed`` and ``--confirm_envs`` per cell and writes
``confirm.json`` (no new trials).

Fixed (not tuned): ``t_c`` (finger travel, measured) and ``alpha`` (arm response, identified).

Usage (from the repository root; on the server after ``source scripts/server/env.sh <gpu>``, add
``--kit_args "$DGR_KIT_ARGS"``):
    uv run --no-sync python scripts/tune_baselines.py --controller mpc_grasp --trials 40
    uv run --no-sync python scripts/tune_baselines.py --controller mpc_grasp --confirm
    # main-experiment input model (9 rad/s^2, L2 with the IMU heave and yaw), same draws as before (--search_seed 0):
    uv run --no-sync python scripts/tune_baselines.py --controller mpc_grasp --name mpc_grasp_stab-yaw_a9_imu \\
        --arm_extra joint_acc_limit=9.0 --hydra_extra env.observations.policy.base.params.l2_imu=true
    # with the drone-motion option of the MPCs (review B1): the same draws plus its two parameters from a stream of
    # their own (trial i = trial i of the run without --vel + vel_decay, vel_tau); trial 0 and the confirm default
    # add VEL_DEFAULT
    uv run --no-sync python scripts/tune_baselines.py --controller mpc_grasp --vel \\
        --name mpc_grasp_vel_stab-yaw_a9_imu_hold --arm_extra joint_acc_limit=9.0 \\
        --hydra_extra env.observations.policy.base.params.l2_imu=true \\
        env.terminations.grasp_success.params.stall_speed=1000.0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time

# (low, high, kind): "log" log-uniform, "lin" uniform, "int" integer, "bool"
COMMON = {
    "below": (0.05, 0.12, "lin"),
    "r_xy": (0.008, 0.02, "log"),
    "r_z": (0.02, 0.05, "log"),
    "rise_time": (0.15, 0.6, "log"),
    "r_c": (0.008, 0.02, "log"),
    "k_steps": (1, 5, "int"),
    "v_max": (0.03, 0.10, "log"),
}
SPACES = {
    "pid": {**COMMON, "kp": (2.0, 8.0, "log"), "ki": (0.0, 1.5, "lin"), "kd": (0.0, 0.3, "lin")},
    "mpc": {**COMMON, "horizon": (0.3, 1.0, "lin"), "w_u": (0.005, 0.08, "log"), "w_du": (0.01, 0.2, "log")},
}
SPACES["mpc_grasp"] = {
    **SPACES["mpc"],
    "window_weight": (3.0, 30.0, "log"),
    "window": (0.15, 0.5, "lin"),
    "w_v": (0.03, 0.3, "log"),
    "t_star_max": (0.2, 0.8, "lin"),
}
# drone-motion option (BaselineCfg.vel_decay > 0): extrapolation time constant from near off (30 ms: at most 3 mm at
# 10 cm/s) to about a constant velocity over the plan, and the velocity filter
VEL_SPACE = {"vel_decay": (0.03, 1.5, "log"), "vel_tau": (0.03, 0.5, "log")}
VEL_DEFAULT = {"vel_decay": 0.3}  # trial 0 and the confirm default with --vel (vel_tau keeps its default 0.15 s)
VEL_SEED_OFFSET = 1000  # the option's draws: random.Random(search_seed + this), so the other draws stay as without

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--controller", choices=tuple(SPACES), required=True)
parser.add_argument("--vel", action="store_true", help="also tune the drone-motion option (VEL_SPACE)")
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw")
parser.add_argument("--trials", type=int, default=40, help="random trials after trial 0 (the defaults)")
parser.add_argument("--envs_per_cell", type=int, default=64)
parser.add_argument("--seed", type=int, default=1, help="evaluation seed of every trial")
parser.add_argument("--search_seed", type=int, default=0, help="seed of the parameter draws")
parser.add_argument("--name", default=None, help="default: <controller>_<task suffix>")
parser.add_argument("--kit_args", default=None)
parser.add_argument("--confirm", action="store_true", help="evaluate the defaults and best.json on the full grid")
parser.add_argument("--confirm_seed", type=int, default=2)
parser.add_argument("--confirm_envs", type=int, default=256)
parser.add_argument(
    "--arm_extra", nargs="*", default=[], help="more eval_v2 --arm overrides for every trial, e.g. joint_acc_limit=9.0"
)
parser.add_argument(
    "--hydra_extra",
    nargs="*",
    default=[],
    help="hydra overrides for every trial (placed before --arm), e.g. env.observations.policy.base.params.l2_imu=true",
)
args = parser.parse_args()


def draw(rng: random.Random, space: dict, stabilize: bool = True) -> dict:
    out = {}
    for key, (lo, hi, kind) in space.items():
        if kind == "log":
            out[key] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        elif kind == "int":
            out[key] = rng.randint(lo, hi)
        else:
            out[key] = rng.uniform(lo, hi)
    if stabilize:
        out["stabilize"] = rng.random() < 0.5
    return out


def eval_cmd(params: dict, grid: str, envs: int, seed: int, name: str) -> list[str]:
    bp = [f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items() if k != "stabilize"]
    cmd = [sys.executable, "scripts/eval_v2.py", "--controller", args.controller, "--task", args.task]
    cmd += ["--grid", grid, "--envs_per_cell", str(envs), "--seed", str(seed), "--name", name]
    # hydra overrides before the list options: eval_v2 --baseline_params and --arm take the rest of their run of words
    cmd += list(args.hydra_extra)
    if bp:
        cmd += ["--baseline_params", *bp]
    cmd += ["--arm", f"stabilize={params.get('stabilize', False)}", *args.arm_extra]
    if args.kit_args:
        cmd += ["--kit_args", args.kit_args]
    return cmd


def confirm(out_dir: str) -> None:
    with open(os.path.join(out_dir, "best.json")) as fh:
        best = json.load(fh)
    res = {}
    default = {"stabilize": False, **(VEL_DEFAULT if args.vel else {})}
    for label, params in (("default", default), ("best", best["params"])):
        name = f"tune/{os.path.basename(out_dir)}/confirm_{label}_s{args.confirm_seed}"
        out = subprocess.run(
            eval_cmd(params, "full", args.confirm_envs, args.confirm_seed, name), capture_output=True, text=True
        )
        m = re.search(r"mean success seen ([0-9.]+) %, unseen \(2 Hz, \*\) ([0-9.]+) %", out.stdout)
        a80 = re.search(r"A80 ([0-9.]+) %", out.stdout)
        if m is None:
            print(f"{label}: failed (exit {out.returncode}); last output:\n{(out.stdout + out.stderr)[-1500:]}")
            continue
        res[label] = {
            "params": params,
            "seen": float(m.group(1)) / 100.0,
            "unseen": float(m.group(2)) / 100.0,
            "a80": float(a80.group(1)) / 100.0 if a80 else None,
            "eval": f"outputs/eval/{name}*",
        }
        print(f"{args.controller} {label}: seen {m.group(1)} %, unseen {m.group(2)} % (seed {args.confirm_seed})")
    with open(os.path.join(out_dir, "confirm.json"), "w") as fh:
        json.dump({"seed": args.confirm_seed, "envs_per_cell": args.confirm_envs, **res}, fh, indent=1)


def run_trial(i: int, params: dict, out_dir: str) -> float | None:
    cmd = eval_cmd(params, "train", args.envs_per_cell, args.seed, f"tune/{os.path.basename(out_dir)}/t{i:03d}")
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"mean success over the \d+ training cells ([0-9.]+) %", res.stdout)
    if m is None:
        print(f"trial {i}: failed (exit {res.returncode}); last output:\n{(res.stdout + res.stderr)[-1500:]}")
        return None
    print(f"trial {i}: {float(m.group(1)):.1f} % ({time.time() - t0:.0f} s) {params}", flush=True)
    return float(m.group(1)) / 100.0


def main():
    space = SPACES[args.controller]
    name = args.name or f"{args.controller}_{args.task.split('RB10')[-1].strip('-').lower() or 'base'}"
    out_dir = os.path.join("outputs", "tune_baselines", name)
    os.makedirs(out_dir, exist_ok=True)
    if args.confirm:
        confirm(out_dir)
        return
    path = os.path.join(out_dir, "trials.jsonl")
    done = []
    if os.path.exists(path):
        with open(path) as fh:
            done = [json.loads(line) for line in fh if line.strip()]
    rng = random.Random(args.search_seed)
    draws = [{"stabilize": False}] + [draw(rng, space) for _ in range(args.trials)]  # trial 0: the defaults
    if args.vel:
        rng_v = random.Random(args.search_seed + VEL_SEED_OFFSET)
        draws[0].update(VEL_DEFAULT)
        for d in draws[1:]:
            d.update(draw(rng_v, VEL_SPACE, stabilize=False))
        space = {**space, **VEL_SPACE}
    with open(os.path.join(out_dir, "space.json"), "w") as fh:
        json.dump({"controller": args.controller, "task": args.task, "space": space, "args": vars(args)}, fh, indent=1)
    for i, params in enumerate(draws):
        if i < len(done):
            continue
        score = run_trial(i, params, out_dir)
        with open(path, "a") as fh:
            fh.write(json.dumps({"trial": i, "params": params, "mean_success": score}) + "\n")
        done.append({"trial": i, "params": params, "mean_success": score})
    ok = [d for d in done if d["mean_success"] is not None]
    ok.sort(key=lambda d: -d["mean_success"])
    print(f"\n{args.controller}: {len(ok)} of {len(done)} trials ran; default {done[0]['mean_success']}")
    for d in ok[:5]:
        print(f"  trial {d['trial']}: {d['mean_success'] * 100:.1f} %  {d['params']}")
    with open(os.path.join(out_dir, "best.json"), "w") as fh:
        json.dump(ok[0] if ok else {}, fh, indent=1)


if __name__ == "__main__":
    main()
