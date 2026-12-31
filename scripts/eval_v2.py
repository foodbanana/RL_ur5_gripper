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
from drone_grasp_rl.assets.arms import RB10_1300E_RATED_TORQUE

FREQS = (0.2, 0.5, 1.0, 1.5, 2.0)
AMPS = ("small", "mid", "big")
TRAIN_MAX_HZ = 1.5
# one-axis sweeps (design "한 축 스윕", "예측 오차 개입"): levels, unit shown in the table
SWEEPS = {
    "delay": ((0.0, 0.04, 0.08, 0.12), "s", "marker estimate delay"),
    "loss": ((0.0, 0.25, 0.5, 1.0), "s", "forced marker loss starting 0.2-0.5 s into the episode"),
    "drift": ((0.01, 0.02, 0.04), "m", "drone hover drift std, horizontal (vertical half)"),
    "pred_noise": ((0.0, 0.01, 0.02, 0.04, 0.08), "m", "predicted base position noise std at tau = 1.5 s"),
    "pred_bias": ((0.0, 0.01, 0.02, 0.04, 0.08), "m", "predicted base position bias at tau = 1.5 s"),
    "pred_scale": ((0.5, 0.75, 1.0, 1.25, 1.5), "x", "predicted base motion scale"),
    "pred_delay": ((0, 1, 2, 3), "steps", "forecast delay in policy steps (33 ms each)"),
    "pred_hold": ((0.0, 1.0), "x", "forecast scale 0 (the base pose of now at every tau: no forecast) and 1"),
    "pred_rbias": ((0.0, 2.0, 4.0, 8.0, 16.0), "deg", "predicted base roll / pitch / yaw bias at tau = 1.5 s"),
}
TRACK_T0 = 3.0  # tracking test: error statistics from this episode time on [s]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10")
parser.add_argument("--checkpoint", default=None, help="RSL-RL checkpoint (model_<it>.pt), for --controller policy")
parser.add_argument(
    "--agent",
    default="rsl_rl_cfg_entry_point",
    help="agent entry point of the task (students: rsl_rl_attn_cfg_entry_point for candidate 1); a distilled "
    "student checkpoint is evaluated with its student model (it acts)",
)
parser.add_argument(
    "--controller",
    choices=("policy", "pid", "mpc", "mpc_grasp", "mpc_grasp_explore", "mpc_grasp_q"),
    default="policy",
    help="the checkpoint's policy or a gate 0 baseline of tasks/grasp_v2/baselines.py: (1) pid, (3) mpc, "
    "(3+) mpc_grasp; for M: mpc_grasp_explore (data for Q), mpc_grasp_q ((3+) closing by Q, q_path=...)",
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
    "--sweep",
    choices=tuple(SWEEPS),
    default=None,
    help="one-axis sweep at --ref_cell instead of the grid: one cell per level (see SWEEPS); pred_* change the "
    "predictor slot's forecast (policy and baselines alike)",
)
parser.add_argument(
    "--grid",
    choices=("full", "train"),
    default="full",
    help="'train': only the still cell and the moving cells up to 1.5 Hz (baseline tuning, scripts/tune_baselines.py)",
)
parser.add_argument(
    "--motion",
    choices=("sine", "narrowband", "replay"),
    default="sine",
    help="unseen base motion (design '처음 보는 운동'): 'narrowband' 12 sines in +-15 %% of each cell's frequency "
    "(random amplitudes and phases, scaled per axis to the sine cell's peak over the episode); 'replay' the recorded "
    "ship roll / pitch / yaw of the replay's test split at each amplitude's peak, no translation (cells: small / mid / "
    "big)",
)
parser.add_argument(
    "--record_close",
    default=None,
    help="save the grasp quality inputs (tasks/grasp_v2/quality.py) at each close command with the episode's outcome "
    "to this .npz (data for Q of M; use --controller mpc_grasp_explore)",
)
parser.add_argument(
    "--record_episodes",
    default=None,
    help="save every episode's end term, success, close flag and true yaw error at the close command [rad, nan if it "
    "never closed] with its cell to this .npz",
)
parser.add_argument("--ref_cell", default="mid:0.5", help="sweep reference cell amplitude:freq (default mid:0.5)")
parser.add_argument(
    "--tilt_limit_deg",
    type=float,
    default=15.0,
    help="held drone world tilt limit X (user, 2026-12-25): also report success with the tilt <= X throughout the hold",
)
parser.add_argument(
    "--hold_time",
    type=float,
    default=None,
    help="evaluation-only longer hold T_hold [s] (trained: 1 s); the episode is extended by the extra time. After "
    "--hold_policy_s of the hold the arm gets zero increments and the close command (a rest-frame hold, standing in "
    "for a post-grasp hold mode). Reports the share still held at --hold_marks",
)
parser.add_argument(
    "--gru_probe",
    choices=("none", "zero", "shuffle"),
    default="none",
    help="recurrent-state probe for learned policies (2026-12-31): before every policy step set the hidden state of "
    "each RNN in the policy to zero ('zero') or to that of a random other environment ('shuffle', a new permutation "
    "each step), so the recurrence sees the current input but no memory of its own episode",
)
parser.add_argument("--hold_policy_s", type=float, default=1.0)
parser.add_argument("--hold_marks", type=float, nargs="*", default=[1.0, 3.0, 5.0])
parser.add_argument(
    "--track",
    action="store_true",
    help="layer-1 tracking test on the grid: the gripper never closes, drone drift off, no ending but the time limit; "
    "TCP-to-grasp-point error RMS "
    "/ max, share within 12 mm, attenuation r (error fluctuation over the grasp point's motion in the base frame) and "
    f"the TCP's phase lag at the cell frequency, from {TRACK_T0:g} s on",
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


def phase_stats(ph: torch.Tensor) -> dict:
    """Spread of the base heave phase at the close command: mean resultant length R (1: always the same phase, 0:
    uniform) and the mean phase [deg] (0: heave at its middle going up, 90: at its top)."""
    ph = ph[~torch.isnan(ph)]
    if ph.numel() == 0:
        return {"close_phase_R": float("nan"), "close_phase_deg": float("nan"), "close_phase_n": 0}
    z = torch.complex(torch.cos(ph), torch.sin(ph)).mean()
    return {
        "close_phase_R": float(z.abs()),
        "close_phase_deg": math.degrees(float(torch.angle(z))),
        "close_phase_n": int(ph.numel()),
    }


def _save(rows: list[dict], summary: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({**row, "ends": json.dumps(row["ends"])} if "ends" in row else row)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"saved {out_dir}/cells.csv, summary.json", flush=True)


def report_sweep(rows, rate, levels, k, args_cli, name, out_dir) -> None:
    """Success curve over the sweep levels and its mean (the area under the curve over the level index)."""
    lv, unit, what = SWEEPS[args_cli.sweep]
    curve = [rate[c] for c in range(len(levels))]
    auc = sum(curve) / len(curve)
    print(
        f"sweep {args_cli.sweep} ({what}) at {args_cli.ref_cell}: "
        + ", ".join(f"{v:g} {unit} {r * 100:.1f} %" for v, r in zip(levels, curve, strict=True))
        + f"; mean over levels {auc * 100:.1f} %"
    )
    summary = {
        "checkpoint": os.path.abspath(args_cli.checkpoint) if args_cli.checkpoint else None,
        "controller": args_cli.controller,
        "task": args_cli.task,
        "level": args_cli.level,
        "episodes_per_cell": k,
        "sweep": args_cli.sweep,
        "ref_cell": args_cli.ref_cell,
        "levels": list(levels),
        "success": curve,
        "mean_over_levels": auc,
    }
    _save(rows, summary, out_dir)


def report_track(trk, cells, k, dt, name, out_dir, args_cli) -> None:
    """Layer-1 tracking statistics per env, medians per cell (envs whose episode covered at least half the window)."""
    ok = trk["ok"].float()  # (T, N)
    cnt = ok.sum(0).clamp(min=1.0)
    t_n = ok.shape[0]
    e, g, tcp = trk["e"], trk["g"], trk["tcp"]
    en = e.norm(dim=-1)
    rms = ((en.pow(2) * ok).sum(0) / cnt).sqrt()
    emax = torch.where(ok > 0, en, torch.zeros_like(en)).amax(0)
    within = ((en < 0.012).float() * ok).sum(0) / cnt

    def fluct(x):
        mean = (x * ok[..., None]).sum(0) / cnt[:, None]
        return (((x - mean).pow(2).sum(-1) * ok).sum(0) / cnt).sqrt(), mean

    fe, e_mean = fluct(e)
    bias = e_mean.norm(dim=-1)
    fg, g_mean = fluct(g)
    r_att = fe / fg.clamp(min=1e-6)
    gvar = ((g - g_mean).pow(2) * ok[..., None]).sum(0)  # (N, 3)
    ax = gvar.argmax(-1)
    freq = torch.tensor([f for (_, f) in cells], device=e.device).repeat_interleave(k)
    t = TRACK_T0 + dt * torch.arange(t_n, device=e.device, dtype=torch.float32)
    wt = 2.0 * math.pi * freq[None, :] * t[:, None]  # (T, N)
    idx = torch.arange(e.shape[1], device=e.device)
    g_ax = g[:, idx, ax] - g_mean[idx, ax]
    tcp_mean = (tcp * ok[..., None]).sum(0) / cnt[:, None]
    c_ax = tcp[:, idx, ax] - tcp_mean[idx, ax]
    rot = torch.complex(torch.cos(wt), -torch.sin(wt)) * ok
    zg, zc = (g_ax * rot).sum(0), (c_ax * rot).sum(0)
    lag = torch.angle(zg) - torch.angle(zc)
    lag = torch.rad2deg(torch.atan2(torch.sin(lag), torch.cos(lag)))
    gain = zc.abs() / zg.abs().clamp(min=1e-9)
    full = ok.sum(0) >= 0.5 * t_n
    print(
        f"\n==== eval_v2 tracking test {name} ({args_cli.task}, level {args_cli.level}, gripper kept open, drift off, "
        f"from {TRACK_T0:g} s, {k} episodes per cell) ===="
    )
    head = ("cell", "RMS mm", "max mm", "bias mm", "<=12mm", "r", "gain", "lag deg", "early")
    print("{:12s} {:>7s} {:>7s} {:>7s} {:>7s} {:>5s} {:>5s} {:>8s} {:>6s}".format(*head))
    rows = []
    for c, (a, f) in enumerate(cells):
        sl = slice(c * k, (c + 1) * k)
        sel = full[sl]

        def med(x, sl=sl, sel=sel):
            return median(x[sl][sel]) if bool(sel.any()) else float("nan")

        row = {
            "amplitude": a,
            "freq_hz": f,
            "episodes": int(sel.sum()),
            "ended_early_share": float(1.0 - sel.float().mean()),
            "err_rms_mm": med(rms) * 1000,
            "err_max_mm": med(emax) * 1000,
            "bias_mm": med(bias) * 1000,
            "within_12mm": med(within),
            "attenuation_r": med(r_att) if f > 0 else float("nan"),
            "gain": med(gain) if f > 0 else float("nan"),
            "phase_lag_deg": med(lag) if f > 0 else float("nan"),
        }
        rows.append(row)
        label = "still" if a == "still" else f"{a} {f:.1f}Hz" + ("*" if f > TRAIN_MAX_HZ else "")
        print(
            f"{label:12s} {row['err_rms_mm']:7.1f} {row['err_max_mm']:7.1f} {row['bias_mm']:7.1f} "
            f"{row['within_12mm'] * 100:6.1f}% "
            f"{row['attenuation_r']:5.2f} {row['gain']:5.2f} {row['phase_lag_deg']:8.1f} "
            f"{row['ended_early_share'] * 100:5.1f}%"
        )
    summary = {
        "checkpoint": os.path.abspath(args_cli.checkpoint) if args_cli.checkpoint else None,
        "controller": args_cli.controller,
        "task": args_cli.task,
        "level": args_cli.level,
        "episodes_per_cell": k,
        "track_t0_s": TRACK_T0,
    }
    _save(rows, summary, out_dir)


def main():
    import isaaclab.utils.math as math_utils

    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )

    from drone_grasp_rl.tasks.grasp_v2 import mdp

    if args_cli.sweep and args_cli.track:
        raise SystemExit("--sweep and --track are separate runs")
    levels = None
    if args_cli.sweep:
        ra, rf = args_cli.ref_cell.split(":")
        levels = SWEEPS[args_cli.sweep][0]
        cells = [(ra, float(rf))] * len(levels)
    else:
        cells = [("still", 0.0)] + [(a, f) for a in AMPS for f in FREQS]
        if args_cli.grid == "train":
            cells = [(a, f) for (a, f) in cells if f <= TRAIN_MAX_HZ]
        if args_cli.motion == "replay":
            cells = [(a, -1.0) for a in AMPS]  # freq -1: replayed recording
    k = args_cli.envs_per_cell
    n = k * len(cells)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    env_cfg.scene.num_envs = n
    env_cfg.seed = args_cli.seed
    env_cfg.curriculum.level.params["fixed_level"] = 2  # drone drift preset, no gusts, T_hold 1 s; base set below
    if hasattr(env_cfg.observations.policy, "base"):
        env_cfg.observations.policy.base.params["l2_prob"] = {"mixed": 0.5, "L1": 0.0, "L2": 1.0}[args_cli.level]
    if args_cli.ramp_start:
        env_cfg.actions.base_motion.warm_start = False
    if args_cli.hold_time is not None:
        env_cfg.episode_length_s += max(0.0, args_cli.hold_time - 1.0)
    if args_cli.gripped_push_end:
        from isaaclab.managers import TerminationTermCfg as DoneTerm

        env_cfg.terminations.drone_pushed_gripped = DoneTerm(func=mdp.drone_pushed, params={"stage": "gripped"})
    gp_log = env_cfg.terminations.drone_pushed_gripped is None  # log how the episodes it would cut end
    for kv in args_cli.arm:
        key, val = kv.split("=", 1)
        old = getattr(env_cfg.actions.arm_action, key)
        setattr(env_cfg.actions.arm_action, key, val == "True" if isinstance(old, bool) else type(old)(val))
    if args_cli.sweep == "delay":
        env_cfg.observations.policy.drone.params["delay"] = (0.0, max(levels))  # delay line capacity
    if args_cli.track:  # the episode runs to its time limit: no task ending (the judge's timeouts, contacts)
        for t_name in list(vars(env_cfg.terminations)):
            if not t_name.startswith("_") and t_name not in ("time_out", "grasp_success"):  # the judge lives there
                setattr(env_cfg.terminations, t_name, None)
    if args_cli.sweep and args_cli.sweep.startswith("pred_") and args_cli.no_future:
        raise SystemExit("prediction-error sweeps need the predictor slot")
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
    if args_cli.hold_time is not None:
        name = f"{name}_hold{args_cli.hold_time:g}s"
    if args_cli.drone_yaw is not None:
        name = f"{name}_yaw{args_cli.drone_yaw:g}"
    if args_cli.grid == "train":
        name = f"{name}_gridtrain"
    if args_cli.motion != "sine":
        name = f"{name}_{args_cli.motion}"
    if args_cli.sweep:
        name = f"{name}_sweep-{args_cli.sweep}-{args_cli.ref_cell.replace(':', '')}"
    if args_cli.track:
        name = f"{name}_track"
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
                freq[c * k : (c + 1) * k] = max(f, 0.0)
        m.a.zero_()
        m.a[:, :, 0] = amp
        m.w.zero_()
        m.w[:, :, 0] = 2.0 * math.pi * freq[:, None]
        m.phase[:, :, 0] = 2.0 * math.pi * torch.rand(n, 6, device=dev)
        if args_cli.motion == "narrowband":
            mv = freq > 0
            ids_nb = mv.nonzero().flatten()
            m.set_narrowband(ids_nb, amp[ids_nb], freq[ids_nb])
        elif args_cli.motion == "replay":
            m.a.zero_()
            for c, (a, _) in enumerate(cells):
                ids_c = torch.arange(c * k, (c + 1) * k, device=dev)
                peak = torch.tensor(mdp.curriculum.BASE_AMPLITUDE[level_of[a]][3:], device=dev).expand(k, 3)
                m.set_replay(ids_c, peak, split="test")
        # restart every env inside its cell motion (the reset keeps these sines; with the task's warm start the
        # platform starts moving, else it ramps in from rest)
        base.keep_motion = True
        env.reset()
        # sweep / track overrides of the first episode (drawn at the reset above; later episodes are not counted)
        from drone_grasp_rl.tasks.grasp_v2.mdp.sensors import _sensor_term

        hover = u.action_manager.get_term("drone_hover")
        if levels is not None:
            lv = torch.tensor(levels, dtype=torch.float32, device=dev).repeat_interleave(k)
            sw = args_cli.sweep
            if sw == "delay":
                dterm = _sensor_term(u, "drone")
                dterm.delay[:] = lv / dterm.dt
            elif sw == "loss":
                dterm = _sensor_term(u, "drone")
                start = 0.2 + 0.3 * torch.rand(n, device=dev)
                dterm.forced_loss[:, 0] = torch.where(lv > 0, start, math.inf)
                dterm.forced_loss[:, 1] = torch.where(lv > 0, start + lv, math.inf)
            elif sw == "drift":
                hover._amp[:] = torch.stack([2.0 * lv, 2.0 * lv, lv], dim=-1)[..., None]  # two sines of A/2: std A/2
            else:
                d = torch.randn(n, 3, device=dev)
                d = d / d.norm(dim=-1, keepdim=True)
                kw = {
                    "pred_noise": {"noise": lv},
                    "pred_bias": {"bias": d * lv[:, None]},
                    "pred_scale": {"scale": lv},
                    "pred_delay": {"delay": lv},
                    "pred_hold": {"scale": lv},
                    "pred_rbias": {"rot_bias": d * torch.deg2rad(lv)[:, None]},
                }[sw]
                _sensor_term(u, "future").set_intervention(**kw)
        if args_cli.track:
            hover._amp.zero_()

        judge = mdp.get_judge(u)
        tm = u.termination_manager
        names = list(tm.active_terms)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        rec = {
            key: torch.zeros(n, device=dev)
            for key in ("success", "close_error", "close_end_error", "contact_speed", "slip", "t_close", "closed")
            + ("tilt_w", "tilt_d", "hold_world_max", "hold_world_med", "hold_pivot_max", "hold_pivot_med")
            + ("hold_rel_max", "hold_rel_med", "hold_s")
        }
        end_term = torch.full((n,), -1, dtype=torch.long, device=dev)
        fail_reason = torch.zeros(n, dtype=torch.long, device=dev)
        held_tilt = mdp.HeldTilt(u, max_steps=max(200, int(((args_cli.hold_time or 1.0) + 1.0) / u.step_dt)))
        if args_cli.hold_time is not None:  # every env's T_hold (the curriculum sets it per played level)
            cm = u.curriculum_manager
            cm._term_cfgs[cm.active_terms.index("level")].func._hold.fill_(args_cli.hold_time)
            judge.hold_time_env.fill_(args_cli.hold_time)
        gp_flag = torch.zeros(n, dtype=torch.bool, device=dev)  # gp_log: the gripped push condition was met
        heave = torch.zeros(n, device=dev)  # peak commanded heave per env (shows the cell motion took effect)
        arm = u.action_manager.get_term("arm_action")
        grip = u.action_manager.get_term("gripper_action")
        robot = u.scene["robot"]
        # logs at the close command: true yaw error, base heave phase; safety filter activity until the close
        at_close = {key: torch.full((n,), math.nan, device=dev) for key in ("yaw_err", "phase")}
        was_closing = torch.zeros(n, dtype=torch.bool, device=dev)
        clip_steps = torch.zeros(n, device=dev)
        pre_steps = torch.zeros(n, device=dev)
        peak_qd = torch.zeros(n, device=dev)
        peak_qdd = torch.zeros(n, device=dev)
        qd_prev = robot.data.joint_vel.torch[:, arm._joint_ids_t].clone()
        # arm drive torque per joint over the episode (after each policy step's last physics step): share of steps
        # at the effort limit and above the rated torque (RB10-1300E values, matched by joint name)
        tq_lim = robot.data.joint_effort_limits.torch[:, arm._joint_ids_t]
        tq_names = [robot.joint_names[i] for i in arm._joint_ids_t.tolist()]
        tq_rated = None
        if all(nm in RB10_1300E_RATED_TORQUE for nm in tq_names):
            tq_rated = torch.tensor([RB10_1300E_RATED_TORQUE[nm] for nm in tq_names], device=dev)
        tq_steps = torch.zeros(n, device=dev)
        tq_at_lim = torch.zeros(n, len(tq_names), device=dev)
        tq_over_rated = torch.zeros(n, len(tq_names), device=dev)
        z_prev = base.command[:, 2].clone()
        w_z = m.w[:, 2, 0]
        a_z = m.a[:, 2, 0]
        trk = None
        if args_cli.track:
            t_steps = int(round((env_cfg.episode_length_s - TRACK_T0) / u.step_dt)) + 1
            trk = {
                "e": torch.zeros(t_steps, n, 3, device=dev),
                "g": torch.zeros(t_steps, n, 3, device=dev),
                "tcp": torch.zeros(t_steps, n, 3, device=dev),
                "ok": torch.zeros(t_steps, n, dtype=torch.bool, device=dev),
            }
        cf = None
        if args_cli.record_close:
            from drone_grasp_rl.tasks.grasp_v2.quality import N_FEATURES, CloseFeatures

            cf = CloseFeatures(u)
            feat_close = torch.zeros(n, N_FEATURES, device=dev)
            aim_of = getattr(policy, "_aim", None)
        rnns = []
        if args_cli.gru_probe != "none":
            from rsl_rl.modules import RNN

            rnns = [m for m in policy.modules() if isinstance(m, RNN)] if args_cli.controller == "policy" else []
            if not rnns:
                raise ValueError("--gru_probe needs a learned policy with a recurrent layer")
            print(f"[gru_probe] {args_cli.gru_probe} on {len(rnns)} RNN module(s)")
        obs = env.get_observations()
        max_steps = int(u.max_episode_length) + 5
        with torch.inference_mode():
            for step_i in range(max_steps):
                if cf is not None:  # the state the close decision is made on
                    cf.update()
                    f_pre = cf(aim_of().expand(n, 3) if aim_of is not None else None)
                if rnns:  # --gru_probe
                    perm = torch.randperm(n, device=dev) if args_cli.gru_probe == "shuffle" else None
                    for m in rnns:
                        if perm is None:
                            m.hidden_state = None  # the next step starts from zeros
                        elif m.hidden_state is not None:
                            m.hidden_state = m.hidden_state[:, perm].contiguous()
                act = policy(obs)
                if args_cli.hold_time is not None:  # past the trained hold: rest-frame hold, gripper closed
                    late = (judge.phase == mdp.HOLDING) & (held_tilt.k.float() * u.step_dt >= args_cli.hold_policy_s)
                    if bool(late.any()):
                        act = act.clone()
                        act[late, :3] = 0.0
                        act[late, 3] = -2.0
                if args_cli.track:
                    act = act.clone()
                    act[:, 3] = 1.0  # gripper stays open
                obs, _, dones, _ = env.step(act)
                policy.reset(dones)
                live = ~done & ~dones.bool()  # this episode still running (ended envs were reset already)
                qd = robot.data.joint_vel.torch[:, arm._joint_ids_t]
                z = base.command[:, 2]
                tq = arm.drive_torque().abs()
                tq_steps += live.float()
                tq_at_lim += (live[:, None] & (tq >= 0.99 * tq_lim)).float()
                if tq_rated is not None:
                    tq_over_rated += (live[:, None] & (tq > tq_rated)).float()
                pre = live & ~grip.closing
                pre_steps += pre.float()
                clip_steps += (pre & (arm.cartesian_clip > 1e-4)).float()
                peak_qd = torch.where(pre, torch.maximum(peak_qd, qd.abs().max(dim=-1).values), peak_qd)
                qdd = ((qd - qd_prev) / u.step_dt).abs().max(dim=-1).values
                peak_qdd = torch.where(pre & (step_i > 0), torch.maximum(peak_qdd, qdd), peak_qdd)
                first_close = live & grip.closing & ~was_closing
                if cf is not None:
                    cf.reset(dones)
                    feat_close = torch.where(first_close[:, None], f_pre, feat_close)
                if bool(first_close.any()):
                    yd = mdp.drone_yaw_rel(u)
                    psi = 0.5 * torch.atan2(yd[:, 0], yd[:, 1])
                    _, rot = arm.tcp_pose_b()
                    r = rot @ arm.rot_start.transpose(1, 2)
                    ye = psi - torch.atan2(r[:, 1, 0], r[:, 0, 0])
                    ye = ye - math.pi * torch.round(ye / math.pi)
                    at_close["yaw_err"] = torch.where(first_close, ye.abs(), at_close["yaw_err"])
                    zd = (z - z_prev) / u.step_dt
                    ph = torch.atan2(z / a_z.clamp(min=1e-6), zd / (a_z * w_z).clamp(min=1e-6))
                    at_close["phase"] = torch.where(first_close & (a_z > 0), ph, at_close["phase"])
                was_closing = torch.where(live, grip.closing, was_closing)
                qd_prev, z_prev = qd.clone(), z.clone()
                if trk is not None:
                    ti = step_i + 1 - int(round(TRACK_T0 / u.step_dt))
                    if 0 <= ti < trk["e"].shape[0]:
                        bp, bq = arm.base_pose_w()
                        g_b = math_utils.quat_apply_inverse(bq, judge.grasp_point_w() - bp)
                        tcp_b, _ = arm.tcp_pose_b()
                        trk["g"][ti], trk["tcp"][ti], trk["e"][ti] = g_b, tcp_b, g_b - tcp_b
                        trk["ok"][ti] = live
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
                    for key in ("world_max", "world_med", "pivot_max", "pivot_med", "rel_max", "rel_med"):
                        rec[f"hold_{key}"][ids] = ht[key]
                    rec["hold_s"][ids] = ht["steps"].float() * u.step_dt
                    fail_reason[ids] = judge.last_fail_reason[ids]
                    for t_i, t in enumerate(names):
                        hit = tm.get_term(t)[ids].bool() & (end_term[ids] < 0)
                        end_term[ids[hit]] = t_i
                    done |= new
                if bool(done.all()):
                    break

        if trk is not None:
            report_track(trk, cells, k, u.step_dt, name, out_dir, args_cli)
            return
        if cf is not None:
            import numpy as np

            sel = done & (rec["closed"] > 0)
            cell_of = torch.arange(n, device=dev) // k
            extra = {}
            for key in ("rand_mode", "r_c_env", "hazard", "near", "aim"):
                if hasattr(policy, key):
                    extra[key] = getattr(policy, key)[sel].float().cpu().numpy()
            os.makedirs(os.path.dirname(os.path.abspath(args_cli.record_close)), exist_ok=True)
            np.savez_compressed(
                args_cli.record_close,
                features=feat_close[sel].cpu().numpy(),
                success=rec["success"][sel].cpu().numpy(),
                t_close=rec["t_close"][sel].cpu().numpy(),
                fail_reason=fail_reason[sel].cpu().numpy(),
                end_term=end_term[sel].cpu().numpy(),
                end_names=np.array(names),
                cell=cell_of[sel].cpu().numpy(),
                cell_amp=np.array([a for a, _ in cells]),
                cell_freq=np.array([f for _, f in cells]),
                seed=args_cli.seed,
                **extra,
            )
            print(
                f"recorded {int(sel.sum())} closes ({float(rec['success'][sel].mean()) * 100:.1f} % success) to "
                f"{args_cli.record_close}"
            )
        if args_cli.record_episodes:
            import numpy as np

            os.makedirs(os.path.dirname(os.path.abspath(args_cli.record_episodes)), exist_ok=True)
            np.savez_compressed(
                args_cli.record_episodes,
                done=done.cpu().numpy(),
                success=rec["success"].cpu().numpy(),
                closed=rec["closed"].cpu().numpy(),
                end_term=end_term.cpu().numpy(),
                end_names=np.array(names),
                yaw_err_close=at_close["yaw_err"].cpu().numpy(),
                cell=(torch.arange(n, device=dev) // k).cpu().numpy(),
                cell_amp=np.array([a for a, _ in cells]),
                cell_freq=np.array([f for _, f in cells]),
                seed=args_cli.seed,
            )
            print(f"recorded {n} episodes to {args_cli.record_episodes}")

        rows = []
        print(
            f"\n==== eval_v2 {name} ({args_cli.task}, level {args_cli.level}, drone estimate {args_cli.drone_meas}, "
            f"start {'warm' if env_cfg.actions.base_motion.warm_start else 'ramp'}, "
            f"{k} episodes per cell) ===="
        )
        head = ("cell", "z cm", "succ %", "95% CI", "e_c mm", "v_c cm/s", "t_cl s", "tilt w/d deg")
        print("{:12s} {:>5s} {:>7s} {:>13s} {:>7s} {:>8s} {:>6s} {:>12s}  ends".format(*head))
        rate = {}
        rate_tilt = {}
        tilt_lim = math.radians(args_cli.tilt_limit_deg)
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
                "held_rel_max_deg": math.degrees(median(rec["hold_rel_max"][sl][fin][succ])),
                "held_rel_med_deg": math.degrees(median(rec["hold_rel_med"][sl][fin][succ])),
                # success with the held drone's world tilt <= X over the whole hold (the user's limit, not a judge
                # condition)
                "success_tilt_rate": float((succ & (rec["hold_world_max"][sl][fin] <= tilt_lim)).sum()) / max(nf, 1),
                "peak_heave_cm": float(heave[sl].max()) * 100,
                "ends": ends,
                # at the close command (episodes that closed): true yaw error, base heave phase spread
                "yaw_err_close_deg": math.degrees(median(at_close["yaw_err"][sl])),
                **phase_stats(at_close["phase"][sl]),
                # until the close command: share of steps the safety filter clipped the Cartesian target, peak arm
                # joint speed and acceleration (30 Hz differences), medians over episodes
                "filter_clip_share": float(clip_steps[sl].sum() / pre_steps[sl].sum().clamp(min=1.0)),
                "peak_qd_rads": median(peak_qd[sl]),
                "peak_qdd_rads2": median(peak_qdd[sl]),
                # whole episode, per arm joint: share of steps at the effort limit / above the rated torque
                "torque_limit_share": "/".join(
                    f"{v:.4f}" for v in (tq_at_lim[sl].sum(0) / tq_steps[sl].sum().clamp(min=1.0)).tolist()
                ),
                "torque_rated_share": "/".join(
                    f"{v:.4f}" for v in (tq_over_rated[sl].sum(0) / tq_steps[sl].sum().clamp(min=1.0)).tolist()
                ),
            }
            if args_cli.hold_time is not None:  # share of the episodes held for at least each mark
                hs = rec["hold_s"][sl][fin]
                for mk in args_cli.hold_marks:
                    row[f"held_{mk:g}s"] = float((hs >= mk - 1.5 * u.step_dt).sum()) / max(nf, 1)
            if levels is not None:
                row["sweep"] = args_cli.sweep
                row["sweep_level"] = levels[c]
            rows.append(row)
            rate[c if levels is not None else (a, f)] = row["success_rate"]
            rate_tilt[c if levels is not None else (a, f)] = row["success_tilt_rate"]
            label = "still" if a == "still" else f"{a} {f:.1f}Hz" + ("*" if f > TRAIN_MAX_HZ else "")
            if f < 0:
                label = f"{a} replay"
            if levels is not None:
                label = f"{args_cli.sweep}={levels[c]:g}"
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
                f" rel {r['held_rel_max_deg']:.1f}/{r['held_rel_med_deg']:.1f}"
                + f" succ_tilt<={args_cli.tilt_limit_deg:g} {r['success_tilt_rate'] * 100:.0f}%"
                + (
                    " held " + "/".join(f"{r[f'held_{mk:g}s'] * 100:.0f}" for mk in args_cli.hold_marks) + "%"
                    if args_cli.hold_time is not None
                    else ""
                )
                for r in rows
            )
        )
        closed_all = rec["closed"] > 0
        print(
            "at the close command (median over episodes): true yaw error "
            f"{math.degrees(median(at_close['yaw_err'][done & closed_all])):.1f} deg; heave phase spread R (1 = always "
            "the same phase, 0 = any) per cell "
            + " ".join(f"{r['close_phase_R']:.2f}" for r in rows if r["amplitude"] != "still")
            + f"; until the close: Cartesian clip {float(clip_steps.sum() / pre_steps.sum().clamp(min=1.0)) * 100:.1f} "
            f"% of steps, peak joint speed {median(peak_qd):.2f} rad/s, acceleration {median(peak_qdd):.1f} rad/s^2"
        )
        tq_lim_all = (tq_at_lim.sum(0) / tq_steps.sum().clamp(min=1.0)).tolist()
        tq_rated_all = (tq_over_rated.sum(0) / tq_steps.sum().clamp(min=1.0)).tolist()
        print(
            "arm torque per joint ("
            + ", ".join(tq_names)
            + "), share of steps: at the effort limit "
            + " / ".join(f"{v * 100:.2f}" for v in tq_lim_all)
            + " %; above rated "
            + (" / ".join(f"{v * 100:.2f}" for v in tq_rated_all) + " %" if tq_rated is not None else "n/a")
        )
        if levels is not None:
            report_sweep(rows, rate, levels, k, args_cli, name, out_dir)
            return
        if args_cli.grid == "train" or args_cli.motion == "replay":
            mean = sum(rate.values()) / len(rate)
            what = "training cells" if args_cli.grid == "train" else "cells"  # tune_baselines.py reads the first
            print(f"mean success over the {len(rate)} {what} {mean * 100:.1f} %")
            _save(rows, {"task": args_cli.task, "grid": "train", "episodes_per_cell": k, "mean_success": mean}, out_dir)
            return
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
            "gru_probe": args_cli.gru_probe,
            "episodes_per_cell": k,
            "A80": a80,
            "f50_hz": f50s,
            "torque_joints": tq_names,
            "torque_limit_share": tq_lim_all,
            "torque_rated_share": tq_rated_all if tq_rated is not None else None,
            "success_seen": sum(rate[(a, f)] for a in AMPS for f in FREQS if f <= TRAIN_MAX_HZ)
            / sum(1 for f in FREQS if f <= TRAIN_MAX_HZ)
            / len(AMPS),
            "success_unseen": sum(rate[(a, f)] for a in AMPS for f in FREQS if f > TRAIN_MAX_HZ)
            / sum(1 for f in FREQS if f > TRAIN_MAX_HZ)
            / len(AMPS),
            "failure_ends": total_ends,
            "judge_failures_after_close": judge_fails,
            "tilt_limit_deg": args_cli.tilt_limit_deg,
            "success_tilt_seen": sum(rate_tilt[(a, f)] for a in AMPS for f in FREQS if f <= TRAIN_MAX_HZ)
            / sum(1 for f in FREQS if f <= TRAIN_MAX_HZ)
            / len(AMPS),
            "hold_time": args_cli.hold_time,
        }
        if args_cli.hold_time is not None:
            seen_rows = [r for r in rows if r["amplitude"] != "still" and not r["unseen"]]
            for mk in args_cli.hold_marks:
                summary[f"held_{mk:g}s_seen"] = sum(r[f"held_{mk:g}s"] for r in seen_rows) / len(seen_rows)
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
        print(
            f"held tilt: success with world tilt <= {args_cli.tilt_limit_deg:g} deg over the hold, seen "
            f"{summary['success_tilt_seen'] * 100:.1f} % (all successes {summary['success_seen'] * 100:.1f} %)"
            + (
                "; held at least "
                + ", ".join(f"{mk:g} s {summary[f'held_{mk:g}s_seen'] * 100:.1f} %" for mk in args_cli.hold_marks)
                + " (seen, after "
                + f"{args_cli.hold_policy_s:g} s of the hold: zero increments, gripper closed)"
                if args_cli.hold_time is not None
                else ""
            )
        )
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
