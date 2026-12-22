"""Evaluate a trained drone grasp policy: one episode per environment, judge outcomes and approach geometry.

Prints, over all environments:

- the judge outcome counts (held, slip, dropped, opened_early, drone_knocked, protective_stop, time_out)
- the closest approach: the shortest remaining approach path and the TCP position relative to the grasp point at
  that moment (drone axes; z < 0 is below the drone), so a policy that stalls below the drone shows where
- how often the gripper was commanded closed and how close the TCP was when it first closed

Usage (from the repository root):

    uv run --extra isaacsim python scripts/eval_policy.py --checkpoint logs/rsl_rl/drone_grasp_ur5/<run>/model_<n>.pt
    # add physics=newton_mjwarp for Newton, --viz kit to watch

    # PX4 SITL flies the drone (a few environments; PX4 built outside the repo, see INSTALL.md "PX4 SITL"):
    uv run --extra isaacsim --extra px4 python scripts/eval_policy.py --checkpoint <ckpt> --num_envs 4 \
        --drone_controller px4 [--px4_setpoint command] [--px4_target 0.55 0.0 0.75]
    # with --px4_setpoint command, move the drone from another terminal: python scripts/drone_cmd.py goto 0.6 0.1 0.8
"""

import argparse
import contextlib
import math
import sys
from collections import Counter

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import drone_grasp_rl.tasks  # noqa: F401

TASK = "DroneGraspRl-Grasp-UR5"  # default; --task picks a variant (e.g. DroneGraspRl-Grasp-UR5-Stewart)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--hover", type=str, default="mid", help="Hover preset: static, small, mid, big.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Agent config entry point of the task (runner type)."
)
parser.add_argument("--base_preset", type=str, default=None, help="Moving-base tasks: one motion preset at full size.")
parser.add_argument(
    "--base_amplitude",
    type=float,
    default=1.0,
    help="With --base_preset: multiply the motion (e.g. 3 for a rougher sea from the small Pohang roll / pitch).",
)
parser.add_argument(
    "--student_history", type=int, default=None, help="Student tasks: history length of the student group."
)
parser.add_argument("--no_dr", action="store_true", help="Evaluate without the domain randomization.")
parser.add_argument(
    "--camera_view",
    action="store_true",
    help="Also report where the drone is in the wrist camera's view during the approach (camera model only).",
)
parser.add_argument(
    "--marker_obs",
    action="store_true",
    help="Also run the ArUco marker observation model and report its detection rate, age and errors by stage.",
)
parser.add_argument(
    "--close_timing",
    action="store_true",
    help="Moving bases: success by the base's vertical speed at the first close and the TCP-drone vertical speed "
    "while closing.",
)
parser.add_argument(
    "--velocity_diag",
    action="store_true",
    help="Student tasks: feed the policy's ArUco readings to both drone velocity filters (EMA and Kalman) side by side "
    "and report their errors against the true drone velocity by distance to the grasp point.",
)
parser.add_argument(
    "--collect_images",
    type=str,
    default=None,
    help="Image student tasks: save wrist RGB-D frames with the true grasp point in the camera frame to this folder "
    "(training data for the image drone estimator, scripts/train_drone_image_estimator.py).",
)
parser.add_argument("--collect_every", type=int, default=3, help="With --collect_images: keep every k-th policy step.")
parser.add_argument(
    "--steps",
    type=int,
    default=None,
    help="Run this many policy steps over repeated episodes instead of one episode per environment, and also count "
    "the outcomes of all episodes (with --train_env: like training rollouts).",
)
parser.add_argument(
    "--train_env",
    action="store_true",
    help="Keep the training resets (near starts) and hover presets instead of the evaluation settings.",
)
parser.add_argument(
    "--drone_controller",
    choices=("geometric", "px4"),
    default="geometric",
    help="Lower-level drone controller: the training one (geometric) or PX4 SITL (one PX4 process per environment).",
)
parser.add_argument(
    "--px4_setpoint",
    choices=("hover", "command", "rc"),
    default="hover",
    help="With --drone_controller px4: hover preset targets, the user's command (scripts/drone_cmd.py), or the "
    "Radiolink transmitter flying environment 0.",
)
parser.add_argument(
    "--px4_target",
    type=float,
    nargs=3,
    default=None,
    help="--px4_setpoint command: starting drone target in the robot base frame [m] (default: the reset targets).",
)
parser.add_argument("--px4_dir", type=str, default=None, help="PX4-Autopilot folder (default $PX4_AUTOPILOT_DIR).")
parser.add_argument(
    "--px4_disturbance",
    type=float,
    default=0.0,
    help="With --drone_controller px4: random disturbance force std [N] (training uses 0.1; off by default because "
    "PX4 hovers less stiffly and wobbles on its own).",
)
parser.add_argument("--rc_port", type=str, default=None, help="--px4_setpoint rc: serial port of the Pico.")
parser.add_argument(
    "--px4_warmup", type=float, default=120.0, help="Longest simulated time [s] to wait for all PX4 takeoffs."
)
parser.add_argument("--task", type=str, default=TASK, help="Grasp task variant.")
add_launcher_args(parser)
parser.set_defaults(device=None)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args
TASK = args_cli.task


def report_camera_view(rows, yaw_at_close):
    """Visibility of the drone center and the candidate marker point during the approach, by distance."""
    dist = rows[:, 0]
    print(
        f"[eval] camera view over {len(rows)} approach steps: drone center in image "
        f"{100 * rows[:, 1].mean():.1f}%, underside marker point in image {100 * rows[:, 2].mean():.1f}%"
    )
    for lo, hi in ((0.30, 9.0), (0.15, 0.30), (0.05, 0.15), (0.0, 0.05)):
        sel = (dist >= lo) & (dist < hi)
        if sel.any():
            r = rows[sel]
            print(
                f"[eval]   TCP {100 * lo:.0f}-{100 * hi:.0f} cm from the grasp point ({int(sel.sum())} steps): "
                f"center in image {100 * r[:, 1].mean():.1f}%, marker in image {100 * r[:, 2].mean():.1f}%, "
                f"marker off the optical axis median {r[:, 4].median():.1f} deg, 90th pct {r[:, 4].quantile(0.9):.1f}"
            )
    y = yaw_at_close[~torch.isnan(yaw_at_close)]
    if len(y):
        print(
            f"[eval] yaw error (gripper closing axis vs drone y) at the first close [deg]: median {y.median():.1f}, "
            f"90th pct {y.quantile(0.9):.1f}, max {y.max():.1f}"
        )


class ImageCollector:
    """Saves the wrist RGB-D frames the image student sees (clean, before the camera noise) with labels: the true grasp
    point and drone center in the camera's optical frame (x right, y down, z forward) [m], the drone velocity in that
    frame [m/s], the TCP distance to the grasp point [m] and the judge phase. RGB as uint8, depth as uint16 mm."""

    def __init__(self, env, out_dir, every, seed):
        import os

        from drone_grasp_rl.tasks.grasp.config.ur5.camera import WristCameraModel

        self.env, self.every, self.k = env, every, 0
        self.cam = WristCameraModel(env)
        self.out = os.path.join(out_dir, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        self.rgb, self.depth, self.label = [], [], []

    def step(self, live, phase, distance):
        import isaaclab.utils.math as math_utils

        from drone_grasp_rl.tasks.grasp.config.ur5.camera import IMAGE_DEPTH_MAX, wrist_rgbd_image
        from drone_grasp_rl.tasks.grasp.mdp.rewards import GRASP_OFFSET

        self.k += 1
        if self.k % self.every:
            return
        env = self.env
        img = wrist_rgbd_image(env)  # (N, 4, H, W)
        pos, rot = self.cam.pose()  # columns of rot: optical axes in the world
        drone = env.scene["drone"].data
        d_pos, d_quat = drone.root_pos_w.torch, drone.root_quat_w.torch
        grasp_w = d_pos + math_utils.quat_apply(d_quat, torch.tensor(GRASP_OFFSET, device=env.device).expand_as(d_pos))

        def to_cam(v, point=True):
            return torch.einsum("nji,nj->ni", rot, v - pos if point else v)

        label = torch.cat(
            [
                to_cam(grasp_w),
                to_cam(d_pos),
                to_cam(drone.root_lin_vel_w.torch, point=False),
                distance[:, None],
                phase.float()[:, None],
            ],
            -1,
        )
        sel = live
        self.rgb.append((img[sel, :3] * 255).round().to(torch.uint8).cpu())
        self.depth.append((img[sel, 3] * IMAGE_DEPTH_MAX * 1000).round().to(torch.int32).cpu())
        self.label.append(label[sel].cpu())

    def save(self):
        import numpy as np

        rgb = torch.cat(self.rgb).numpy()
        depth = torch.cat(self.depth).numpy().astype(np.uint16)
        label = torch.cat(self.label).numpy().astype(np.float32)
        np.savez_compressed(self.out + ".npz", rgb=rgb, depth=depth, label=label)
        print(f"[eval] saved {len(label)} frames to {self.out}.npz")


class VelocityFilterDiag:
    """Runs the marker term's two drone velocity filters (EMA and Kalman) on the same readings the policy gets, on
    shadow states (the term's own filter keeps driving the arm), and collects their errors against the true drone
    velocity during the approach."""

    def __init__(self, env):
        from types import SimpleNamespace

        from drone_grasp_rl.tasks.grasp.config.ur5.camera import marker_drone_pose_b

        self.cls = marker_drone_pose_b
        self.term = env.__dict__["_drone_grasp_marker_term"]
        self.env = env
        n, dev = env.num_envs, env.device

        def shadow():
            return SimpleNamespace(
                device=dev,
                _last=self.term._last,
                _pos_std=self.term._pos_std,
                drone_vel_w_est=torch.zeros(n, 3, device=dev),
                _prev_w=torch.zeros(n, 3, device=dev),
                _since_prev=torch.zeros(n, device=dev),
                _prev_ok=torch.zeros(n, dtype=torch.bool, device=dev),
                _kf_x=torch.zeros(n, 3, 2, device=dev),
                _kf_p=torch.zeros(n, 3, device=dev),
                _kf_ok=torch.zeros(n, dtype=torch.bool, device=dev),
            )

        self.ema, self.kf = shadow(), shadow()
        self.rows = []  # distance, fresh, age, |true v|, EMA error, Kalman error, Kalman restart, live-filter error

    def step(self, dones, approach, distance):
        for s in (self.ema, self.kf):
            s._last, s._pos_std = self.term._last, self.term._pos_std
            s.drone_vel_w_est[dones] = 0.0
            s._prev_ok[dones] = False
            s._since_prev[dones] = 0.0
            s._kf_ok[dones] = False
        fresh = self.term._age == 0
        self.cls._update_velocity(self.ema, self.env, fresh)
        self.cls._update_velocity_kalman(self.kf, self.env, fresh)
        restart = self.kf.kf_restart
        v = self.env.scene["drone"].data.root_lin_vel_w.torch
        row = torch.stack(
            [
                distance,
                fresh.float(),
                self.term._age,
                v.norm(dim=-1),
                (self.ema.drone_vel_w_est - v).norm(dim=-1),
                (self.kf.drone_vel_w_est - v).norm(dim=-1),
                restart.float(),
                (self.term.drone_vel_w_est - v).norm(dim=-1),
            ],
            -1,
        )
        self.rows.append(row[approach])

    def report(self):
        m = torch.cat(self.rows)
        print(
            f"[eval] velocity filters, approach steps {len(m)}: true drone speed median {1000 * m[:, 3].median():.0f} "
            f"mm/s; live filter error median {1000 * m[:, 7].median():.0f} mm/s"
        )
        for name, sel in (
            ("all", torch.ones_like(m[:, 0], dtype=torch.bool)),
            (">30 cm", m[:, 0] >= 0.30),
            ("15-30 cm", (m[:, 0] >= 0.15) & (m[:, 0] < 0.30)),
            ("5-15 cm", (m[:, 0] >= 0.05) & (m[:, 0] < 0.15)),
            ("<5 cm", m[:, 0] < 0.05),
            ("age > 0.2 s", m[:, 2] > 0.2),
        ):
            if not sel.any():
                continue
            r = m[sel]
            line = f"[eval] velocity error {name:11s} ({len(r):6d} steps, fresh {100 * r[:, 1].mean():4.1f}%):"
            for label, col in (("EMA", 4), ("Kalman", 5)):
                e = r[:, col]
                line += (
                    f" {label} median {1000 * e.median():3.0f} / 90th {1000 * e.quantile(0.9):3.0f} mm/s, "
                    f">0.2 m/s {100 * (e > 0.2).float().mean():4.1f}%;"
                )
            fr = r[:, 1] > 0
            if fr.any():
                line += f" Kalman restarts {100 * r[fr, 6].mean():.1f}% of fresh readings"
            print(line)


def px4_warmup(env, px4):
    """Step with a still arm (zero actions) until every PX4 has taken off and settled, then reset all episodes."""
    base = env.unwrapped
    zeros = torch.zeros(base.num_envs, env.num_actions, device=base.device)
    steps = int(args_cli.px4_warmup / base.step_dt)
    with torch.no_grad():  # not inference_mode: buffers touched here are later updated in place outside of it
        for k in range(steps):
            env.step(zeros)
            if bool(px4.ready.all()):
                break
            if k % int(5.0 / base.step_dt) == 0:
                print(f"[eval] PX4 warm-up {k * base.step_dt:5.1f} s: " + ", ".join(
                    f"env{s['env']} {s['phase']} {s['link']} {s['mode']} armed={s['armed']}" for s in px4.status()
                ), flush=True)  # fmt: skip
        else:
            raise RuntimeError(f"PX4 not ready after {args_cli.px4_warmup} s: {px4.status()}")
    print(f"[eval] PX4 ready after {k * base.step_dt:.1f} s of warm-up; starting the counted episodes", flush=True)
    env.reset()


def main():
    import isaaclab.utils.math as math_utils

    from drone_grasp_rl.tasks.grasp.mdp import (
        approach_path_distance,
        frame_lin_vel_w,
        frame_pose_b,
        frame_pose_w,
        tcp_in_grasp_frame,
    )
    from drone_grasp_rl.tasks.grasp.mdp.judge import APPROACH, FAIL_REASONS, HELD, get_judge

    torch.manual_seed(args_cli.seed)
    env_cfg, agent_cfg = resolve_task_config(TASK, args_cli.agent)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args_cli.num_envs
    if not args_cli.train_env:
        env_cfg.events.reset_drone.params["near_fraction"] = 0.0  # the 25 reference positions only, no curriculum
        env_cfg.actions.drone_hover.preset_weights = {args_cli.hover: 1.0}
    if args_cli.base_preset is not None:  # one base motion preset at full amplitude, no ramp
        env_cfg.actions.base_motion.preset_weights = {args_cli.base_preset: 1.0}
        env_cfg.curriculum.base_motion.params.update(initial=args_cli.base_amplitude, final=args_cli.base_amplitude)
        env_cfg.actions.base_motion.amplitude_scale = args_cli.base_amplitude
    if args_cli.student_history is not None:
        env_cfg.observations.student.history_length = args_cli.student_history
    if args_cli.no_dr:
        env_cfg.disable_randomization()
    if args_cli.drone_controller == "px4":
        from drone_grasp_rl.tasks.grasp.mdp.drone_px4 import px4_controller_from

        env_cfg.actions.drone_hover = px4_controller_from(
            env_cfg.actions.drone_hover,
            setpoint=args_cli.px4_setpoint,
            command_target_b=None if args_cli.px4_target is None else tuple(args_cli.px4_target),
            px4_dir=args_cli.px4_dir,
            rc_port=args_cli.rc_port,
            seed=args_cli.seed,
            disturbance_std=args_cli.px4_disturbance,
        )
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        cleanup.callback(env.close)
        runner = create_rsl_rl_runner(env, agent_cfg)
        if getattr(agent_cfg, "class_name", "") == "DistillationRunner":  # a distilled student (it acts)
            runner.load(args_cli.checkpoint, load_cfg={"student": True, "teacher": True, "iteration": True})
        else:  # actor and critic only: checkpoints made by expand_policy_inputs.py carry no optimizer state
            runner.load(
                args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True}
            )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        base = env.unwrapped
        n, dev = base.num_envs, base.device
        judge = get_judge(base)
        px4 = None
        if args_cli.drone_controller == "px4":
            px4 = base.action_manager.get_term("drone_hover")
            cleanup.callback(px4.close)
            px4_warmup(env, px4)
            px4_unready = torch.zeros(n, dtype=torch.bool, device=dev)
        gripper = base.action_manager.get_term("gripper_action")

        done_once = torch.zeros(n, dtype=torch.bool, device=dev)
        best_path = torch.full((n,), float("inf"), device=dev)
        best_rel = torch.zeros(n, 3, device=dev)
        closed_at = torch.full((n,), float("nan"), device=dev)
        tilt_max = torch.full((n,), float("nan"), device=dev)
        near_speed = torch.full((n,), float("nan"), device=dev)
        robot = base.scene["robot"]
        arm_ids = base.action_manager.get_term("arm_action").joint_ids
        prev_arm = torch.zeros(n, 6, device=dev)
        prev_q, prev_tcp = None, None
        holding_stats = []  # per live grasped env-step: max joint speed [rad/s], TCP speed [m/s], arm action change
        outcomes = [None] * n
        hold = torch.full((n, 4), float("nan"), device=dev)

        if args_cli.camera_view:
            from drone_grasp_rl.tasks.grasp.config.ur5.camera import WristCameraModel

            cam = WristCameraModel(base)
            print(f"[eval] camera check: TCP projects to {cam.tcp_pixel()} px (data collection repo: 332, 446)")
            view_rows = []  # per live approach env-step: distance to grasp point, center/marker in image, angles
            yaw_at_close = torch.full((n,), float("nan"), device=dev)

        if args_cli.marker_obs:
            from isaaclab.managers import ObservationTermCfg

            from drone_grasp_rl.tasks.grasp.config.ur5.camera import marker_drone_pose_b
            from drone_grasp_rl.tasks.grasp.mdp import frame_pose_b as _fpb

            marker = marker_drone_pose_b(ObservationTermCfg(func=marker_drone_pose_b, params={}), base)
            marker.reset()
            marker_rows = []  # (distance, holding, detected, age, position error [m])

        from drone_grasp_rl.tasks.grasp.mdp.frames import base_lin_vel_w, base_pos_w, base_quat_w

        moving = "base_motion" in base.action_manager.active_terms
        if moving:  # how much the base moves while the policy approaches (is the motion relevant to the grasp?)
            base_start = base_pos_w(robot).clone()
            base_move = torch.zeros(n, 4, device=dev)  # max planar, max vertical [m], max speed [m/s], max tilt [rad]
            approach_time = torch.zeros(n, device=dev)

        if args_cli.close_timing:
            vz_close = torch.full((n,), float("nan"), device=dev)  # base vertical speed at the first close [m/s]
            vz_rel_sum = torch.zeros(n, device=dev)  # TCP - drone vertical speed while closing, before the grasp
            vz_rel_cnt = torch.zeros(n, device=dev)
            az_close = torch.full((n,), float("nan"), device=dev)  # base vertical acceleration at the first close
            prev_vz = base_lin_vel_w(robot)[:, 2].clone()

        if args_cli.velocity_diag:
            vel_diag = VelocityFilterDiag(base)
        if args_cli.collect_images:
            collector = ImageCollector(base, args_cli.collect_images, args_cli.collect_every, args_cli.seed)

        obs = env.get_observations()
        with torch.inference_mode():
            all_outcomes, step_count = Counter(), 0
            while (step_count < args_cli.steps) if args_cli.steps else not bool(done_once.all()):
                step_count += 1
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                arm = actions[:, :6].clamp(-1.0, 1.0)
                policy.reset(dones)
                live = ~done_once & ~dones.bool()
                if px4 is not None:  # the drone was not flying on its target under PX4 during a counted episode
                    px4_unready |= live & ~px4.ready
                rel = tcp_in_grasp_frame(base)
                path = approach_path_distance(rel, 0.10, 0.02)
                better = live & (path < best_path)
                best_path = torch.where(better, path, best_path)
                best_rel = torch.where(better.unsqueeze(-1), rel, best_rel)
                _, tcp_quat_b = frame_pose_b(base, "tcp")
                tilt = torch.acos(math_utils.matrix_from_quat(tcp_quat_b)[..., 2, 2].clamp(-1.0, 1.0))
                after = live & (judge.phase != APPROACH)
                tilt_max = torch.where(after, torch.fmax(tilt_max, tilt), tilt_max)
                tcp_vel = frame_lin_vel_w(base, "tcp")
                rel_speed = (tcp_vel - base.scene["drone"].data.root_lin_vel_w.torch).norm(dim=-1)
                near = live & (judge.phase == APPROACH) & (rel.norm(dim=-1) < 0.05)
                near_speed = torch.where(near, torch.fmax(near_speed, rel_speed), near_speed)
                # speeds from position changes: in contact PhysX reports joint velocities of joints that do not move
                # (0.6 rad/s on the stalled gripper), so the reported velocities overstate the shivering
                q_now = robot.data.joint_pos.torch[:, arm_ids]
                tcp_now = frame_pose_w(base, "tcp")[0]
                holding = live & ((judge.phase == 1) | (judge.phase == 2)) & (prev_q is not None)
                if holding.any():
                    jspeed = (q_now - prev_q).abs().max(dim=-1).values / base.step_dt
                    tspeed = (tcp_now - prev_tcp).norm(dim=-1) / base.step_dt
                    change = (arm - prev_arm).norm(dim=-1)
                    holding_stats.append(torch.stack([jspeed, tspeed, change], dim=-1)[holding])
                prev_q, prev_tcp = q_now.clone(), tcp_now.clone()
                prev_arm = arm.clone()
                if args_cli.camera_view:
                    approach = live & (judge.phase == APPROACH)
                    if approach.any():
                        view_rows.append(cam.view(rel.norm(dim=-1))[approach])
                    yaw = cam.yaw_error()
                    yaw_at_close = torch.where(live & torch.isnan(yaw_at_close) & gripper.closing, yaw, yaw_at_close)
                if args_cli.marker_obs:
                    if bool(dones.any()):
                        marker.reset(dones.bool().nonzero().squeeze(-1))
                    reading = marker(base)
                    true_pos, _ = _fpb(base, "drone")
                    holding_m = (judge.phase == 1) | (judge.phase == 2)
                    sel = live & ((judge.phase == APPROACH) | holding_m)
                    row = torch.stack(
                        [
                            rel.norm(dim=-1),
                            holding_m.float(),
                            (reading[:, 7] == 0).float(),
                            reading[:, 7],
                            (reading[:, :3] - true_pos).norm(dim=-1),
                        ],
                        -1,
                    )
                    marker_rows.append(row[sel])
                if moving:
                    appr = live & (judge.phase == APPROACH)
                    d = base_pos_w(robot) - base_start
                    up = math_utils.matrix_from_quat(base_quat_w(robot))[..., 2, 2].clamp(-1.0, 1.0)
                    now = torch.stack(
                        [
                            d[:, :2].norm(dim=-1),
                            d[:, 2].abs(),
                            base_lin_vel_w(robot).norm(dim=-1),
                            torch.acos(up),
                        ],
                        -1,
                    )
                    base_move = torch.where(appr[:, None], torch.fmax(base_move, now), base_move)
                    approach_time += appr.float() * base.step_dt
                if args_cli.velocity_diag:
                    active = ~dones.bool() if args_cli.steps else live
                    vel_diag.step(dones.bool(), active & (judge.phase == APPROACH), rel.norm(dim=-1))
                if args_cli.collect_images:
                    collector.step(live, judge.phase, rel.norm(dim=-1))
                first_close = live & torch.isnan(closed_at) & gripper.closing
                closed_at = torch.where(first_close, rel.norm(dim=-1), closed_at)
                if args_cli.close_timing:
                    vz_now = base_lin_vel_w(robot)[:, 2]
                    vz_close = torch.where(first_close, vz_now, vz_close)
                    az_close = torch.where(first_close, (vz_now - prev_vz) / base.step_dt, az_close)
                    prev_vz = vz_now.clone()
                    closing = live & gripper.closing & (judge.phase == APPROACH)
                    vz_rel = (tcp_vel[:, 2] - base.scene["drone"].data.root_lin_vel_w.torch[:, 2]).abs()
                    vz_rel_sum += closing.float() * vz_rel
                    vz_rel_cnt += closing.float()
                if args_cli.steps:
                    for i in dones.bool().nonzero(as_tuple=False).squeeze(-1).tolist():
                        phase, reason = int(judge.last_phase[i]), int(judge.last_fail_reason[i])
                        fired = [
                            k
                            for k in base.termination_manager.active_terms
                            if bool(base.termination_manager.get_term(k)[i])
                        ]
                        all_outcomes["held" if phase == HELD else FAIL_REASONS.get(reason, "+".join(fired) or "?")] += 1
                for i in (dones.bool() & ~done_once).nonzero(as_tuple=False).squeeze(-1).tolist():
                    phase, reason = int(judge.last_phase[i]), int(judge.last_fail_reason[i])
                    fired = [
                        k
                        for k in base.termination_manager.active_terms
                        if bool(base.termination_manager.get_term(k)[i])
                    ]
                    outcomes[i] = "held" if phase == HELD else FAIL_REASONS.get(reason, "+".join(fired) or "?")
                    if outcomes[i] in ("held", "slip"):
                        hold[i] = judge.hold_metrics[i]
                    done_once[i] = True

        dr = "off" if args_cli.no_dr else "on"
        print(f"[eval] checkpoint: {args_cli.checkpoint} (hover preset: {args_cli.hover}, randomization {dr})")
        print(f"[eval] outcomes over {n} episodes: {dict(Counter(outcomes))}")
        if px4 is not None:
            bad = px4_unready.nonzero().squeeze(-1).tolist()
            print(
                f"[eval] PX4 ({args_cli.px4_setpoint}): {len(bad)} episodes had the drone off PX4 hover {bad}, "
                f"{px4.retakeoffs} new takeoffs, {px4.unsettled} resets where PX4 did not settle in time "
                f"({px4.settle_steps * px4._dt:.0f} s of PX4-only settling); logs {px4.run_dir}"
            )
        if args_cli.steps:
            print(f"[eval] all episodes over {args_cli.steps} steps: {dict(all_outcomes)}")
        judged = ~torch.isnan(hold[:, 3])
        if judged.any():
            end_tilt = torch.rad2deg(hold[judged, 3])
            print(
                f"[eval] gripper tilt at the end of the hold [deg]: median {end_tilt.median():.1f}, "
                f"90th pct {end_tilt.quantile(0.9):.1f}, max {end_tilt.max():.1f}"
            )
        slips = torch.tensor([o == "slip" for o in outcomes], device=dev)
        if slips.any():
            m = hold[slips]
            print(
                f"[eval] slip causes ({int(slips.sum())}): settle > 15 mm {int((m[:, 0] > 0.015).sum())}, "
                f"last 0.5 s > 0.5 mm {int((m[:, 1] > 0.0005).sum())}, rotation > 10 deg "
                f"{int((m[:, 2] > math.radians(10)).sum())}, "
                f"gripper tilt > 10 deg {int((m[:, 3] > math.radians(10)).sum())}"
            )
        mm = 1000 * best_rel
        print(
            f"[eval] closest approach path [mm]: mean {1000 * best_path.mean():.1f}, "
            f"median {1000 * best_path.median():.1f}, <10 mm in {(best_path < 0.01).float().mean() * 100:.0f}% of envs"
        )
        print(
            "[eval] TCP at closest approach, relative to the grasp point [mm] (drone axes): "
            f"x mean {mm[:, 0].mean():+.1f} (|x| {mm[:, 0].abs().mean():.1f}), "
            f"y mean {mm[:, 1].mean():+.1f} (|y| {mm[:, 1].abs().mean():.1f}), "
            f"z mean {mm[:, 2].mean():+.1f} (min {mm[:, 2].min():+.1f}, max {mm[:, 2].max():+.1f})"
        )
        closed = ~torch.isnan(closed_at)
        if closed.any():
            print(
                f"[eval] gripper closed in {closed.float().mean() * 100:.0f}% of episodes, "
                f"TCP distance at first close: median {1000 * closed_at[closed].median():.1f} mm"
            )
        else:
            print("[eval] gripper never closed")
        if (~torch.isnan(near_speed)).any():
            v = 1000 * near_speed[~torch.isnan(near_speed)]
            print(
                f"[eval] fastest TCP speed relative to the drone in the last 5 cm before the grasp [mm/s]: "
                f"median {v.median():.0f}, 90th pct {v.quantile(0.9):.0f}, max {v.max():.0f}"
            )
        if holding_stats:
            a = torch.cat(holding_stats)
            print(
                f"[eval] after the grasp: max joint speed mean {torch.rad2deg(a[:, 0]).mean():.2f} deg/s "
                f"(95th pct {torch.rad2deg(a[:, 0]).quantile(0.95):.2f}), "
                f"TCP speed mean {1000 * a[:, 1].mean():.1f} mm/s "
                f"(95th pct {1000 * a[:, 1].quantile(0.95):.1f}), arm action change mean {a[:, 2].mean():.3f}"
            )
        if args_cli.camera_view and view_rows:
            report_camera_view(torch.cat(view_rows), yaw_at_close)
        if args_cli.marker_obs and marker_rows:
            m = torch.cat(marker_rows)
            for name, sel in (
                ("approach >30 cm", (m[:, 1] == 0) & (m[:, 0] >= 0.30)),
                ("approach 15-30 cm", (m[:, 1] == 0) & (m[:, 0] >= 0.15) & (m[:, 0] < 0.30)),
                ("approach 5-15 cm", (m[:, 1] == 0) & (m[:, 0] >= 0.05) & (m[:, 0] < 0.15)),
                ("approach <5 cm", (m[:, 1] == 0) & (m[:, 0] < 0.05)),
                ("holding", m[:, 1] == 1),
            ):
                if sel.any():
                    r = m[sel]
                    print(
                        f"[eval] marker obs {name:18s}: detected {100 * r[:, 2].mean():5.1f}%, age median "
                        f"{1000 * r[:, 3].median():.0f} ms (max {1000 * r[:, 3].max():.0f}), position error median "
                        f"{1000 * r[:, 4].median():.1f} mm (90th {1000 * r[:, 4].quantile(0.9):.1f})"
                    )
        if moving:
            bm = base_move
            print(
                f"[eval] base motion during the approach (per episode max, median / 90th pct): planar "
                f"{1000 * bm[:, 0].median():.0f} / {1000 * bm[:, 0].quantile(0.9):.0f} mm, vertical "
                f"{1000 * bm[:, 1].median():.0f} / {1000 * bm[:, 1].quantile(0.9):.0f} mm, speed "
                f"{1000 * bm[:, 2].median():.0f} / {1000 * bm[:, 2].quantile(0.9):.0f} mm/s, tilt "
                f"{torch.rad2deg(bm[:, 3]).median():.1f} / {torch.rad2deg(bm[:, 3]).quantile(0.9):.1f} deg; "
                f"approach time median {approach_time.median():.1f} s"
            )
        if args_cli.close_timing:
            ok = torch.tensor([o == "held" for o in outcomes], device=dev)
            v = vz_close.abs()
            for lo, hi in ((0.0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 9.0)):
                sel = ~torch.isnan(v) & (v >= lo) & (v < hi)
                if sel.any():
                    print(
                        f"[eval] close timing: base |vz| at the first close {1000 * lo:.0f}-{1000 * hi:.0f} mm/s: "
                        f"{int(sel.sum())} episodes, held {100 * ok[sel].float().mean():.1f}%"
                    )
            a = az_close.abs()
            for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 99.0)):
                sel = ~torch.isnan(a) & (a >= lo) & (a < hi)
                if sel.any():
                    print(
                        f"[eval] close timing: base |az| at the first close {lo:.1f}-{hi:.1f} m/s^2: "
                        f"{int(sel.sum())} episodes, held {100 * ok[sel].float().mean():.1f}%"
                    )
            m = vz_rel_sum / vz_rel_cnt.clamp(min=1)
            has = vz_rel_cnt > 0
            for lo, hi in ((0.0, 0.03), (0.03, 0.06), (0.06, 0.1), (0.1, 9.0)):
                sel = has & (m >= lo) & (m < hi)
                if sel.any():
                    print(
                        f"[eval] close timing: mean |TCP - drone vz| while closing {1000 * lo:.0f}-{1000 * hi:.0f} "
                        f"mm/s: {int(sel.sum())} episodes, held {100 * ok[sel].float().mean():.1f}%"
                    )
        if args_cli.velocity_diag:
            vel_diag.report()
        if args_cli.collect_images:
            collector.save()
        grasped = ~torch.isnan(tilt_max)
        if grasped.any():
            deg = torch.rad2deg(tilt_max[grasped])
            print(
                f"[eval] gripper tilt from up after the grasp (max per episode) [deg]: median {deg.median():.1f}, "
                f"90th pct {deg.quantile(0.9):.1f}, max {deg.max():.1f}, "
                f">10 deg in {(deg > 10).float().mean() * 100:.0f}%"
            )


if __name__ == "__main__":
    main()
