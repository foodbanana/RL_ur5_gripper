"""Check the v2 grasp task (``DroneGraspRl-V2-Grasp-RB10``) with scripted actions before any training.

Prints PASS/FAIL per check (INFO lines are not graded). Checks 1-4 park the drone 1.3 m to the side of the arm. The
curriculum term stays on, fixed at C0 (platform still, hover without drift); check 4 sets its level directly.

1. kin      the IK's URDF kinematics matches the simulated arm: TCP from FK of the measured joints vs the gripper
            body + TCP offset in ``link0`` (< 1 mm, < 0.1 deg)
2. hold     zero actions, platform still, 2 s: TCP drift < 1 mm (L2 envs stabilized with the IMU heave / yaw
            estimates: < 10 mm, the estimates' noise), arm drive torque below 95 % of the official maximum
3. step     full-scale TCP increments along +-x, +-y, +-z (0.5 s each, then 0.5 s zero): the TCP follows the target
            (largest lag < 3 cm, settles < 2 mm), joint speed within the filter limit, arm drive torque below 95 % of
            the maximum
4. base     platform motion at the hardest curriculum level (C3: 0.2-1.5 Hz, heave up to 10 cm, roll / pitch 6 deg),
            zero actions, 6 s: TCP drift in ``link0`` < 2 mm, arm torque below 95 % of the maximum
4b. gust    hovering drone (parked), the largest gust (``gust_force``, horizontal): largest offset from the hover
            target < 6 cm (the curriculum's big drift is about 4 cm; ``drone_pushed`` also needs contact)
5. grasp    scripted expert (drone hovering still in the grasp region, platform still): TCP 8 cm below the grasp
            point, up to it, close, keep tracking. The judge must confirm and hold in every env; prints the gripper
            angle at the confirmation (the range the judge needs) and the slip
6. empty    closing with no drone between the fingers: the judge fails the grasp as missed (and does not confirm
            while the fingers pass through the grip range)
7. sensor   actor measurement models (``mdp/sensors.py``), drone in the grasp region, platform at C2, TCP held 8 cm
            below the grasp point, half the envs at L1 and half at L2: marker in the camera view (> 50 % of the
            samples), drone estimate error against the true ``e^B`` (< 2 cm RMS, mostly delay x rate), valid samples
            (> 70 % of the samples in view: random misses on top), RMS error of the gravity direction (L1 < 0.6 deg:
            calibration offset, delay and occlusion holds; L2 < 1.0 deg), L1 position error (< 1 cm RMS), L2 yaw /
            position / velocity exactly 0 (with ``l2_imu``: surge / sway and their rates 0, the heave and yaw
            estimates scored as INFO numbers), all finite

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_v2_task.py physics=isaacsim_physx
"""

import argparse
import collections
import contextlib
import math
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import drone_grasp_rl.tasks  # noqa: F401

TASK = "DroneGraspRl-V2-Grasp-RB10"
PARKED = (0.55, 1.3, 0.75)
"""Drone grasp point in ``link0`` during checks 1-4 [m]: beside the arm, out of its moves."""

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--task", default=TASK, help="v2 task variant (e.g. DroneGraspRl-V2-Grasp-RB10-Stab)")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def main():
    import isaaclab.utils.math as math_utils

    from drone_grasp_rl.assets.arms import RB10_1300E_JOINT_NAMES, RB10_1300E_MAX_TORQUE
    from drone_grasp_rl.tasks.grasp_v2 import mdp
    from drone_grasp_rl.tasks.grasp_v2.env_cfg import GRASP_REGION
    from drone_grasp_rl.tasks.grasp_v2.kinematics import rotation_error

    torch.manual_seed(0)
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 60.0  # no time-outs during the checks
    env_cfg.curriculum.level.params["fixed_level"] = 0  # platform still, hover without drift or gusts
    env_cfg.actions.drone_hover.disturbance_std = 0.0
    env_cfg.events.drone_mass = None
    env_cfg.events.drone_com = None
    env_cfg.events.reset_drone.params["lower"] = PARKED
    env_cfg.events.reset_drone.params["upper"] = PARKED
    env_cfg.terminations.drone_lost.params["max_dist"] = 5.0  # the parked drone is 1.6 m from the arm base (limit 1.6)
    results = []

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        cleanup.callback(env.close)
        dev, n = env.device, env.num_envs
        robot = env.scene["robot"]
        arm = env.action_manager.get_term("arm_action")
        base = env.action_manager.get_term("base_motion")
        judge = mdp.get_judge(env)
        a_ids = [robot.joint_names.index(j) for j in RB10_1300E_JOINT_NAMES]
        tau_max = torch.tensor([RB10_1300E_MAX_TORQUE[j] for j in RB10_1300E_JOINT_NAMES], device=dev)
        env.reset()
        tm = env.termination_manager
        ended = collections.Counter()
        """Terminations since the last ``ended.clear()``, by term name."""

        def act(arm_a=None, close=False):
            a = torch.zeros(n, 4, device=dev)
            if arm_a is not None:
                a[:, :3] = arm_a
            a[:, 3] = -2.0 if close else 1.0  # close below the -1.16 threshold
            env.step(a)
            for t in tm.active_terms:
                if int(tm.get_term(t).sum()):
                    ended[t] += int(tm.get_term(t).sum())

        def torque_ratio():
            """Largest |drive torque| / maximum per arm joint over the envs, (6,) (end-of-step estimate, see
            ``TcpIncrementAction.drive_torque``)."""
            return (arm.drive_torque().abs() / tau_max).max(dim=0).values

        def fmt_tr(tr):
            return " ".join(f"{j} {float(x):.2f}" for j, x in zip(RB10_1300E_JOINT_NAMES, tr, strict=True))

        def to_tcp(points_w):
            """(N, K, 3) world points -> TCP frame."""
            tcp_w, q_w = judge.tcp_pose_w()
            k = points_w.shape[1]
            return math_utils.quat_apply_inverse(q_w[:, None].expand(-1, k, -1), points_w - tcp_w[:, None])

        # 1. kin
        for _ in range(30):
            act()
        p_fk, r_fk = arm.tcp_pose_b()
        tcp_w, q_w = judge.tcp_pose_w()
        bpos, bquat = arm.base_pose_w()
        p_sim = math_utils.quat_apply_inverse(bquat, tcp_w - bpos)
        r_sim = math_utils.matrix_from_quat(math_utils.quat_mul(math_utils.quat_conjugate(bquat), q_w))
        ep = float((p_fk - p_sim).norm(dim=-1).max())
        er = math.degrees(float(rotation_error(r_fk, r_sim).norm(dim=-1).max()))
        results.append(("kin", ep < 1e-3 and er < 0.1, f"FK vs sim TCP {ep * 1000:.3f} mm {er:.3f} deg"))
        fingers = [robot.body_names.index(b) for b in ("rh_p12_rn_l2", "rh_p12_rn_r2")]
        fpos = to_tcp(robot.data.body_link_pose_w.torch[:, fingers, :3])[0]
        results.append(
            (
                "INFO",
                None,
                f"TCP in link0 {[round(x, 4) for x in p_fk[0].tolist()]}; fingertip bodies in the TCP frame "
                f"l2 {[round(x, 3) for x in fpos[0].tolist()]} r2 {[round(x, 3) for x in fpos[1].tolist()]}",
            )
        )

        # 2. hold
        p0, _ = arm.tcp_pose_b()
        tr = torch.zeros(6, device=dev)
        for _ in range(60):
            act()
            tr = torch.maximum(tr, torque_ratio())
        drift_e = (arm.tcp_pose_b()[0] - p0).norm(dim=-1)
        # L2 envs whose stabilization uses the IMU heave / yaw estimates wander with the estimates' noise on a still
        # platform (bound 10 mm); every other env must hold within 1 mm
        bm = env.observation_manager._group_obs_term_cfgs["policy"]
        bm = bm[env.observation_manager.active_terms["policy"].index("base")].func
        imu_l2 = bm.l2 & bool(getattr(bm, "l2_imu", False) and arm.cfg.stabilize and arm.cfg.stabilize_l2_imu)
        drift = float(drift_e[~imu_l2].max()) if bool((~imu_l2).any()) else 0.0
        drift2 = float(drift_e[imu_l2].max()) if bool(imu_l2.any()) else 0.0
        results.append(
            (
                "hold",
                drift < 1e-3 and drift2 < 1e-2 and bool((tr < 0.95).all()),
                f"drift {drift * 1000:.3f} mm"
                + (f", L2 with the IMU estimates {drift2 * 1000:.1f} mm" if bool(imu_l2.any()) else "")
                + f", torque/max {fmt_tr(tr)}",
            )
        )

        # 3. step
        lag = settle = vmax = 0.0
        tr = torch.zeros(6, device=dev)
        for axis in range(3):
            for sign in (1.0, -1.0):
                a = torch.zeros(n, 3, device=dev)
                a[:, axis] = sign
                for _ in range(15):
                    act(a)
                    lag = max(lag, float((arm.pos_target - arm.tcp_pose_b()[0]).norm(dim=-1).max()))
                    vmax = max(vmax, float(robot.data.joint_vel.torch[:, a_ids].abs().max()))
                    tr = torch.maximum(tr, torque_ratio())
                for _ in range(15):
                    act()
                    tr = torch.maximum(tr, torque_ratio())
                settle = max(settle, float((arm.pos_target - arm.tcp_pose_b()[0]).norm(dim=-1).max()))
        vlim = float(arm._v_max.max())
        results.append(
            (
                "step",
                lag < 0.03 and settle < 2e-3 and vmax <= vlim * 1.1 and bool((tr < 0.95).all()),
                f"lag {lag * 1000:.1f} mm, settle {settle * 1000:.2f} mm, joint speed {vmax:.2f} rad/s (limit {vlim}), "
                f"torque/max {fmt_tr(tr)}",
            )
        )

        # 4. base motion at the hardest level (C3)
        all_ids = torch.arange(n, device=dev)
        base.set_level(all_ids, mdp.MAX_LEVEL)
        _, acc_bound = base.motion.peak()
        p0, _ = arm.tcp_pose_b()
        p0_w, _ = judge.tcp_pose_w()
        stab = arm.cfg.stabilize
        l2 = arm._l2_flags() if stab else None
        l2 = torch.zeros(n, dtype=torch.bool, device=dev) if l2 is None else l2.clone()
        world = torch.zeros(n, device=dev)
        drift = 0.0
        plate = 0.0
        tilt = 0.0
        tr = torch.zeros(6, device=dev)
        for _ in range(180):
            act()
            drift = max(drift, float((arm.tcp_pose_b()[0] - p0).norm(dim=-1).max()))
            world = torch.maximum(world, (judge.tcp_pose_w()[0] - p0_w).norm(dim=-1))
            plate = max(plate, float(base.command[:, :3].norm(dim=-1).max()))
            tilt = max(tilt, math.degrees(float(base.command[:, 3:5].abs().max())))
            tr = torch.maximum(tr, torque_ratio())
        w1 = float(world[~l2].max()) if bool((~l2).any()) else float("nan")
        w2 = float(world[l2].max()) if bool(l2.any()) else float("nan")
        # without (a) the TCP rides with the base (still in link0); with (a) the L1 envs hold it still in the world
        held = w1 < 0.03 if stab else drift < 2e-3
        results.append(
            (
                "base",
                held and bool((tr < 0.95).all()),
                f"C3{' with (a)' if stab else ''}: TCP drift in link0 {drift * 1000:.3f} mm, largest TCP move in the "
                f"world L1 {w1 * 100:.1f} cm / L2 {w2 * 100:.1f} cm ({int((~l2).sum())}/{int(l2.sum())} envs), "
                f"plate offset up to {plate * 100:.1f} cm, tilt up to "
                f"{tilt:.1f} deg, heave acceleration bound up to {float(acc_bound[:, 2].max()):.1f} m/s^2, "
                f"torque/max {fmt_tr(tr)}",
            )
        )
        base.set_level(all_ids, 0)
        for _ in range(30):  # the platform jumps back to zero: let the arm settle
            act()

        # 4b. gust on the hovering (parked) drone
        hover = env.action_manager.get_term("drone_hover")
        hover._gust_t[:, 0] = hover._time + 0.2
        kick = torch.zeros(n, 3, device=dev)
        kick[:, 0] = hover.cfg.gust_force[1]  # the largest gust, horizontal
        hover._gust_kick[:, 0] = kick
        gust_off = 0.0
        for _ in range(90):
            act()
            pos = env.scene["drone"].data.body_link_pose_w.torch[:, hover._body, :3]
            gust_off = max(gust_off, float((pos - hover.reference_pos_w).norm(dim=-1).max()))
        results.append(
            (
                "gust",
                gust_off < 0.06,
                f"{hover.cfg.gust_force[1]} N gust: largest offset from the hover target {gust_off * 100:.1f} cm",
            )
        )

        results.append(("ends", not ended, f"terminations during checks 1-4: {dict(ended) or 'none'}"))

        # 5. grasp (scripted expert)
        ev = env.event_manager.get_term_cfg("reset_drone")
        ev.params["lower"], ev.params["upper"] = GRASP_REGION
        env.reset()
        for _ in range(15):
            act()

        def grasp_b():
            bpos, bquat = arm.base_pose_w()
            return math_utils.quat_apply_inverse(bquat, judge.grasp_point_w() - bpos)

        def track(goal, close=False):
            act(((goal() - arm.pos_target) / arm.cfg.max_step).clamp(-1.0, 1.0), close)

        om = env.observation_manager
        names = om.active_terms["policy"]
        drone_m = om._group_obs_term_cfgs["policy"][names.index("drone")].func if "drone" in names else None
        seen_home = int(drone_m.marker_seen().sum()) if drone_m is not None else -1
        view_home = [float(x[0]) for x in drone_m.marker_view()] if drone_m is not None else []
        ended.clear()
        below = torch.tensor([0.0, 0.0, -0.08], device=dev)
        for _ in range(60):
            track(lambda: grasp_b() + below)
        e_below = float((arm.tcp_pose_b()[0] - (grasp_b() + below)).norm(dim=-1).max())
        seen_below = int(drone_m.marker_seen().sum()) if drone_m is not None else -1
        view_below = [float(x[0]) for x in drone_m.marker_view()] if drone_m is not None else []
        for _ in range(45):
            track(grasp_b)
        e_at = float((arm.tcp_pose_b()[0] - grasp_b()).norm(dim=-1).max())
        seen_at = int(drone_m.marker_seen().sum()) if drone_m is not None else -1
        view_at = [float(x[0]) for x in drone_m.marker_view()] if drone_m is not None else []
        fmt_view = "depth {:.3f} m, center ({:.0f}, {:.0f}) px, half edge {:.0f} px, facing cos {:.2f}".format
        results.append(
            (
                "INFO",
                None,
                f"marker in the wrist camera view (D456 color 640x480, depth 0.08-1.5 m, facing within 70 deg): TCP 8 "
                f"cm; start pose {seen_home}/{n} (env 0: {fmt_view(*view_home)}), TCP 8 cm "
                f"below the grasp point {seen_below}/{n} (env 0: {fmt_view(*view_below)}), at the grasp point "
                f"{seen_at}/{n} (env 0: {fmt_view(*view_at)})",
            )
        )
        approach_ends = dict(ended)
        done0 = judge.episodes_done.clone()
        tr = torch.zeros(6, device=dev)
        rm = env.reward_manager
        sums = torch.zeros(n, len(rm.active_terms), device=dev)
        live = torch.ones(n, dtype=torch.bool, device=dev)
        ended_by = [""] * n
        for _ in range(180):
            track(grasp_b, close=True)
            tr = torch.maximum(tr, torque_ratio())
            sums += rm._step_reward * env.step_dt * live.unsqueeze(-1).float()
            newly = live & (judge.episodes_done > done0)
            for i in newly.nonzero().flatten().tolist():
                ended_by[i] = ",".join(
                    t for t in env.termination_manager.active_terms if bool(env.termination_manager.get_term(t)[i])
                )
            live &= ~newly
            if not bool(live.any()):
                break
        finished = judge.episodes_done > done0
        succ = finished & (judge.last_phase == mdp.SUCCESS)
        ang = judge.last_confirm_angle[succ] if succ.any() else torch.zeros(1, device=dev)
        mean = sums.mean(dim=0)
        results.append(
            (
                "INFO",
                None,
                "scripted grasp reward sums from the close (env mean; success factor uses the check's 60 s episodes): "
                + ", ".join(f"{t} {float(v):.2f}" for t, v in zip(rm.active_terms, mean, strict=True))
                + f"; ended by {sorted(set(ended_by))}",
            )
        )
        results.append(
            (
                "grasp",
                bool(succ.all()) and bool((tr < 0.95).all()) and not approach_ends,
                f"success {int(succ.sum())}/{n}, terminations before the close {approach_ends or 'none'}, "
                f"finished {int(finished.sum())}, fail reasons "
                f"{judge.last_fail_reason.tolist()}; TCP error 8 cm below {e_below * 1000:.1f} mm, at the grasp point "
                f"{e_at * 1000:.1f} mm; grip angle {math.degrees(float(ang.min())):.1f}-"
                f"{math.degrees(float(ang.max())):.1f} deg, slip at the end up to "
                f"{float(judge.last_slip[succ].max() if succ.any() else 0) * 1000:.2f} mm, torque/max {fmt_tr(tr)}",
            )
        )

        # 6. empty close (drone parked)
        ev.params["lower"] = ev.params["upper"] = PARKED
        env.reset()
        for _ in range(15):
            act()
        done0 = judge.episodes_done.clone()
        peak = torch.zeros(n, device=dev)
        for _ in range(150):
            act(close=True)
            live = judge.episodes_done == done0
            peak = torch.where(live, torch.maximum(peak, judge.gripper_angle()), peak)
            if not bool(live.any()):
                break
        finished = judge.episodes_done > done0
        missed = finished & (judge.last_phase == mdp.FAILED) & (judge.last_fail_reason == 1)
        results.append(
            (
                "empty",
                bool(missed.all()),
                f"missed {int(missed.sum())}/{n} (last phases {judge.last_phase.tolist()}, reasons "
                f"{judge.last_fail_reason.tolist()}), largest angle before the end "
                f"{math.degrees(float(peak.min())):.2f}-{math.degrees(float(peak.max())):.2f} deg",
            )
        )

        # 7. sensor models (the TCP holds 8 cm below the grasp point: the marker in view)
        base_m = om._group_obs_term_cfgs["policy"][names.index("base")].func
        ev.params["lower"], ev.params["upper"] = GRASP_REGION
        env.reset()
        base.set_level(all_ids, 2)
        base_m.l2[:] = torch.arange(n, device=dev) % 2 == 1
        down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3)
        err_e, err_g1, err_g2, err_p1, valid, ages, seen = [], [], [], [], [], [], []
        finite, l2_zero = True, True
        # with l2_imu the L2 heave and yaw are IMU estimates (scored, INFO); surge, sway and their rates stay 0
        l2_imu = bool(getattr(base_m, "l2_imu", False))
        unknown = [3, 4, 5, 6, 7, 8, 9] if not l2_imu else [4, 5, 7, 8]
        err_hz, err_yaw = [], []
        for k in range(150):
            track(lambda: grasp_b() + below)
            if k < 30:
                continue
            seen.append(drone_m.visible_share)
            d_out, b_out = drone_m.out, base_m.out
            finite &= bool(torch.isfinite(d_out).all()) and bool(torch.isfinite(b_out).all())
            truth = drone_m._truth(env, "arm_action", "grasp_success")
            ok = d_out[:, 9] > 0.5
            valid.append(ok.float().mean())
            ages.append(d_out[:, 10].mean())
            err_e.append((d_out[:, :3] - truth[:, :3]).norm(dim=-1)[ok])
            bpos, bq = arm.base_pose_w()
            g_true = math_utils.quat_apply_inverse(bq, down)
            ang = torch.acos((b_out[:, :3] * g_true).sum(-1).clamp(-1.0, 1.0))
            l2 = base_m.l2
            err_g1.append(ang[~l2])
            err_g2.append(ang[l2])
            p_true = math_utils.quat_apply_inverse(base_m.q_rest, bpos - base_m.p_rest)
            err_p1.append((b_out[:, 4:7] - p_true).norm(dim=-1)[~l2])
            l2_zero &= bool((b_out[l2][:, unknown] == 0).all())
            if l2_imu:
                q_rel = math_utils.quat_mul(math_utils.quat_inv(base_m.q_rest), bq)
                yaw_true = math_utils.wrap_to_pi(math_utils.euler_xyz_from_quat(q_rel)[2])
                err_hz.append((b_out[:, 6] - p_true[:, 2])[l2])
                err_yaw.append(math_utils.wrap_to_pi(b_out[:, 3] - yaw_true)[l2])

        def rms(xs):
            x = torch.cat(xs)
            return float(x.square().mean().sqrt()) if x.numel() else float("nan")

        e_rms, p_rms = rms(err_e), rms(err_p1)
        g1, g2 = math.degrees(rms(err_g1)), math.degrees(rms(err_g2))
        v_share = float(torch.stack(valid).mean())
        s_share = float(torch.stack(seen).mean())
        results.append(
            (
                "sensor",
                finite
                and l2_zero
                and e_rms < 0.02
                and s_share > 0.5
                and v_share > 0.7 * s_share
                and g1 < 0.6
                and g2 < 1.0
                and p_rms < 0.01,
                f"C2, TCP 8 cm below: marker in view {s_share * 100:.0f} %, valid {v_share * 100:.0f} %, drone "
                f"estimate error {e_rms * 1000:.1f} mm RMS, mean age "
                f"{float(torch.stack(ages).mean()) * 1000:.0f} ms; gravity direction error RMS L1 {g1:.2f} deg, "
                f"L2 {g2:.2f} deg; L1 position error {p_rms * 1000:.1f} mm RMS; L2 unknowns zero {l2_zero}, "
                f"finite {finite}"
                + (
                    f"; L2 IMU heave error {rms(err_hz) * 1000:.1f} mm RMS, "
                    f"yaw {math.degrees(rms(err_yaw)):.2f} deg RMS"
                    if l2_imu
                    else ""
                ),
            )
        )

        # 8. warm start: episodes start inside the C3 motion; the drone stays at its sampled point of the rest frame
        # (or moves with the arm base, drone_asset_name)
        if base.cfg.warm_start:
            cm = env.curriculum_manager
            cm._term_cfgs[cm.active_terms.index("level")].params["fixed_level"] = mdp.MAX_LEVEL
            env.reset()
            speed0 = float(base.command_vel[:, :3].norm(dim=-1).min())
            t_rest, q_rest = base.base_pose_rest(all_ids)
            zero_w = env.scene.env_origins + torch.tensor(base.cfg.arm_base_zero, device=dev)
            bpos, bq = arm.base_pose_w()
            e_bp = float((bpos - zero_w - t_rest).norm(dim=-1).max())
            e_bq = math.degrees(float(math_utils.quat_error_magnitude(bq, q_rest).max()))
            grasp_b0 = env.event_manager.get_term_cfg("reset_drone").func.grasp_pos_b
            if base.cfg.drone_asset_name:
                g_frame, g_b = "base frame", math_utils.quat_apply_inverse(bq, judge.grasp_point_w() - bpos)
            else:
                g_frame, g_b = "rest frame", judge.grasp_point_w() - zero_w
            e_g = float((g_b - grasp_b0).norm(dim=-1).max())
            tr = torch.zeros(6, device=dev)
            for _ in range(15):
                act()
                tr = torch.maximum(tr, torque_ratio())
            results.append(
                (
                    "warm",
                    e_bp < 2e-3 and e_bq < 0.2 and e_g < 5e-3 and speed0 > 1e-3 and bool((tr < 0.95).all()),
                    f"C3 reset: arm base vs the command's pose {e_bp * 1000:.2f} mm {e_bq:.3f} deg, drone grasp point "
                    f"vs the sampled start ({g_frame}) {e_g * 1000:.2f} mm, slowest plate speed at t = 0 "
                    f"{speed0 * 100:.1f} cm/s, torque/max over 0.5 s {fmt_tr(tr)}",
                )
            )

        # 9. predictor slot: e(tau) against the true future at C2 (warm start), the TCP first 8 cm below the grasp
        # point (marker in view), then at it (marker out of view); baseline: the held relative estimate e^B. Pass 1
        # without the drone's hover drift (the base part: PASS / FAIL), pass 2 with the C2 drift (INFO: the held
        # drone point does not follow the drone's own drift while the marker is lost)
        if "future" in names:
            fut_cfg = om._group_obs_term_cfgs["policy"][names.index("future")]
            fut_m = fut_cfg.func
            # score against the true future in the slot's own definition (the critic's term keeps "tcp_now")
            fut_rel = fut_cfg.params.get("relative_to", "held")
            hover = env.action_manager.get_term("drone_hover")
            cm = env.curriculum_manager
            cm._term_cfgs[cm.active_terms.index("level")].params["fixed_level"] = 2
            ev.params["lower"], ev.params["upper"] = GRASP_REGION
            tau_ids = {0.0: 0, 0.5: 5, 1.0: 10}
            zero3 = torch.zeros(3, device=dev)
            finite = True
            for drift in (False, True):
                env.reset()
                if not drift:
                    hover._amp.zero_()
                acc = collections.defaultdict(list)
                alive = torch.ones(n, dtype=torch.bool, device=dev)  # no reset since the start (scored envs)
                ended.clear()
                for k in range(240):
                    at_grasp = k >= 150
                    track(lambda at_grasp=at_grasp: grasp_b() + (zero3 if at_grasp else below))
                    alive &= ~tm.dones
                    if k < 60 or 150 <= k < 180:
                        continue
                    fo = fut_m.out
                    finite &= bool(torch.isfinite(fo).all())
                    e_p = fo[:, :48].view(n, 16, 3)
                    e_t = mdp.true_future(env, relative_to=fut_rel)[:, :48].view(n, 16, 3)
                    e_h = drone_m.out[:, :3]
                    l2 = base_m.l2
                    where = "grasp" if at_grasp else "below"
                    for tau, j in tau_ids.items():
                        for lvl, mask in (("L1", ~l2 & alive), ("L2", l2 & alive)):
                            acc[(where, lvl, tau, "pred")].append((e_p[:, j] - e_t[:, j]).norm(dim=-1)[mask])
                            acc[(where, lvl, tau, "hold")].append((e_h - e_t[:, j]).norm(dim=-1)[mask])

                def mm(key, acc=acc):
                    return rms(acc[key]) * 1000

                parts = []
                for where in ("below", "grasp"):
                    for lvl in ("L1", "L2"):
                        cells = " ".join(
                            f"{tau:.1f}s {mm((where, lvl, tau, 'pred')):.0f}/{mm((where, lvl, tau, 'hold')):.0f}"
                            for tau in tau_ids
                        )
                        parts.append(f"{where} {lvl} {cells}")
                msg = (
                    f"C2 {'with' if drift else 'without'} drone drift, e(tau) relative to {fut_rel} "
                    f"({int(alive.sum())}/{n} envs without a reset, "
                    f"ends {dict(ended) or 'none'}), e(tau) error RMS [mm] predicted / held e^B: "
                )
                if drift:
                    results.append(("INFO", None, msg + "; ".join(parts)))
                    continue
                ok = all(mm((w, "L1", 1.0, "pred")) < min(30.0, mm((w, "L1", 1.0, "hold"))) for w in ("below", "grasp"))
                ok &= mm(("grasp", "L1", 0.0, "pred")) < mm(("grasp", "L1", 0.0, "hold"))
                results.append(("future", finite and ok, msg + "; ".join(parts)))

        # print before leaving the launch context: closing the app ends the process
        print("\n==== check_v2_task ====")
        for name, ok, msg in results:
            tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
            print(f"{tag}  {name:6s} {msg}", flush=True)


if __name__ == "__main__":
    main()
