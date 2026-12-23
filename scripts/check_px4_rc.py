"""Check the transmitter path of PX4 SITL without the transmitter (scripted sticks), as used by rc_deploy.py.

Ported from the data collection repo's ``check_rc.py`` (R-tests), plus what the episodes here add:

    R1 handover: centered sticks -> PX4 position mode; drift while holding
    R2 axes: each stick +0.5 for 2 s, then released: direction (drone yaw frame), the knock reference while moving
       (the drone itself) and after the release (where PX4 holds)
    R2 full stick: right then left at full stick, released: the tilt stays below 12 deg (PX4 defaults: 17.6)
    R3 signal loss: back to offboard, holding where the drone is (not flying back to the reset position)
    R4 handover again once the signal is back and the sticks are centered
    R5 deploy (Z) and motor stop (X) with the gripper open: killed_open, reset; right after it taken back,
       no new takeoff, deploy cleared; the drone stays at the new reset position; handed over again

No policy (the arm stays still). PX4 must be built (INSTALL.md section 6):

    OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim --extra px4 python scripts/check_px4_rc.py
"""

import argparse
import contextlib
import math
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--px4_dir", type=str, default=None)
parser.add_argument("--warmup", type=float, default=120.0)
parser.add_argument(
    "--drone", default="iris", choices=["iris", "spry_plus", "mavic3"], help="Drone (tasks/grasp/drone_flight.py)."
)
add_launcher_args(parser)
args_cli = parser.parse_args()
sys.argv = sys.argv[:1]  # resolve_task_config parses the command line again (it failed on any option here)
args_cli.headless = True


def main():
    import gymnasium as gym
    import numpy as np
    import torch

    import isaaclab.utils.math as math_utils

    from isaaclab_tasks.utils import resolve_task_config

    import drone_grasp_rl.tasks  # noqa: F401
    from drone_grasp_rl.tasks.grasp.drone_flight import use_drone
    from drone_grasp_rl.tasks.grasp.mdp.drone_px4 import px4_controller_from
    from drone_grasp_rl.tasks.grasp.mdp.judge import FAIL_REASONS, get_judge

    task = "DroneGraspRl-Grasp-UR5"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = 300.0
    env_cfg.disable_randomization()
    env_cfg.curriculum = None
    env_cfg.events.reset_drone.params["near_fraction"] = 0.0
    env_cfg.terminations.grasp_success.params["manual_kill"] = True
    env_cfg.actions.drone_hover = px4_controller_from(
        env_cfg.actions.drone_hover,
        setpoint="rc",
        preset_weights={"static": 1.0},
        rc_port="script",
        require_deploy=True,
        px4_dir=args_cli.px4_dir,
        command_port=None,
    )
    use_drone(env_cfg, args_cli.drone)
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"[rc] {'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(task, cfg=env_cfg)
        cleanup.callback(env.close)
        env.reset()
        base = env.unwrapped
        dt = base.step_dt
        px4 = base.action_manager.get_term("drone_hover")
        cleanup.callback(px4.close)
        judge = get_judge(base)
        drone = base.scene["drone"]
        body = drone.body_names.index(px4.cfg.body_name)
        rc = px4.rc.rc  # ScriptedRcInput
        c = px4._cmds[0]
        act = torch.zeros(1, base.action_manager.total_action_dim, device=base.device)
        ended = []

        def step(seconds):
            for _ in range(max(1, round(seconds / dt))):
                _, _, term, trunc, _ = env.step(act)
                if bool(term[0] | trunc[0]):
                    ended.append(int(judge.last_fail_reason[0]))

        def pose():
            p = drone.data.body_link_pose_w.torch[0, body]
            yaw = float(math_utils.euler_xyz_from_quat(p[3:7].unsqueeze(0))[2][0])
            return p[:3].cpu().numpy().astype(float), yaw

        def knock_dist():
            return float((drone.data.body_link_pose_w.torch[0, body, :3] - px4.reference_pos_w[0]).norm())

        def wait_mode(mode, limit):
            t = 0.0
            while c.mode != mode and t < limit:
                step(0.1)
                t += 0.1
            return t

        # R0: takeoff
        t = 0.0
        while not bool(px4.ready.all()) and t < args_cli.warmup:
            step(0.5)
            t += 0.5
        check("R0 takeoff", bool(px4.ready.all()), f"ready after {t:.1f} s, mode {c.mode}")
        reset_pos, _ = pose()

        # R1: handover
        rc.set((0.0, 0.0, 0.0, 0.0))
        t = wait_mode("POSCTL", 15.0)
        p0, _ = pose()
        step(5.0)
        p1, _ = pose()
        check(
            "R1 handover",
            c.mode == "POSCTL" and c.want_manual and np.linalg.norm(p1 - p0) < 0.05,
            f"POSCTL after {t:.1f} s, drift in 5 s {1000 * np.linalg.norm(p1 - p0):.0f} mm, "
            f"knock distance {1000 * knock_dist():.0f} mm",
        )

        # R2: axes (pitch forward, roll right, throttle up, yaw right = clockwise from above)
        for k, (name, expect) in enumerate(
            (("pitch", "forward"), ("roll", "right"), ("throttle", "up"), ("yaw", "clockwise"))
        ):
            sticks = [0.0, 0.0, 0.0, 0.0]
            sticks[k] = 0.5
            pa, ya = pose()
            rc.set(sticks)
            step(1.0)
            moving_knock = knock_dist()
            step(1.0)
            pb, yb = pose()
            rc.set((0.0, 0.0, 0.0, 0.0))
            step(3.0)
            held_knock = knock_dist()
            d = pb - pa
            fwd, left = math.cos(ya) * d[0] + math.sin(ya) * d[1], -math.sin(ya) * d[0] + math.cos(ya) * d[1]
            dyaw = math.degrees(math.remainder(yb - ya, 2 * math.pi))
            moved = {"forward": fwd, "right": -left, "up": d[2], "clockwise": -dyaw}[expect]
            check(
                f"R2 {name}",
                moved > (5.0 if expect == "clockwise" else 0.05),
                f"{expect} {moved:.2f} {'deg' if expect == 'clockwise' else 'm'} in 2 s (body fwd {fwd:.2f}, left "
                f"{left:.2f}, up {d[2]:.2f} m, yaw {dyaw:.0f} deg); knock distance while moving "
                f"{1000 * moving_knock:.0f} mm, 3 s after release {1000 * held_knock:.0f} mm",
            )

        # R2 full stick: right, left, released; the tilt stays gentle (MPC_ACC_HOR / MPC_JERK_MAX set at the handover;
        # with PX4's defaults the drone tilted 17.6 deg here, now about 10 deg at the reversal)
        def tilt_deg():
            q = drone.data.body_link_pose_w.torch[0, body, 3:7]  # (x, y, z, w)
            return math.degrees(2.0 * math.asin(min(1.0, float(q[:2].norm()))))

        tilts = []
        for sticks, seconds in (((0.0, 1.0, 0.0, 0.0), 1.0), ((0.0, -1.0, 0.0, 0.0), 1.0), ((0.0, 0.0, 0.0, 0.0), 2.5)):
            rc.set(sticks)
            for _ in range(round(seconds / dt)):
                step(dt)
                tilts.append(tilt_deg())
        detail = f"max tilt {max(tilts):.1f} deg (full right 1 s, left 1 s, released)"
        check("R2 full stick tilt", max(tilts) < 12.0, detail)

        # R3: signal loss -> offboard hold in place
        p_lost, _ = pose()
        rc.set(None)
        t = wait_mode("OFFBOARD", 5.0)
        step(3.0)
        p3, _ = pose()
        check(
            "R3 signal loss",
            c.mode == "OFFBOARD" and not c.want_manual and np.linalg.norm(p3 - p_lost) < 0.05,
            f"OFFBOARD after {t:.1f} s, 3 s later {1000 * np.linalg.norm(p3 - p_lost):.0f} mm from the loss point "
            f"(reset position {1000 * np.linalg.norm(p3 - reset_pos):.0f} mm away)",
        )

        # R4: handover again
        rc.set((0.0, 0.0, 0.0, 0.0))
        t = wait_mode("POSCTL", 10.0)
        check("R4 handover again", c.mode == "POSCTL", f"POSCTL after {t:.1f} s")

        # R5: deploy, motor stop with the gripper open, reset
        rc.set((0.0, 0.4, 0.0, 0.0))  # fly off the reset position first
        step(2.0)
        rc.set((0.0, 0.0, 0.0, 0.0))
        step(2.0)
        msg = px4.request_deploy(torch.tensor([0]))
        deployed = bool(px4.deployed[0])
        takeoffs = px4.retakeoffs
        px4.request_kill([0])
        n_end = len(ended)
        step(dt)
        reason = ended[-1] if len(ended) > n_end else None
        p_new, _ = pose()  # the new episode's reset position
        manual_after, mode_after = c.want_manual, c.mode
        step(1.0)
        p5, _ = pose()
        check(
            "R5 deploy / kill / reset",
            deployed
            and reason == 4
            and not bool(px4.deployed[0])
            and px4.retakeoffs == takeoffs
            and not manual_after
            and np.linalg.norm(p5 - p_new) < 0.05,
            f"{msg}; episode ended {FAIL_REASONS.get(reason, reason)}; right after the reset: transmitter "
            f"{'on' if manual_after else 'taken back'} (reported mode {mode_after}, PX4 heartbeat is 1 Hz), deployed "
            f"{bool(px4.deployed[0])}, new takeoffs {px4.retakeoffs - takeoffs}; 1 s later "
            f"{1000 * np.linalg.norm(p5 - p_new):.0f} mm from the reset position",
        )
        t = wait_mode("POSCTL", 15.0)
        check("R5 handover after the reset", c.mode == "POSCTL", f"POSCTL after {t:.1f} s")

    print(f"[rc] {sum(results)}/{len(results)} passed", flush=True)
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
