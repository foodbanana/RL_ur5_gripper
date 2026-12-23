"""Check the PX4 SITL drone controller (``DronePX4Controller``) without a policy.

Runs ``DroneGraspRl-Grasp-UR5`` with the arm still, the drone flown by PX4 SITL (one process per environment), and
prints:

1. warm-up: simulated time until every PX4 has booted, armed, taken off and settled on its target;
2. hover: static for 30 s (error to the target, mean, per-axis spread, tilt), then each moving preset for 8 s
   (PX4 gets position setpoints only, so moving presets lag a little);
3. reset: the error right after all drones are teleported to new targets (the EKF2 vision reset);
4. motor stop: environment 0's motors are cut for 1 s (the drone falls, PX4 sees a still twin), then all reset;
   the drone must fly again at once without a new takeoff;
5. command: a ``goto`` 5 cm up through the command handler (as ``scripts/drone_cmd.py`` does).

PX4-Autopilot must be built (INSTALL.md, "PX4 SITL").

Usage (from the repository root):

    uv run --extra isaacsim --extra px4 python scripts/check_px4.py --num_envs 2
"""

import argparse
import contextlib
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import drone_grasp_rl.tasks  # noqa: F401
from drone_grasp_rl.tasks.grasp.drone_flight import use_drone

TASK = "DroneGraspRl-Grasp-UR5"
PRESETS = ["static", "small", "mid", "big"]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--px4_dir", type=str, default=None)
parser.add_argument(
    "--drone", default="iris", choices=["iris", "spry_plus", "mavic3"], help="Drone (tasks/grasp/drone_flight.py)."
)
parser.add_argument("--drone_usd", default=None, help="Use this USD for the drone (e.g. an asset under test).")
parser.add_argument("--warmup", type=float, default=120.0, help="Longest warm-up [s, simulated].")
parser.add_argument("--trace", type=float, default=5.0, help="Print the drone states every this many seconds.")
parser.add_argument("--hover_time", type=float, default=30.0, help="Static hover measurement [s].")
parser.add_argument("--trace_reset", action="store_true", help="Print the drone states every 0.25 s after the reset.")
add_launcher_args(parser)
parser.set_defaults(device=None)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def main():
    from drone_grasp_rl.tasks.grasp.mdp.drone_px4 import px4_controller_from

    torch.manual_seed(0)
    env_cfg, _ = resolve_task_config(TASK, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 600.0
    env_cfg.events.reset_drone.params["near_fraction"] = 0.0
    env_cfg.actions.drone_hover.preset_weights = dict.fromkeys(PRESETS, 1.0)
    env_cfg.curriculum = None  # terminations and rewards stay (rewards look them up); the arm stays still
    env_cfg.terminations.drone_knocked.params["max_distance"] = 100.0  # no resets when the stopped drone falls
    env_cfg.disable_randomization()
    env_cfg.actions.drone_hover = px4_controller_from(
        env_cfg.actions.drone_hover, judge_term=None, setpoint="command", px4_dir=args_cli.px4_dir, command_port=None
    )
    flight = use_drone(env_cfg, args_cli.drone)
    if args_cli.drone_usd is not None:
        env_cfg.scene.drone.spawn.usd_path = args_cli.drone_usd
    print(
        f"[drone] {args_cli.drone}: mass {flight.mass:.3f} kg, max thrust {flight.max_thrust:.1f} N "
        f"(thrust/weight {flight.thrust_to_weight:.2f}), rotor k {flight.rotor_constant:.3g}, c "
        f"{flight.rolling_moment_coefficient:.3g}, max {flight.max_rotor_velocity:.0f} rad/s, hover command "
        f"{flight.hover_command:.3f}",
        flush=True,
    )
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(TASK, cfg=env_cfg).unwrapped
        cleanup.callback(env.close)
        px4 = env.action_manager.get_term("drone_hover")
        cleanup.callback(px4.close)
        drone = env.scene["drone"]
        body = drone.body_names.index(px4.cfg.body_name)
        n, dev, dt = env.num_envs, env.device, env.step_dt
        act = torch.zeros(n, env.action_manager.total_action_dim, device=dev)

        def error():
            return drone.data.body_link_pose_w.torch[:, body, :3] - px4.reference_pos_w

        def trace(t):
            """Phase, PX4 mode, error to the target and PX4's estimate error per drone [mm]."""
            true = drone.data.body_link_pose_w.torch[:, body, :3]
            parts = []
            for st in px4.status():
                i = st["env"]
                err = [round(1000 * v) for v in error()[i].tolist()]
                est = st["estimate_w"]
                est_err = (
                    None if est is None else [round(1000 * (a - b)) for a, b in zip(est, true[i].tolist(), strict=True)]
                )
                parts.append(f"env{i} {st['phase']} {st['mode']} armed={st['armed']} err={err} est-true={est_err}")
            print(f"[px4] {t:5.1f} s: " + "; ".join(parts), flush=True)

        def run(seconds, record=True):
            errs, tilts = [], []
            for _ in range(int(seconds / dt)):
                env.step(act)
                if record:
                    errs.append(error().norm(dim=-1))
                    q = drone.data.body_link_pose_w.torch[:, body, 3:7]
                    tilts.append(torch.rad2deg(2 * torch.asin(q[:, :2].norm(dim=-1).clamp(max=1.0))))
            return (torch.stack(errs), torch.stack(tilts)) if record else None

        env.reset()
        with torch.inference_mode():
            # 1. warm-up
            for k in range(int(args_cli.warmup / dt)):
                env.step(act)
                if bool(px4.ready.all()):
                    break
                if k % int(args_cli.trace / dt) == 0:
                    trace(k * dt)
            else:
                raise RuntimeError(f"PX4 not ready after {args_cli.warmup} s: {px4.status()}")
            print(f"[px4] 1. all {n} drones ready after {k * dt:.1f} s (simulated)")

            # 2. hover: static for --hover_time (the data collection repo: 30 s, RMS 19.5 mm, per-axis std 8-10 mm,
            #    tilt max 0.23 deg), then each moving preset for 8 s
            px4._handle({"cmd": "preset", "name": "static"})
            run(1.0, record=False)
            axis, tilts = [], []
            for _ in range(int(args_cli.hover_time / dt)):
                env.step(act)
                axis.append(error().clone())
                q = drone.data.body_link_pose_w.torch[:, body, 3:7]
                tilts.append(torch.rad2deg(2 * torch.asin(q[:, :2].norm(dim=-1).clamp(max=1.0))))
            axis, tilts = 1000 * torch.stack(axis), torch.stack(tilts)  # (T, N, 3) mm, (T, N) deg
            for i in range(n):
                a = axis[:, i]
                rms = a.norm(dim=-1).square().mean().sqrt()
                print(
                    f"[px4] 2. static env{i} {args_cli.hover_time:.0f} s: RMS {rms:.1f} mm, "
                    f"mean {[round(v, 1) for v in a.mean(0).tolist()]} mm, per-axis std "
                    f"{[round(v, 1) for v in a.std(0).tolist()]} mm, max tilt {tilts[:, i].max():.2f} deg"
                )
            for preset in ("small", "mid", "big"):
                px4._handle({"cmd": "preset", "name": preset})
                errs, tilts = run(8.0)
                e = 1000 * errs[int(1.0 / dt) :]
                print(
                    f"[px4] 2. {preset:6s}: tracking error RMS {e.square().mean().sqrt():.1f} mm, "
                    f"max {e.max():.1f} mm, "
                    f"max tilt {tilts.max():.2f} deg, ready {px4.ready.tolist()}"
                )

            # 3. reset (teleport to new targets)
            px4._handle({"cmd": "preset", "name": "static"})
            env.reset()
            if args_cli.trace_reset:
                errs = []
                for k in range(int(2.0 / dt)):
                    env.step(act)
                    errs.append(error().norm(dim=-1))
                    if k % max(1, int(0.25 / dt)) == 0:
                        trace((k + 1) * dt)
                errs = torch.stack(errs)
            else:
                errs, _ = run(2.0)
            print(
                f"[px4] 3. after a reset: max error in the first 2 s {1000 * errs.max():.1f} mm, "
                f"at 2 s {1000 * errs[-1].max():.1f} mm, ready {px4.ready.tolist()}, new takeoffs {px4.retakeoffs}, "
                f"twin settles over time {px4.unsettled}"
            )

            # 4. motor stop of env 0 for 1 s
            mask = torch.zeros(n, dtype=torch.bool, device=dev)
            mask[0] = True
            original = px4._motors_off
            px4._motors_off = lambda: mask
            z0 = float(drone.data.body_link_pose_w.torch[0, body, 2])
            run(1.0, record=False)
            fall = z0 - float(drone.data.body_link_pose_w.torch[0, body, 2])
            px4._motors_off = original
            env.reset()
            errs, _ = run(2.0)
            print(
                f"[px4] 4. motor stop: env 0 fell {100 * fall:.0f} cm in 1 s; after the reset max error "
                f"{1000 * errs[:, 0].max():.1f} mm, at 2 s {1000 * errs[-1, 0]:.1f} mm, ready {bool(px4.ready[0])}, "
                f"new takeoffs {px4.retakeoffs}, twin settles over time {px4.unsettled}"
            )

            # 5. command: 5 cm up
            res = px4._handle({"cmd": "nudge", "delta": [0.0, 0.0, 0.05]})
            z_before = drone.data.body_link_pose_w.torch[:, body, 2].clone()
            run(2.0, record=False)
            dz = drone.data.body_link_pose_w.torch[:, body, 2] - z_before
            print(f"[px4] 5. nudge +5 cm (ok {res['ok']}): drones rose {[round(100 * v, 1) for v in dz.tolist()]} cm")
            print(f"[px4] logs: {px4.run_dir}")


if __name__ == "__main__":
    main()
