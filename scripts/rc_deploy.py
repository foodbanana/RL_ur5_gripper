"""Deploy observation mode: fly the drone with the Radiolink transmitter while a trained policy runs.

One environment, PX4 SITL flies the drone (built outside the repo, see INSTALL.md section 6). Each episode:

1. The drone hovers at the task's reset position (PX4 offboard) and the arm waits.
2. Center the sticks: the drone is handed to the transmitter (PX4 position mode). Fly it where you like.
3. **Z** (in the Isaac Sim window, or ``python scripts/drone_cmd.py deploy``): the policy starts.
4. **X** (or ``drone_cmd.py kill``): stop the drone motors when you judge it grasped; the judge then checks the hold
   for 2.5 s (held / slip / dropped). Stopping while the gripper is open fails at once (``killed_open``).
5. The episode also ends when the arm knocks the drone: more than 10 cm from where PX4 holds it (judged on the
   axes whose sticks are released, as there is no "where it should be" while you move it), or after
   ``--episode_s``. Then everything resets and you take the drone again (center the sticks).

The run is paced to wall time when the simulation is faster (the sticks are read in wall time); the real-time
factor is printed. It runs on the CPU by default (``--device cuda:0`` for the GPU): one environment is overhead-bound,
about 1.8x real time on the CPU and 0.3x on the GPU (headless, with PX4). Every policy step is logged to
``outputs/px4/<time>/rc_deploy.csv``.

Usage (from the repository root):

    OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim --extra px4 python scripts/rc_deploy.py \\
        --checkpoint logs/rsl_rl/drone_grasp_ur5/<run>/model_<n>.pt --viz kit
    # without the transmitter (sticks stay centered; test the keys): --rc_port script
    # another drone (estimated thrust values, tasks/grasp/drone_flight.py): --drone spry_plus | mavic3
    # Mavic 3 with turning propellers (piece visual):
    #     --drone_usd src/drone_grasp_rl/assets/data/drones/mavic3/mavic3.usda
"""

import argparse
import contextlib
import csv
import sys
import time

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

TASK = "DroneGraspRl-Grasp-UR5"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument(
    "--drone", default="iris", choices=["iris", "spry_plus", "mavic3"], help="Drone (tasks/grasp/drone_flight.py)."
)
parser.add_argument(
    "--drone_usd", default=None, help="Use this USD for the drone (e.g. the Mavic 3 pieces, whose propellers turn)."
)
parser.add_argument("--task", type=str, default=TASK, help="Grasp task variant.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="Agent config entry point.")
parser.add_argument("--rc_port", type=str, default=None, help="Serial port of the Pico ('script': no transmitter).")
parser.add_argument("--px4_dir", type=str, default=None, help="PX4-Autopilot folder (default $PX4_AUTOPILOT_DIR).")
parser.add_argument("--episode_s", type=float, default=120.0, help="Longest episode [s] (training: 12 s).")
parser.add_argument("--no_dr", action="store_true", help="Turn off the domain randomization.")
parser.add_argument("--no_realtime", action="store_true", help="Do not slow the simulation down to wall time.")
parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many policy steps (tests).")
parser.add_argument("--px4_warmup", type=float, default=120.0, help="Longest simulated time [s] for the takeoff.")
parser.add_argument("--seed", type=int, default=0)
add_launcher_args(parser)
# one environment: the CPU runs it faster than real time (about 1.8x with PX4, headless); on the GPU the step overhead
# of a single environment made it 3x slower than real time, and the sticks are read in wall time
parser.set_defaults(device="cpu")
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


class Keys:
    """Z / X in the Isaac Sim window (only with a GUI). Events are queued and handled between steps."""

    def __init__(self):
        self.pending, self._sub = [], None
        try:
            import carb.input
            import omni.appwindow

            window = omni.appwindow.get_default_app_window()
            keyboard = window.get_keyboard() if window is not None else None
            if keyboard is None:
                return
            self._carb = carb.input
            self._input = carb.input.acquire_input_interface()
            self._kb = keyboard
            self._sub = self._input.subscribe_to_keyboard_events(keyboard, self._on_key)
        except Exception as e:  # noqa: BLE001  (headless: no window, use drone_cmd.py)
            print(f"[rc_deploy] no keyboard ({e!r}); use python scripts/drone_cmd.py deploy / kill", flush=True)

    @property
    def active(self) -> bool:
        return self._sub is not None

    def _on_key(self, event, *args):
        if event.type == self._carb.KeyboardEventType.KEY_PRESS:
            if event.input == self._carb.KeyboardInput.Z:
                self.pending.append("deploy")
            elif event.input == self._carb.KeyboardInput.X:
                self.pending.append("kill")
        return True

    def take(self) -> list[str]:
        out, self.pending = self.pending, []
        return out

    def close(self):
        if self._sub is not None:
            self._input.unsubscribe_to_keyboard_events(self._kb, self._sub)
            self._sub = None


def main():
    from drone_grasp_rl.tasks.grasp.drone_flight import use_drone
    from drone_grasp_rl.tasks.grasp.mdp import frame_pos_b, tcp_in_grasp_frame
    from drone_grasp_rl.tasks.grasp.mdp.drone_control import drone_target_pos_b
    from drone_grasp_rl.tasks.grasp.mdp.drone_px4 import px4_controller_from
    from drone_grasp_rl.tasks.grasp.mdp.judge import FAIL_REASONS, HELD, get_judge

    judge_phases = ("approach", "grasped", "killed", "held", "failed")

    torch.manual_seed(args_cli.seed)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = args_cli.episode_s
    env_cfg.events.reset_drone.params["near_fraction"] = 0.0  # the reference reset positions
    if args_cli.no_dr:
        env_cfg.disable_randomization()
    env_cfg.terminations.grasp_success.params["manual_kill"] = True
    env_cfg.actions.drone_hover = px4_controller_from(
        env_cfg.actions.drone_hover,
        setpoint="rc",
        preset_weights={"static": 1.0},  # the drone holds still until you take it
        rc_env=0,
        rc_port=args_cli.rc_port,
        require_deploy=True,
        px4_dir=args_cli.px4_dir,
        seed=args_cli.seed,
    )
    use_drone(env_cfg, args_cli.drone)
    if args_cli.drone_usd is not None:
        env_cfg.scene.drone.spawn.usd_path = args_cli.drone_usd
    env_cfg.actions.drone_hover.spin_propellers = True  # propellers turn while the motors run (SPRY+, Mavic 3 pieces)
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        cleanup.callback(env.close)
        runner = create_rsl_rl_runner(env, agent_cfg)
        if getattr(agent_cfg, "class_name", "") == "DistillationRunner":
            runner.load(args_cli.checkpoint, load_cfg={"student": True, "teacher": True, "iteration": True})
        else:
            runner.load(
                args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True}
            )
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base = env.unwrapped
        dt = base.step_dt
        judge = get_judge(base)
        px4 = base.action_manager.get_term("drone_hover")
        cleanup.callback(px4.close)
        cmd = px4._cmds[0]
        keys = Keys()
        cleanup.callback(keys.close)

        # takeoff with the arm still
        zeros = torch.zeros(1, env.num_actions, device=base.device)
        with torch.no_grad():
            for _ in range(int(args_cli.px4_warmup / dt)):
                env.step(zeros)
                if bool(px4.ready.all()):
                    break
            else:
                raise RuntimeError(f"PX4 not ready after {args_cli.px4_warmup} s: {px4.status()}")
        env.reset()
        obs = env.get_observations()
        how = "Z / X in the Isaac Sim window" if keys.active else "python scripts/drone_cmd.py deploy / kill"
        print(
            f"[rc_deploy] ready. Center the sticks to take the drone, {how}: start the policy / stop the motors. "
            f"Log: {px4.run_dir / 'rc_deploy.csv'}",
            flush=True,
        )

        log_file = open(px4.run_dir / "rc_deploy.csv", "w", newline="")  # noqa: SIM115
        cleanup.callback(log_file.close)
        log = csv.writer(log_file)
        log.writerow([
            "t_sim", "t_wall", "episode", "event", "deployed", "manual", "px4_mode", "pitch", "roll", "throttle",
            "yaw", "drone_x", "drone_y", "drone_z", "hold_x", "hold_y", "hold_z", "knock_dist", "tcp_grasp_dist",
            "force_right", "force_left", "judge_phase",
        ])  # fmt: skip

        episode, steps, outcomes = 0, 0, []
        t0_wall, t_sim, last_report = time.monotonic(), 0.0, 0.0
        was_deployed, was_killed, was_manual = False, False, False
        while args_cli.max_steps is None or steps < args_cli.max_steps:
            events = []
            for k in keys.take():
                try:
                    msg = px4.request_deploy(torch.tensor([0])) if k == "deploy" else px4.request_kill([0])
                except ValueError as e:
                    msg = str(e)
                print(f"[rc_deploy] t {t_sim:7.1f} s  {msg}", flush=True)
            with torch.inference_mode():
                actions = policy(obs)
            actions = torch.where(px4.deployed.view(-1, 1), actions, torch.zeros_like(actions))
            obs, _, dones, _ = env.step(actions)
            steps += 1
            t_sim += dt

            # events from the keys or drone_cmd.py, read from the state
            deployed, killed, manual = bool(px4.deployed[0]), bool(judge.was_killed[0]), bool(cmd.want_manual)
            events += [name for name, now, before in (
                ("deploy", deployed, was_deployed), ("motor_stop", killed, was_killed),
                ("handover", manual, was_manual), ("takeback", not manual, not was_manual),
            ) if now and not before]  # fmt: skip
            was_deployed, was_killed, was_manual = deployed, killed, manual
            drone_b = frame_pos_b(base, "drone")[0]
            hold_b = drone_target_pos_b(base)[0]
            right, left = judge.finger_forces()
            sticks = px4.rc.sticks if px4.rc.sticks is not None else (float("nan"),) * 4
            if bool(dones[0]):
                phase, reason = int(judge.last_phase[0]), int(judge.last_fail_reason[0])
                fired = [
                    k for k in base.termination_manager.active_terms if bool(base.termination_manager.get_term(k)[0])
                ]
                outcome = "held" if phase == HELD else FAIL_REASONS.get(reason, "+".join(fired) or "?")
                outcomes.append(outcome)
                events.append(f"end:{outcome}")
                print(f"[rc_deploy] t {t_sim:7.1f} s  episode {episode} ended: {outcome}; reset (center the sticks, "
                      f"then Z)", flush=True)  # fmt: skip
                episode += 1
            log.writerow([
                f"{t_sim:.3f}", f"{time.monotonic() - t0_wall:.3f}", episode, "|".join(events),
                int(px4.deployed[0]), int(cmd.want_manual), cmd.mode, *[f"{x:.3f}" for x in sticks],
                *[f"{x:.4f}" for x in drone_b.tolist()], *[f"{x:.4f}" for x in hold_b.tolist()],
                f"{(drone_b - hold_b).norm():.4f}", f"{tcp_in_grasp_frame(base)[0].norm():.4f}",
                f"{float(right[0]):.2f}", f"{float(left[0]):.2f}", judge_phases[int(judge.phase[0])],
            ])  # fmt: skip

            wall = time.monotonic() - t0_wall
            if not args_cli.no_realtime and t_sim > wall:
                time.sleep(t_sim - wall)
            if t_sim - last_report >= 10.0:
                last_report = t_sim
                rtf = t_sim / max(1e-6, time.monotonic() - t0_wall)
                print(f"[rc_deploy] t {t_sim:7.1f} s  real-time factor {rtf:.2f}, mode {cmd.mode}, deployed "
                      f"{bool(px4.deployed[0])}, episodes {dict((o, outcomes.count(o)) for o in set(outcomes))}",
                      flush=True)  # fmt: skip
        print(f"[rc_deploy] {episode} episodes: {dict((o, outcomes.count(o)) for o in set(outcomes))}", flush=True)


if __name__ == "__main__":
    main()
