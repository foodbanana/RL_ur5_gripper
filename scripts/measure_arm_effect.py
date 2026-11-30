"""Measure how much the arm's motion moves the Stewart top plate: paired environments on the same base motion.

The first half of the environments runs a policy (approach, grasp, hold the drone: arm reactions and the drone's
weight after the motors stop), the second half holds the arm still with the gripper open. Each pair replays the same
motion from the same start (the second half's replay starts are copied from the first half at every reset) and only
the time limit ends episodes (the other terminations are off, the judge never confirms the hold), so both halves
reset together. The difference of the
top-plate pose (true plate relative to the base plate) between a pair is the arm's effect, reported per axis next to
the motion's own size and the plate's tracking error of the command (the user's Gazebo arm study, same idea).

Usage (from the repository root):

    uv run --extra isaacsim python scripts/measure_arm_effect.py \\
        --task DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student \\
        --checkpoint logs/rsl_rl/drone_grasp_ur5_student/<run>/model_1499.pt --pairs 256 --episodes 3 \\
        env.actions.base_motion.replay_file=$PWD/src/drone_grasp_rl/assets/data/base_motion/pohang00_rpy.npz \\
        env.actions.base_motion.replay_split=test
"""

import argparse
import contextlib
import sys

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

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", type=str, default="DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student")
parser.add_argument("--agent", type=str, default="rsl_rl_distillation_cfg_entry_point")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--pairs", type=int, default=256)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--base_preset", type=str, default="big")
parser.add_argument("--student_history", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
add_launcher_args(parser)
parser.set_defaults(device=None)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def plate_pose(env) -> torch.Tensor:
    """True top-plate pose relative to the base plate: x, y, z offset from the center pose [m], roll, pitch, yaw."""
    from drone_grasp_rl.tasks.grasp import mdp

    # the "true" current pose of stewart_future_pose with a zero horizon gives command(t) - pose; the pose itself
    # is command(t) minus that
    term = env.action_manager.get_term("base_motion")
    return term.command - mdp.stewart_future_pose(env, horizons=(0.0,), source="true")


def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    n = 2 * args_cli.pairs
    env_cfg.scene.num_envs = n
    env_cfg.seed = args_cli.seed
    env_cfg.actions.base_motion.preset_weights = {args_cli.base_preset: 1.0}
    env_cfg.curriculum.base_motion.params.update(initial=1.0, final=1.0)
    env_cfg.observations.student.history_length = args_cli.student_history
    # only the time limit ends episodes, so both halves reset together; the judge (grasp_success) stays (it stops the
    # drone motors after the grasp) but never confirms the hold
    env_cfg.terminations.grasp_success.params["hold_time"] = 1.0e6
    for name in ("grasp_failed", "drone_knocked", "protective_stop"):
        setattr(env_cfg.terminations, name, None)
    for name, term in list(vars(env_cfg.rewards).items()):  # rewards reading the removed terminations (unused here)
        keys = getattr(term, "params", {}).get("term_keys") if term is not None else None
        if keys is not None and keys != "grasp_success":
            setattr(env_cfg.rewards, name, None)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        cleanup.callback(env.close)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint, load_cfg={"student": True, "teacher": True, "iteration": True})
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        raw = env.unwrapped
        p = args_cli.pairs
        motion = raw.action_manager.get_term("base_motion").motion
        attr = "start" if hasattr(motion, "start") else "phase"
        orig_reset = motion.reset

        def paired_reset(env_ids, scale):
            orig_reset(env_ids, scale)
            for name in (attr, "scale", "omega") if attr == "phase" else (attr, "scale"):
                buf = getattr(motion, name)
                buf[p:] = buf[:p]

        motion.reset = paired_reset
        obs, _ = env.reset()
        steps = int(args_cli.episodes * raw.max_episode_length)
        hold = torch.zeros(p, raw.action_manager.total_action_dim, device=raw.device)
        hold[:, 6] = 1.0  # gripper open
        diffs, sizes, track_m, track_h = [], [], [], []
        with torch.inference_mode():
            for _ in range(steps):
                act = policy(obs)
                act[p:] = hold
                obs, _, _, _ = env.step(act)
                if raw.episode_length_buf[0] < 30:  # skip the 1 s fade-in after each reset
                    continue
                pose = plate_pose(raw)
                cmd = raw.action_manager.get_term("base_motion").command
                diffs.append(pose[:p] - pose[p:])
                sizes.append(pose[p:])
                track_m.append(pose[:p] - cmd[:p])
                track_h.append(pose[p:] - cmd[p:])
        d, s, tm, th = (torch.cat(x) for x in (diffs, sizes, track_m, track_h))
        names = ("x [mm]", "y [mm]", "z [mm]", "roll [deg]", "pitch [deg]", "yaw [deg]")
        unit = torch.tensor([1000.0] * 3 + [57.2958] * 3, device=d.device)
        print(f"[arm] {p} pairs x {steps} steps (fade-in skipped), base preset {args_cli.base_preset}")
        print(
            "[arm] axis: arm effect (moving - held) std / p99 |.| / max | motion std | tracking error RMS moving / held"
        )
        for a, name in enumerate(names):
            da, sa = d[:, a] * unit[a], s[:, a] * unit[a]
            print(
                f"[arm]   {name:11s}: {da.std():.4f} / {da.abs().quantile(0.99):.4f} / {da.abs().max():.4f}"
                f" | {sa.std():.4f} | {(tm[:, a] * unit[a]).pow(2).mean().sqrt():.4f}"
                f" / {(th[:, a] * unit[a]).pow(2).mean().sqrt():.4f}"
            )


if __name__ == "__main__":
    main()
