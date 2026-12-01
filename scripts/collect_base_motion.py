"""Record Stewart platform motion sequences for the base-motion predictor (``train_base_motion_predictor.py``).

Runs a policy on a Stewart student task (the arm moves and loads the platform as in the grasp task) and saves, per
environment and policy step, the deployable predictor input (``mdp.base_motion_features``: FK pose and rates, base
IMU) and the target (``mdp.stewart_future_pose`` relative to the FK pose, x5: the commanded future platform poses),
plus the reset flags. Default motion mix and full motion size (the training conditions); a recorded ship motion with
``env.actions.base_motion.replay_file=<file> env.actions.base_motion.replay_split=train --base_preset big``.
``env.actions.base_motion.continuous=True`` keeps the platform moving across the grasp episodes
(``StewartMotionCfg.continuous``): the reset flags then mark only the switches to a new motion, so the sequences
run up to ``continuous_segment_s`` instead of one episode.

Usage (from the repository root):

    uv run --extra isaacsim python scripts/collect_base_motion.py \\
        --task DroneGraspRl-Grasp-UR5-Stewart-Future-Student --agent rsl_rl_distillation_cfg_entry_point \\
        --checkpoint logs/rsl_rl/drone_grasp_ur5_student/<run>/model_1499.pt --steps 3000 \\
        --out outputs/base_motion/train.pt
"""

import argparse
import contextlib
import os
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
parser.add_argument("--task", type=str, default="DroneGraspRl-Grasp-UR5-Stewart-Future-Student")
parser.add_argument("--agent", type=str, default="rsl_rl_distillation_cfg_entry_point")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=3000, help="Policy steps (30 Hz).")
parser.add_argument("--student_history", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--base_preset", type=str, default=None, help="One motion preset (big = recorded size on replay).")
parser.add_argument("--out", type=str, required=True)
add_launcher_args(parser)
parser.set_defaults(device=None)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def main():
    from drone_grasp_rl.tasks.grasp import mdp

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.curriculum.base_motion.params["initial"] = 1.0
    if args_cli.base_preset is not None:
        env_cfg.actions.base_motion.preset_weights = {args_cli.base_preset: 1.0}
    if hasattr(env_cfg.observations, "student"):
        env_cfg.observations.student.history_length = args_cli.student_history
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
            runner.load(args_cli.checkpoint, load_cfg={"actor": True, "critic": True, "iteration": True})
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        raw = env.unwrapped
        n, steps = args_cli.num_envs, args_cli.steps
        feats = torch.zeros(n, steps, 18)
        targets = torch.zeros(n, steps, 30)
        fresh = torch.zeros(n, steps, dtype=torch.bool)
        motion = raw.action_manager.get_term("base_motion")
        obs = env.get_observations()
        with torch.inference_mode():
            for k in range(steps):
                obs, _, dones, _ = env.step(policy(obs))
                feats[:, k] = mdp.base_motion_features(raw).cpu()
                targets[:, k] = 5.0 * mdp.stewart_future_pose(raw, source="fk").cpu()
                # a new motion starts (its time is back at 0): every reset, or in continuous mode only a switch
                fresh[:, k] = (dones.bool() & (motion._time == 0.0)).cpu()
                if k % 500 == 0:
                    print(f"[collect] step {k}/{steps}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
        torch.save({"features": feats, "targets": targets, "fresh": fresh, "step_dt": raw.step_dt}, args_cli.out)
        print(f"[collect] wrote {args_cli.out}: {n} envs x {steps} steps")


if __name__ == "__main__":
    main()
