"""Record the attention weights (structures A, B) or the gate and auxiliary predictions (structure C) of an attention
student while it grasps, and draw the interpretation figures (``docs/attention_grasp_structures.md`` 14).

Runs the policy deterministically and saves, for the first ``--record_envs`` environments and every policy step:
the attention weights of each block (A: base time tokens 65 = 60 past + 5 future, marker readings 10; B: intercept
candidates 10, marker readings 10) or the gate (C, 64) and the auxiliary outputs and targets, plus the episode
context (episode step, close command, judge phase, FK plate height, marker reading age). ``--plot`` writes heat maps
(time x token) of the first episodes of environment 0 with the close command and the plate height under them.

Usage (from the repository root):

    uv run --extra isaacsim python scripts/record_attention.py --task DroneGraspRl-Grasp-UR5-Stewart-AttnA-Student \\
        --checkpoint logs/rsl_rl/drone_grasp_ur5_attention/<run>/model_<n>.pt --steps 720 --out outputs/attention/a \\
        --plot [--base_preset big] [env.actions.base_motion.replay_file=... replay_zones=[near_coastal]]
"""

import argparse
import contextlib
import os
import sys

import gymnasium as gym
import numpy as np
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
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--record_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=720, help="Policy steps (30 Hz).")
parser.add_argument("--base_preset", type=str, default="big")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--plot", action="store_true")
parser.add_argument("--plot_only", action="store_true", help="Only redraw the figures from <out>/attention.npz.")
add_launcher_args(parser)
parser.set_defaults(device=None)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def plot(path_npz: str, out_dir: str, block_names: list[str], token_labels: list[list[float]], episodes: int = 2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = {k: v[:, 0] for k, v in np.load(path_npz).items()}  # environment 0: (T, dim)
    step = d["episode_step"][:, 0]
    starts = np.flatnonzero(step == 0)
    starts = starts if starts.size and starts[0] == 0 else np.insert(starts, 0, 0)
    ends = list(starts[1:]) + [len(step)]
    for e, (a, b) in enumerate(zip(starts[:episodes], ends[:episodes], strict=False)):
        t = np.arange(a, b) / 30.0
        has_att = "att0" in d
        maps = [d[f"att{i}"][a:b] for i in range(len(block_names))] if has_att else [d["gate"][a:b]]
        labels = token_labels if has_att else [list(range(maps[0].shape[1]))]
        names = block_names if has_att else ["gate (64)"]
        fig, axes = plt.subplots(len(maps) + 1, 1, figsize=(10, 2.6 * (len(maps) + 1)), sharex=True)
        for ax, m, lab, name in zip(axes, maps, labels, names, strict=False):
            im = ax.imshow(
                m.T, aspect="auto", origin="lower", extent=(t[0], t[-1], -0.5, m.shape[1] - 0.5), cmap="Reds"
            )
            ticks = np.linspace(0, m.shape[1] - 1, min(6, m.shape[1])).astype(int)
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{lab[i]:+.2f}" if isinstance(lab[i], float) else str(lab[i]) for i in ticks])
            ax.set_ylabel(name)
            fig.colorbar(im, ax=ax, pad=0.01)
        closing = d["closing"][a:b, 0]
        ax = axes[-1]
        ax.plot(t, d["plate_z"][a:b, 0] * 1000, label="plate z (FK) [mm]")
        ax.plot(t, d["marker_age"][a:b, 0] * 100, label="marker age x100 [s]")
        if not has_att:  # C: the auxiliary future prediction (0.3 s plate z change) against its target
            ax.plot(t, d["aux_future"][a:b, 14] / 5 * 1000, label="predicted dz(+0.3 s) [mm]")
            ax.plot(t, d["targets"][a:b, 6 + 14] / 5 * 1000, ls=":", label="true dz(+0.3 s) [mm]")
        if closing.any():
            tc = t[np.argmax(closing > 0)]
            for x in axes:
                x.axvline(tc, color="k", ls="--", lw=1)
        ax.set_xlabel("episode time [s] (dashed: close command)")
        ax.legend(loc="upper right", fontsize=8)
        fig.suptitle(f"{os.path.basename(out_dir)}: env 0, episode {e}, outcome phase {int(d['phase'][b - 1, 0])}")
        fig.tight_layout()
        out = os.path.join(out_dir, f"attention_env0_ep{e}.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"[attention] wrote {out}")


def _plot_from_cfg(agent_cfg):
    model_cfg = agent_cfg.student
    blocks = getattr(model_cfg, "attention_blocks", None) or []
    names = ["+".join(b) for b in blocks]
    labels = [sum((list(model_cfg.token_groups[g]["tau"]) for g in b), []) for b in blocks]
    plot(os.path.join(args_cli.out, "attention.npz"), args_cli.out, names, labels)


def main():
    from drone_grasp_rl.tasks.grasp.mdp.judge import get_judge

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    if args_cli.plot_only:
        _plot_from_cfg(agent_cfg)
        return
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.actions.base_motion.preset_weights = {args_cli.base_preset: 1.0}
    env_cfg.curriculum.base_motion.params.update(initial=1.0, final=1.0)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    args_cli.device = env_cfg.sim.device
    os.makedirs(args_cli.out, exist_ok=True)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        cleanup.callback(env.close)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint, load_cfg={"student": True, "teacher": True, "iteration": True})
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        raw = env.unwrapped
        r = args_cli.record_envs
        rec: dict[str, list] = {}

        def add(key, value):
            rec.setdefault(key, []).append(value[:r].detach().float().cpu().numpy())

        obs = env.get_observations()
        with torch.inference_mode():
            for _ in range(args_cli.steps):
                actions = policy(obs)
                for i, w in enumerate(getattr(policy, "last_attention", [])):
                    add(f"att{i}", w)
                if getattr(policy, "last_gate", None) is not None:
                    add("gate", policy.last_gate)
                    add("aux_drone", policy.aux_out["drone"])
                    add("aux_future", policy.aux_out["future"])
                    add("targets", obs["bel_targets"])
                add("episode_step", raw.episode_length_buf[:, None])
                add("closing", raw.action_manager.get_term("gripper_action").closing[:, None])
                add("phase", get_judge(raw).phase[:, None])
                add("plate_z", raw.__dict__["_drone_grasp_fk_term"]._pose[:, 2:3])
                add("marker_age", raw.__dict__["_drone_grasp_marker_term"]._age[:, None])
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
        path = os.path.join(args_cli.out, "attention.npz")
        np.savez(path, **{k: np.stack(v) for k, v in rec.items()})
        print(f"[attention] wrote {path}: {', '.join(f'{k} {np.stack(v).shape}' for k, v in rec.items())}")
        if args_cli.plot:
            _plot_from_cfg(agent_cfg)


if __name__ == "__main__":
    main()
