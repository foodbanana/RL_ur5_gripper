"""Check the student image augmentation (``mdp.image_aug``): saves, per env, the rendered RGB, the keep mask (drone
and gripper) over it, the augmented RGB and the augmented depth channel, at a few steps with zero arm actions.

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_image_aug.py --mode train --out outputs/check_image_aug_train.png
    uv run --extra isaacsim python scripts/check_image_aug.py --mode heldout --out outputs/check_image_aug_heldout.png
"""

import argparse
import contextlib
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=6)
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher")
parser.add_argument("--mode", default="train", choices=["off", "train", "heldout", "blank"])
parser.add_argument("--steps", type=int, nargs="+", default=[2, 30])
parser.add_argument("--out", default="outputs/check_image_aug.png")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import drone_grasp_rl.tasks  # noqa: F401
    from drone_grasp_rl.tasks.grasp_v2 import mdp

    torch.manual_seed(0)
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.student_image.image.params["mode"] = args_cli.mode
    env_cfg.observations.student_image.image.params["p_aug"] = 1.0

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        cleanup.callback(env.close)
        n = env.num_envs
        term = env.observation_manager._group_obs_term_cfgs["student_image"][0].func
        env.reset()
        act = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
        rows = []
        for t in range(max(args_cli.steps) + 1):
            obs, *_ = env.step(act)
            if t in args_cli.steps:
                raw = mdp.wrist_rgbd(env)
                if args_cli.mode == "off":
                    diff = (obs["student_image"] - raw).abs().max()
                    print(f"off mode: max |student_image - wrist_rgbd| = {diff:.3e}")
                out = env.scene["wrist_cam"].data.output
                d = out["distance_to_image_plane"]
                d = getattr(d, "torch", d)[..., :1].float().permute(0, 3, 1, 2)
                keep = term._keep_mask(env, d)
                c, u, v = term.drone_projection(env)
                cam = env.scene["wrist_cam"]
                for i in range(n):
                    di = d[i, 0]
                    far = di[torch.isfinite(di) & (di > 0.2)]
                    q = torch.quantile(far, torch.tensor([0.05, 0.5], device=far.device)) if far.numel() else far
                    print(
                        f"t{t} e{i} c_cam {c[i].tolist()} uv ({u[i]:.0f},{v[i]:.0f}) depth>0.2 p5/p50 {q.tolist()} "
                        f"keep {keep[i].float().mean():.3f}"
                    )
                print(
                    "cam pos",
                    getattr(cam.data.pos_w, "torch", cam.data.pos_w)[0].tolist(),
                    "quat_ros",
                    getattr(cam.data.quat_w_ros, "torch", cam.data.quat_w_ros)[0].tolist(),
                )
                rows.append((t, raw.cpu(), keep.cpu(), obs["student_image"].cpu()))
        fig, axes = plt.subplots(n * len(rows), 4, figsize=(8, 1.6 * n * len(rows)))
        for r, (t, raw, keep, aug) in enumerate(rows):
            for i in range(n):
                ax = axes[r * n + i]
                rgb = raw[i, :3].permute(1, 2, 0).numpy()
                over = rgb.copy()
                over[keep[i, 0].numpy()] = 0.5 * over[keep[i, 0].numpy()] + 0.5 * torch.tensor([0.0, 1.0, 1.0]).numpy()
                ax[0].imshow(rgb)
                ax[1].imshow(over)
                ax[2].imshow(aug[i, :3].permute(1, 2, 0).numpy())
                ax[3].imshow(aug[i, 3].numpy(), cmap="viridis", vmin=0, vmax=1)
                ax[0].set_ylabel(f"t{t} e{i}", fontsize=6)
                for a in ax:
                    a.set_xticks([])
                    a.set_yticks([])
        for a, title in zip(axes[0], ["rendered", "keep mask (cyan)", f"{args_cli.mode} RGB", "depth"], strict=True):
            a.set_title(title, fontsize=7)
        fig.tight_layout(pad=0.2)
        fig.savefig(args_cli.out, dpi=110)
        print(f"saved {args_cli.out}; keep share {keep.float().mean():.3f}")


if __name__ == "__main__":
    main()
