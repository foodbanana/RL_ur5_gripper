# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Student wrist camera check (Step 2a): build the ``-Cam`` task, drive the arm with the tuned grasp-aware MPC so the
drone comes into view, measure the policy steps per second with rendering, and save a few RGB and depth frames.

Usage (desktop):

    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync --extra isaacsim python scripts/check_v2_wrist_camera.py \
        --num_envs 256

Output: ``outputs/check_v2_wrist_camera/<name>/`` with ``rgb_<step>.png`` and ``depth_<step>.png`` (a grid of the first
16 envs) and ``summary.json`` (steps per second, image statistics, share of frames where the drone covers pixels).
"""

import argparse
import contextlib
import json
import os
import sys
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Cam")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--name", default="d456_128x96")
add_launcher_args(parser)
args_cli, rest = parser.parse_known_args()
sys.argv = [sys.argv[0]] + rest


def main():
    import gymnasium as gym
    import numpy as np
    import torch

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config

    import drone_grasp_rl.tasks  # noqa: F401
    from drone_grasp_rl.tasks.grasp_v2.baselines import TUNED_MPC_GRASP, BaselineCfg, GraspMpcBaseline

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.actions.arm_action.stabilize = False
    out_dir = os.path.join("outputs", "check_v2_wrist_camera", args_cli.name)
    os.makedirs(out_dir, exist_ok=True)
    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(env.close)
        u = env.unwrapped
        ctrl = GraspMpcBaseline(u, BaselineCfg(**TUNED_MPC_GRASP))
        cam = u.scene["wrist_cam"]
        env.reset()
        saves = {30, 60, 90, 120}
        cover, t_render = [], 0.0
        with torch.inference_mode():
            for i in range(args_cli.steps):
                act = ctrl()
                t0 = time.time()
                _, _, term, trunc, _ = env.step(act)
                torch.cuda.synchronize()
                if i >= 10:
                    t_render += time.time() - t0
                ctrl.reset(term | trunc)
                depth = cam.data.output["distance_to_image_plane"][..., 0]
                near = torch.nan_to_num(depth, posinf=0.0).lt(0.5) & torch.nan_to_num(depth, posinf=0.0).gt(0.0)
                cover.append(near.float().mean(dim=(1, 2)).mean().item())
                if i in saves:
                    rgb = cam.data.output["rgb"][:16, ..., :3].cpu().numpy()
                    d = (
                        torch.nan_to_num(cam.data.output["distance_to_image_plane"][:16, ..., 0], posinf=0.0)
                        .cpu()
                        .numpy()
                    )
                    h, w = rgb.shape[1:3]
                    grid = np.zeros((4 * h, 4 * w, 3), dtype=np.uint8)
                    dgrid = np.zeros((4 * h, 4 * w), dtype=np.uint8)
                    for k in range(min(16, rgb.shape[0])):
                        r, c = divmod(k, 4)
                        grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = rgb[k]
                        dgrid[r * h : (r + 1) * h, c * w : (c + 1) * w] = np.clip(d[k] / 1.5 * 255, 0, 255)
                    from PIL import Image

                    Image.fromarray(grid).save(os.path.join(out_dir, f"rgb_{i:03d}.png"))
                    Image.fromarray(dgrid).save(os.path.join(out_dir, f"depth_{i:03d}.png"))
        sps = (args_cli.steps - 10) * args_cli.num_envs / max(t_render, 1e-6)
        summary = {
            "task": args_cli.task,
            "num_envs": args_cli.num_envs,
            "image": [int(cam.cfg.width), int(cam.cfg.height)],
            "env_steps_per_s": sps,
            "near_pixel_share_mean": float(np.mean(cover)),
            "near_pixel_share_last50": float(np.mean(cover[-50:])),
            "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        print(json.dumps(summary, indent=1))
        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
