"""Wrist-camera depth of the gripper alone, per gripper opening, for the marker view model's finger occlusion test.

The fingers of the RH-P12 sit fixed in front of the wrist D456 except for the opening, so what they hide in the image
depends only on the gripper joint. This renders the wrist camera with the drone made invisible (its physics unchanged),
the base still and the arm holding, while the gripper closes from open to closed, and keeps the depth along the optical
axis of every pixel closer than ``--near`` [m] (the gripper and camera housing; farther = 0, nothing in front). Saved:
``openings`` (K,) rad of ``rh_r1_joint`` and ``depth`` (K, H, W) float16 at the D456 field of view (``H x W`` = the
render size, intrinsics = D456 640 x 480 scaled by ``W / 640``); read by ``mdp.sensors.drone_estimate``
(``view_finger_mask``). A preview PNG is written next to it.

    OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync --extra isaacsim python scripts/gen_finger_mask.py
"""

import argparse
import contextlib
import sys
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

p = argparse.ArgumentParser()
p.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher")
p.add_argument("--width", type=int, default=256)
p.add_argument("--height", type=int, default=192)
p.add_argument("--near", type=float, default=0.25)
p.add_argument("--openings", type=int, default=12)
p.add_argument("--out", default="src/drone_grasp_rl/tasks/grasp_v2/mdp/data/wrist_finger_depth_rh_p12_d456.npz")
add_launcher_args(p)
args, hydra_args = setup_preset_cli(p, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def main():
    import numpy as np

    import drone_grasp_rl.tasks  # noqa: F401
    from drone_grasp_rl.assets.grippers import GRIPPER_CLOSED_POS, GRIPPER_JOINT_NAME

    cfg, _ = resolve_task_config(args.task, "rsl_rl_gru_m_cfg_entry_point")
    cfg.scene.num_envs = 2
    cfg.seed = 0
    cfg.curriculum.level.params["fixed_level"] = 0
    cfg.scene.wrist_cam.width = args.width
    cfg.scene.wrist_cam.height = args.height
    cfg.observations.student_image.image.params["mode"] = "off"
    with launch_simulation(cfg, args), contextlib.ExitStack() as st:
        env = gym.make(args.task, cfg=cfg)
        st.callback(env.close)
        u = env.unwrapped
        dev = u.device
        from pxr import UsdGeom

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for e in range(u.num_envs):
            UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_{e}/Drone")).MakeInvisible()
        base = u.action_manager.get_term("base_motion")
        base.motion.a.zero_()
        base.keep_motion = True
        env.reset()
        robot = u.scene["robot"]
        jid = robot.joint_names.index(GRIPPER_JOINT_NAME)
        cam = u.scene["wrist_cam"]
        # gripper slot in the action vector
        start = 0
        for name, term in zip(u.action_manager.active_terms, u.action_manager._terms.values(), strict=True):
            if name == "gripper_action":
                g0 = start
            start += term.action_dim
        act = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=dev)
        q_all, d_all = [], []
        t_close = int(4.0 / u.step_dt)
        for t in range(10 + t_close):
            act[:, g0] = -2.0 if t >= 10 else 0.0  # below the close threshold -1.16: close (latched)
            env.step(act)
            if bool((u.episode_length_buf == 0).any()) and t > 0:
                print("episode reset at step", t, "- stopping")
                break
            u.sim.forward()
            u.sim.render()
            cam.update(0.0, force_recompute=True)
            q_all.append(float(robot.data.joint_pos.torch[0, jid]))
            d_all.append(cam.data.output["distance_to_image_plane"][0, :, :, 0].clone())
        q = np.array(q_all)
        print(f"opening range {q.min():.4f} .. {q.max():.4f} rad (closed cmd {GRIPPER_CLOSED_POS})")
        targets = np.linspace(q.min(), q.max(), args.openings)
        idx = [int(np.argmin(np.abs(q - x))) for x in targets]
        depth = torch.stack([d_all[i] for i in idx]).nan_to_num(0.0, posinf=0.0)
        depth = torch.where((depth > 0.0) & (depth < args.near), depth, 0.0).cpu().numpy().astype(np.float16)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, openings=q[idx].astype(np.float32), depth=depth, near=np.float32(args.near))
        share = (depth > 0).mean(axis=(1, 2))
        print("saved", out, "openings", np.round(q[idx], 3).tolist(), "covered share", np.round(share, 3).tolist())
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(2, (args.openings + 1) // 2, figsize=(3 * ((args.openings + 1) // 2), 5.2))
        for k, ax in enumerate(axs.flat):
            if k >= args.openings:
                ax.axis("off")
                continue
            img = np.where(depth[k] > 0, depth[k].astype(np.float32), np.nan)
            ax.imshow(img, vmin=0.0, vmax=args.near, cmap="viridis")
            ax.set_title(f"q {q[idx[k]]:.2f} rad, {100 * share[k]:.0f}%", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"Wrist D456 depth of the gripper alone (< {args.near} m), {args.width}x{args.height}", fontsize=10
        )
        fig.tight_layout()
        fig.savefig(out.with_suffix(".png"), dpi=90)


if __name__ == "__main__":
    main()
