"""Draw where an intercept-attention student (structure B or G) aims to grasp: its candidate / grid points projected
into the wrist camera image (and optionally an outside view), colored and sized by the attention weight
(``docs/attention_grasp_structures.md`` 14.2 / 17, like the red foothold points of the attention map encoding paper).

Structure I (image patch tokens, ``--block 1``): the attention over the 12 x 16 patches of the policy's own wrist
image as a heat map on that image (``<out>/image``, 4x upscaled), no extra camera.

Each token of the first attention block (B: ``att_catch``, 10 candidates; G: ``att_grid``, 270 grid points) is a
target point for the TCP in the arm base frame (where the grasp point will be relative to the arm base at its time
tau). It is drawn at that place in the arm base frame now (current base pose), so the red points show where the
gripper is headed. Saves PNG frames per policy step (``<out>/wrist``, ``<out>/scene`` with ``--scene``); encode them
with ``tools/lerobot_export/frames_to_mp4.py``.

Usage (from the repository root):

    uv run --extra isaacsim python scripts/render_attention_overlay.py \\
        --task DroneGraspRl-Grasp-UR5-Stewart-AttnG-Student \\
        --checkpoint logs/rsl_rl/drone_grasp_ur5_attention/<run>/model_1499.pt --steps 300 \\
        --out outputs/attention_overlay/attnG [--scene] [--base_preset big]
"""

import argparse
import contextlib
import math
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
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--steps", type=int, default=300, help="Policy steps (30 Hz).")
parser.add_argument("--base_preset", type=str, default="big")
parser.add_argument("--hover", type=str, default="mid")
parser.add_argument("--scene", action="store_true", help="Also render an outside view with the same points.")
parser.add_argument("--eye", type=float, nargs=3, default=(1.6, -1.4, 2.0))
parser.add_argument("--lookat", type=float, nargs=3, default=(0.5, 0.0, 1.5))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--block", type=int, default=0, help="Attention block to draw (I: 1, the image patches).")
parser.add_argument("--out", type=str, required=True)
add_launcher_args(parser)
parser.set_defaults(device=None)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def look_at_quat(eye, target):
    """Quaternion (x, y, z, w) turning the world-convention camera (+x forward, +z up) toward the target."""
    dx, dy, dz = (t - e for t, e in zip(target, eye, strict=True))
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return (-sy * sp, cy * sp, sy * cp, cy * cp)


def project(cam, points_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World points (M, 3) of environment 0 -> pixel coordinates (M, 2) and a visibility mask (in front)."""
    import isaaclab.utils.math as math_utils

    pos = cam.data.pos_w.torch[0]
    quat = cam.data.quat_w_ros.torch[0]  # ROS optical frame: +z forward, +y down
    k = cam.data.intrinsic_matrices.torch[0]
    p = math_utils.quat_apply_inverse(quat.expand(points_w.shape[0], 4), points_w - pos)
    z = p[:, 2].clamp(min=1e-4)
    uv = torch.stack([k[0, 0] * p[:, 0] / z + k[0, 2], k[1, 1] * p[:, 1] / z + k[1, 2]], dim=-1)
    return uv, p[:, 2] > 0.02


def draw(rgb, uv, visible, weights, taus, label):
    """Points as red discs (radius and opacity by attention / max), weakest first; the best tau as text."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w = weights / weights.max().clamp(min=1e-9)
    scale = img.size[0] / 640.0
    for i in torch.argsort(w).tolist():
        if not visible[i]:
            continue
        u, v = uv[i].tolist()
        r = (2.0 + 9.0 * w[i].item()) * scale
        a = int(40 + 215 * w[i].item())
        d.ellipse((u - r, v - r, u + r, v + r), fill=(255, int(200 * (1 - w[i].item())), 0, a), outline=(0, 0, 0, a))
    out = Image.alpha_composite(img, layer)
    best = int(torch.argmax(weights))
    ImageDraw.Draw(out).text(
        (8, 8), f"{label}  max attention {weights.max().item():.3f} at tau {taus[best]:.1f} s", fill=(255, 255, 255)
    )
    return out.convert("RGB")


def heat_overlay(image, weights, grid, label, scale=4):
    """Policy image (4, H, W) in [0, 1] and patch attention (T,) -> RGB with a jet heat map (alpha by weight)."""
    import numpy as np
    from PIL import Image, ImageDraw

    rgb = (image[:3].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
    h, w = rgb.shape[:2]
    a = (weights / weights.max().clamp(min=1e-9)).reshape(1, 1, *grid)
    a = torch.nn.functional.interpolate(a, size=(h * scale, w * scale), mode="bilinear", align_corners=False)[0, 0]
    a = a.clamp(0, 1).cpu().numpy()
    base = np.asarray(Image.fromarray(rgb).resize((w * scale, h * scale), Image.BILINEAR)).astype(np.float32)
    heat = np.stack([np.clip(1.5 - np.abs(4 * a - k), 0, 1) for k in (3, 2, 1)], -1) * 255  # jet: red = high
    alpha = (0.15 + 0.55 * a)[..., None]
    out = Image.fromarray((base * (1 - alpha) + heat * alpha).astype(np.uint8))
    ImageDraw.Draw(out).text((8, 8), f"{label}  max attention {weights.max().item():.3f}", fill=(255, 255, 255))
    return out


def main():
    import isaaclab.sim as sim_utils
    import isaaclab.utils.math as math_utils
    from isaaclab.sensors import CameraCfg

    from drone_grasp_rl.tasks.grasp.config.ur5.camera import (
        WRIST_CAMERA_HEIGHT,
        WRIST_CAMERA_WIDTH,
        WristCameraModel,
        wrist_camera_spawn_cfg,
    )
    from drone_grasp_rl.tasks.grasp.config.ur5.visuals import ceiling_cfg, key_light_cfg
    from drone_grasp_rl.tasks.grasp.mdp.frames import base_pos_w, base_quat_w

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    env_cfg.actions.drone_hover.preset_weights = {args_cli.hover: 1.0}
    env_cfg.actions.base_motion.preset_weights = {args_cli.base_preset: 1.0}
    env_cfg.curriculum.base_motion.params.update(initial=1.0, final=1.0)
    model_cfg = agent_cfg.student
    group = model_cfg.attention_blocks[args_cli.block][0]
    tg = model_cfg.token_groups[group]
    patches = tg["encoder"] == "patch"
    taus = None if patches else list(tg["tau"])
    if patches:  # the heat map is on the policy's own image; no projected points for an outside view
        args_cli.scene = False
    # the wrist camera as a free camera placed at the optical frame every step (WristCameraModel: gripper body pose
    # and the fixed offset from the robot USD); a camera prim under the arm of the arm-on-Stewart USD stays at the
    # arm's zero pose
    if not patches:
        env_cfg.scene.wrist_view = CameraCfg(
            prim_path="/World/envs/env_0/WristView",
            offset=CameraCfg.OffsetCfg(convention="ros"),
            spawn=wrist_camera_spawn_cfg(),
            width=WRIST_CAMERA_WIDTH,
            height=WRIST_CAMERA_HEIGHT,
        )
    env_cfg.scene.ceiling = None if args_cli.scene else ceiling_cfg()
    env_cfg.scene.key_light = key_light_cfg()
    if args_cli.scene:
        env_cfg.scene.scene_cam = CameraCfg(
            prim_path="/World/envs/env_0/SceneCam",
            offset=CameraCfg.OffsetCfg(
                pos=tuple(args_cli.eye), rot=look_at_quat(args_cli.eye, args_cli.lookat), convention="world"
            ),
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 50.0)),
            width=1280,
            height=720,
        )
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    args_cli.device = env_cfg.sim.device
    views = (["image"] if patches else ["wrist"]) + (["scene"] if args_cli.scene else [])
    for v in views:
        os.makedirs(os.path.join(args_cli.out, v), exist_ok=True)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        cleanup.callback(env.close)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint, load_cfg={"student": True, "teacher": True, "iteration": True})
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        raw = env.unwrapped
        robot = raw.scene["robot"]
        cams = {} if patches else {"wrist": raw.scene["wrist_view"]}
        wrist_model = WristCameraModel(raw)
        if args_cli.scene:
            cams["scene"] = raw.scene["scene_cam"]
        obs = env.get_observations()
        with torch.inference_mode():
            for k in range(args_cli.steps):
                actions = policy(obs)
                weights = policy.last_attention[args_cli.block][0]  # env 0, (T,)
                step = int(raw.episode_length_buf[0])
                if patches:
                    grid = policy.encoders[group].grid
                    heat_overlay(obs[group][0], weights.float(), grid, f"{group} step {step}").save(
                        os.path.join(args_cli.out, "image", f"{k:05d}.png")
                    )
                    obs, _, dones, _ = env.step(actions)
                    policy.reset(dones)
                    continue
                pts_b = obs[group][0].reshape(tg["tokens"], tg["features"])[:, :3]
                pts_w = base_pos_w(robot)[0] + math_utils.quat_apply(
                    base_quat_w(robot)[0].expand(pts_b.shape[0], 4), pts_b
                )
                pos, rot = wrist_model.pose()
                cams["wrist"].set_world_poses(
                    pos[:1], math_utils.quat_from_matrix(rot[:1]), env_ids=[0], convention="ros"
                )
                raw.sim.render()
                for cam in cams.values():
                    cam.update(0.0, force_recompute=True)
                for name, cam in cams.items():
                    rgb = cam.data.output["rgb"]
                    rgb = getattr(rgb, "torch", rgb)[0, ..., :3].cpu().numpy()
                    uv, vis = project(cam, pts_w)
                    label = f"{group} step {step}"
                    draw(rgb, uv.cpu(), vis.cpu(), weights.cpu(), taus, label).save(
                        os.path.join(args_cli.out, name, f"{k:05d}.png")
                    )
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
        print(f"[overlay] {args_cli.steps} frames per view in {os.path.abspath(args_cli.out)}")


if __name__ == "__main__":
    main()
