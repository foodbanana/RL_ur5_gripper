"""Record what a v2 student network reads and outputs, step by step, for a sim2sim parity check of a re-implementation
(e.g. the Gazebo policy node): feed it the recorded inputs and compare its actions with the recorded ones.

Same setup as ``scripts/eval_v2.py`` (curriculum level fixed at 2: drone drift preset, no gusts, T_hold 1 s; base
measurement L1/L2 mixed 0.5; hydra overrides as given, e.g. ``realistic=all``), with the task's own base motion of
that level instead of the eval grid's sine cells, a few envs and deterministic actions (the distribution mean). The
student image stays as the task gives it (``mode=off``: the clean render, no augmentation).

Per finished episode one ``<out>/env<i>_ep<k>.npz`` (``np.savez_compressed``, float32 unless noted):

- every observation group of the env (``policy`` = the teacher input, ``student``, ``student_history`` (T, 15, 37),
  ``student_future``, ``student_image`` (T, 4, 96, 128), ``student_memory``, ...), raw: before the model's
  normalizers, as the network gets them; ``actions`` (T, 4): the model output (distribution mean), before the env
  clips or scales it
- the recurrent state before / after the step (zero at the episode's first step; the policy is reset when the env
  reports done), in the model's own layout with a batch of one: ``gru_h_in`` / ``gru_h_out`` (T, layers, 1, hidden)
  for a GRU (``StudentModel`` with ``gru_groups``, candidate 7-R ``CnnGruModel``), ``frame_buf_in`` /
  ``frame_buf_out`` (T, 1, frames, d) float32 and ``frame_valid_in`` / ``frame_valid_out`` (T, 1, frames) bool for
  candidate 9 (``FrameAttentionModel``: the past frame tokens, oldest first, and their valid mask). Dumps made before
  2026-12-30 (``v2_rvii_augmd/parity``) have ``gru_h_*`` as (T, layers, hidden)
- ``episode_step`` (T,) int; ``raw_steps`` (R,) int: the steps with a raw camera frame, ``raw_rgb`` (R, H, W, 3)
  uint8 and ``raw_depth`` (R, H, W) float32 [m] (``distance_to_image_plane``, inf where nothing is hit): the
  rendered frame the ``student_image`` of that step was made from
- ``end_terms``: the termination terms that ended the episode

``layout.json``: the terms of each group with their dimensions, in order. ``check.json``: two self-checks, (1) the
recorded episodes replayed through a fresh copy of the model (state zero at the start) against the recorded actions
and (2) the ``student_image`` rebuilt from the raw frames (RGB / 255; depth / depth_max where min_z <= depth <=
depth_max, else 0) against the recorded one.

Usage (repository root)::

    uv run --no-sync --extra isaacsim python scripts/parity_dump_v2.py \\
        --checkpoint logs/rsl_rl/server_copies/v2_rvii_augmd/model_1499.pt \\
        --out logs/rsl_rl/server_copies/v2_rvii_augmd/parity \\
        env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true \\
        env.observations.policy.drone.params.realistic=all
"""

import argparse
import contextlib
import copy
import json
import os
import sys

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import drone_grasp_rl.tasks  # noqa: F401

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco")
parser.add_argument("--agent", default="rsl_rl_gru_m_cfg_entry_point")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument(
    "--episodes", type=int, default=4, help="finished episodes to save, spread evenly over the envs (2 envs: 2 each)"
)
parser.add_argument("--raw_every", type=int, default=10, help="raw camera frame every this many episode steps")
parser.add_argument("--camera", default="wrist_cam")
parser.add_argument("--seed", type=int, default=2)
parser.add_argument(
    "--tf32", action="store_true", help="allow TF32 matmuls / convolutions (off: plain float32, batch-size independent)"
)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def _np(x) -> np.ndarray:
    x = getattr(x, "torch", x)
    return x.detach().cpu().numpy()


def _state(h_in, h_out, i: int) -> dict:
    """Env ``i``'s recurrent state before / after the step, batch of one (see the module docstring)."""
    if isinstance(h_out, tuple):  # candidate 9: (frame tokens (N, K, d), valid (N, K))
        b_out, v_out = h_out
        b_in, v_in = (torch.zeros_like(b_out), torch.zeros_like(v_out)) if h_in is None else h_in
        return {
            "frame_buf_in": _np(b_in[i : i + 1]).astype(np.float32),
            "frame_buf_out": _np(b_out[i : i + 1]).astype(np.float32),
            "frame_valid_in": _np(v_in[i : i + 1]).astype(bool),
            "frame_valid_out": _np(v_out[i : i + 1]).astype(bool),
        }
    h0 = torch.zeros_like(h_out) if h_in is None else h_in  # GRU: (layers, N, hidden)
    return {
        "gru_h_in": _np(h0[:, i : i + 1]).astype(np.float32),
        "gru_h_out": _np(h_out[:, i : i + 1]).astype(np.float32),
    }


def main():
    from tensordict import TensorDict

    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )

    from drone_grasp_rl.assets.cameras import D456

    # plain float32 by default: with TF32 the rounding depends on the kernel the batch size picks, so the recorded
    # actions (2 envs) and a one-env replay or a CPU re-implementation would differ by ~1e-3
    torch.backends.cuda.matmul.allow_tf32 = args_cli.tf32
    torch.backends.cudnn.allow_tf32 = args_cli.tf32
    n = args_cli.num_envs
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    env_cfg.scene.num_envs = n
    env_cfg.seed = args_cli.seed
    env_cfg.curriculum.level.params["fixed_level"] = 2  # as scripts/eval_v2.py
    if hasattr(env_cfg.observations.policy, "base"):
        env_cfg.observations.policy.base.params["l2_prob"] = 0.5  # eval_v2 --level mixed
    img_params = env_cfg.observations.student_image.image.params
    if img_params.get("mode", "off") != "off":
        print(f"note: student image mode {img_params['mode']} (not the clean render)")
    depth_max = img_params.get("depth_max", 1.5)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    os.makedirs(args_cli.out, exist_ok=True)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(env.close)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        u = env.unwrapped
        dev = u.device
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=dev)
        replay = copy.deepcopy(policy)
        read_groups = list(agent_cfg.obs_groups["student"])
        recurrent = bool(getattr(policy, "is_recurrent", False))

        om = u.observation_manager
        layout = {
            "task": args_cli.task,
            "checkpoint": args_cli.checkpoint,
            "hydra_overrides": hydra_args,
            "student_reads": read_groups,
            "step_dt": u.step_dt,
            "groups": {
                g: [
                    {"term": t, "dim": list(d)}
                    for t, d in zip(om.active_terms[g], om.group_obs_term_dim[g], strict=True)
                ]
                for g in om.active_terms
            },
        }
        with open(os.path.join(args_cli.out, "layout.json"), "w") as f:
            json.dump(layout, f, indent=1)

        cam = u.scene[args_cli.camera]
        tm = u.termination_manager
        env.reset()
        policy.reset()
        obs = env.get_observations()
        groups = list(obs.keys())
        buf = [dict() for _ in range(n)]
        ep_step = [0] * n
        ep_count = [0] * n
        saved: list[str] = []
        per_env = -(-args_cli.episodes // n)  # each env saves its first ceil(episodes / n) episodes
        max_steps = (per_env + 2) * (int(u.max_episode_length) + 5)

        def push(i, key, val):
            buf[i].setdefault(key, []).append(val)

        with torch.inference_mode():
            for _ in range(max_steps):
                h_in = policy.get_hidden_state() if recurrent else None
                act = policy(obs)
                h_out = policy.get_hidden_state() if recurrent else None
                rgb = depth = None
                for i in range(n):
                    if ep_step[i] % args_cli.raw_every == 0:
                        if rgb is None:
                            out = cam.data.output
                            rgb = _np(out["rgb"])[..., :3].astype(np.uint8)
                            depth = _np(out["distance_to_image_plane"])[..., 0].astype(np.float32)
                        push(i, "raw_steps", ep_step[i])
                        push(i, "raw_rgb", rgb[i])
                        push(i, "raw_depth", depth[i])
                    for g in groups:
                        push(i, g, _np(obs[g][i]).astype(np.float32))
                    push(i, "actions", _np(act[i]).astype(np.float32))
                    push(i, "episode_step", ep_step[i])
                    if recurrent:
                        for key, val in _state(h_in, h_out, i).items():
                            push(i, key, val)
                obs, _, dones, _ = env.step(act)
                policy.reset(dones)
                for i in range(n):
                    ep_step[i] += 1
                    if not bool(dones[i]):
                        continue
                    if ep_count[i] < per_env and len(saved) < args_cli.episodes:
                        rec = {k: np.stack(v) for k, v in buf[i].items()}
                        rec["end_terms"] = np.array([t for t in tm.active_terms if bool(tm.get_term(t)[i])])
                        path = os.path.join(args_cli.out, f"env{i}_ep{ep_count[i]}.npz")
                        np.savez_compressed(path, **rec)
                        saved.append(path)
                        print(f"saved {path}: {ep_step[i]} steps, end {list(rec['end_terms'])}")
                    buf[i] = dict()
                    ep_step[i] = 0
                    ep_count[i] += 1
                if len(saved) >= args_cli.episodes:
                    break

            # self-checks on the saved episodes
            check = {"replay_max_abs_action_diff": {}, "image_rebuild_max_abs_diff": {}}
            for path in saved:
                d = np.load(path)
                replay.reset()
                diffs = []
                for t in range(len(d["actions"])):
                    td = TensorDict({g: torch.from_numpy(d[g][t : t + 1]).to(dev) for g in read_groups}, batch_size=[1])
                    diffs.append(float((replay(td)[0].cpu() - torch.from_numpy(d["actions"][t])).abs().max()))
                name = os.path.basename(path)
                check["replay_max_abs_action_diff"][name] = max(diffs)
                check.setdefault("replay_diff_first_step", {})[name] = diffs[0]
                check.setdefault("replay_diff_argmax_step", {})[name] = int(np.argmax(diffs))
                img = d["student_image"][d["raw_steps"]]
                rgb = d["raw_rgb"].astype(np.float32).transpose(0, 3, 1, 2) / 255.0
                z = d["raw_depth"]
                valid = np.isfinite(z) & (z >= D456.depth.min_z) & (z <= depth_max)
                dep = np.where(valid, z / depth_max, 0.0).astype(np.float32)[:, None]
                check["image_rebuild_max_abs_diff"][name] = float(np.abs(np.concatenate([rgb, dep], 1) - img).max())
            check["action_abs_max_over_episodes"] = max(float(np.abs(np.load(p)["actions"]).max()) for p in saved)
            print(json.dumps(check, indent=1))
            with open(os.path.join(args_cli.out, "check.json"), "w") as f:
                json.dump(check, f, indent=1)


if __name__ == "__main__":
    main()
