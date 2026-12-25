"""Check the L2 heave / yaw estimate from the base IMU (``base_measurement`` ``l2_imu``, v2_plan "L2 베이스 추정").

Zero arm actions (gripper open), drone at its default start, levels C1-C3 in turn (8 s each, the first 2 s skipped),
half the envs at L1 and half at L2. Prints per level:

- with ``--l2_imu``: RMS error of the L2 heave and yaw estimates against the true base (rest frame), next to the RMS
  of the true heave / yaw (what an unknown = 0 estimate would miss);
- e(tau) error RMS of the predictor slot against the true future (``relative_to=held``, drone held where it is) at
  tau 0 / 0.5 / 1.0 s for L1 and L2 envs. Run once with and once without ``--l2_imu`` to compare L2.

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_l2_imu.py --l2_imu
    uv run --extra isaacsim python scripts/check_l2_imu.py
"""

import argparse
import collections
import contextlib
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", default="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw")
parser.add_argument("--l2_imu", action="store_true")
parser.add_argument("--seconds", type=float, default=8.0)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def main():
    import isaaclab.utils.math as math_utils

    import drone_grasp_rl.tasks  # noqa: F401
    from drone_grasp_rl.tasks.grasp_v2 import mdp

    torch.manual_seed(0)
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 60.0
    env_cfg.curriculum.level.params["fixed_level"] = 1
    env_cfg.observations.policy.base.params["l2_imu"] = args_cli.l2_imu
    env_cfg.observations.policy.base.params["l2_prob"] = 0.5

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        cleanup.callback(env.close)
        dev, n = env.device, env.num_envs
        om = env.observation_manager
        names = om.active_terms["policy"]
        base_m = om._group_obs_term_cfgs["policy"][names.index("base")].func
        fut_m = om._group_obs_term_cfgs["policy"][names.index("future")].func
        arm = env.action_manager.get_term("arm_action")
        cm = env.curriculum_manager
        tm = env.termination_manager
        steps = int(round(args_cli.seconds / env.step_dt))
        skip = int(round(2.0 / env.step_dt))
        taus = {0.0: 0, 0.5: 5, 1.0: 10}
        lines = []
        for level in (1, 2, 3):
            cm._term_cfgs[cm.active_terms.index("level")].params["fixed_level"] = level
            env.reset()
            alive = torch.ones(n, dtype=torch.bool, device=dev)
            acc = collections.defaultdict(list)
            for k in range(steps):
                a = torch.zeros(n, 4, device=dev)
                a[:, 3] = 1.0
                env.step(a)
                alive &= ~tm.dones
                if k < skip:
                    continue
                l2 = base_m.l2
                pos, q = arm.base_pose_w()
                z_true = math_utils.quat_apply_inverse(base_m.q_rest, pos - base_m.p_rest)[:, 2]
                q_rest = math_utils.quat_mul(math_utils.quat_conjugate(base_m.q_rest), q)
                yaw_true = math_utils.wrap_to_pi(math_utils.euler_xyz_from_quat(q_rest)[2])
                m2 = l2 & alive
                acc["z_true"].append(z_true[m2])
                acc["yaw_true"].append(yaw_true[m2])
                if args_cli.l2_imu:
                    acc["z_err"].append((base_m.l2_est[:, 0] - z_true)[m2])
                    acc["yaw_err"].append(math_utils.wrap_to_pi(base_m.l2_est[:, 1] - yaw_true)[m2])
                e_p = fut_m.out[:, :48].view(n, 16, 3)
                e_t = mdp.true_future(env, relative_to="held")[:, :48].view(n, 16, 3)
                has = fut_m.has_drone
                for tau, j in taus.items():
                    err = (e_p[:, j] - e_t[:, j]).norm(dim=-1)
                    acc[("L1", tau)].append(err[~l2 & alive & has])
                    acc[("L2", tau)].append(err[l2 & alive & has])

            def rms(key, acc=acc):
                x = torch.cat(acc[key]) if acc[key] else torch.zeros(1, device=dev)
                return float(x.square().mean().sqrt()) if x.numel() else float("nan")

            msg = f"C{level} ({int(alive.sum())}/{n} envs without a reset): "
            if args_cli.l2_imu:
                msg += (
                    f"L2 heave err {rms('z_err') * 100:.2f} cm (true RMS {rms('z_true') * 100:.2f}), yaw err "
                    f"{rms('yaw_err') * 57.2958:.2f} deg (true RMS {rms('yaw_true') * 57.2958:.2f}); "
                )
            msg += "e(tau) err RMS [mm] " + "; ".join(
                f"{lvl} " + " ".join(f"{tau:.1f}s {rms((lvl, tau)) * 1000:.0f}" for tau in taus) for lvl in ("L1", "L2")
            )
            lines.append(msg)
        print(f"\n==== check_l2_imu (l2_imu={args_cli.l2_imu}) ====")
        for line in lines:
            print(line, flush=True)


if __name__ == "__main__":
    main()
