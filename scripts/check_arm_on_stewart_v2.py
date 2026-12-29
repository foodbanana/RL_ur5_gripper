"""Check the RB10 wrist assembly on the v2 Stewart platform (``assets/mounted.py`` ``rb10_on_stewart_v2_cfg``): one
articulation, the arm base on the top plate's ``arm_mount``. Prints PASS/FAIL (INFO is not graded):

1. names   platform, arm and gripper joints; ``top_plate``, ``link0``, ``wrist_camera`` bodies
2. mass    the assembly bodies weigh as the assembly URDF (37.750 kg); prints the platform part
3. rest    pose command zero, arm at home, 2 s: ``link0`` on ``arm_mount`` (< 0.1 mm, < 0.01 deg), top plate at the
           center pose (sim < 1 mm / 0.05 deg, real < 3 mm / 0.3 deg: the legs carry 38 kg more), arm joint
           error < 0.1 deg
4. track   (sim, real) v1 sine motion at full amplitude (``stewart.BIG_AMPLITUDE``) with velocity feedforward, arm
           holding home: top plate error to the command (sim < 2 mm / 0.2 deg, real < 10 mm / 1 deg, as without
           the arm), ``link0`` stays on ``arm_mount`` (< 0.5 mm), arm joint error < 1 deg
           (stable) 6 s with the command at zero: drift < 1 mm / 0.05 deg
5. react   pose command zero; shoulder and elbow move 30 deg in 1 s (cosine ramp) and back: top plate motion from
           its settled pose (sim < 1 mm / 0.05 deg, real < 3 mm / 0.3 deg)

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_arm_on_stewart_v2.py --backend isaacsim_physx --version sim
    uv run python scripts/check_arm_on_stewart_v2.py --backend newton_mjwarp --version real
    # --version stable | sim | real; --mount v3_demo | v2_ra for the other wrist mounts (37.759 kg)
"""

import argparse
import math
import xml.etree.ElementTree as ET

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the RB10 wrist assembly on the v2 Stewart platform.")
parser.add_argument("--backend", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--version", default="sim", choices=["stable", "sim", "real"])
parser.add_argument("--mount", default="v2", choices=["v2", "v3_demo", "v2_ra"], help="wrist mount of the arm assembly")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = args_cli.backend

import numpy as np  # noqa: E402
import torch  # noqa: E402
from urdf_kinematics import urdf_total_mass  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402

from drone_grasp_rl.assets import stewart as st  # noqa: E402
from drone_grasp_rl.assets import stewart_v2 as sv  # noqa: E402
from drone_grasp_rl.assets.arms import (  # noqa: E402
    RB10_1300E_HOME_JOINT_POS,
    RB10_1300E_JOINT_NAMES,
    RB10_1300E_RH_P12_D456_URDF_PATH,
    RB10_1300E_RH_P12_D456_V2_RA_URDF_PATH,
    RB10_1300E_RH_P12_D456_V3_DEMO_URDF_PATH,
)
from drone_grasp_rl.assets.grippers import GRIPPER_JOINT_NAME, GRIPPER_MIMIC_JOINT_NAMES  # noqa: E402
from drone_grasp_rl.assets.mounted import rb10_on_stewart_v2_cfg  # noqa: E402
from drone_grasp_rl.physics import PHYSICS_VARIANT, SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

physics_cfg = getattr(DroneGraspPhysicsCfg(), args_cli.backend)
robot_cfg = rb10_on_stewart_v2_cfg(args_cli.version, args_cli.mount)
ASM_URDF = {
    "v2": RB10_1300E_RH_P12_D456_URDF_PATH,
    "v3_demo": RB10_1300E_RH_P12_D456_V3_DEMO_URDF_PATH,
    "v2_ra": RB10_1300E_RH_P12_D456_V2_RA_URDF_PATH,
}[args_cli.mount]
robot_cfg.spawn.variants = {"Physics": PHYSICS_VARIANT[args_cli.backend]}
LIMITS = {  # (rest / react, track) position [m] and angle [deg]
    "stable": ((1e-3, 0.05), (1e-3, 0.05)),
    "sim": ((1e-3, 0.05), (2e-3, 0.2)),
    "real": ((3e-3, 0.3), (10e-3, 1.0)),
}


@configclass
class CheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.01)),
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    robot = robot_cfg


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """xyzw (4,) -> rotation matrix (3, 3)."""
    x, y, z, w = q.tolist()
    return torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        device=q.device,
    )


def angle_deg(r: torch.Tensor) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(r)) - 1) / 2))))


def rl(values, n):
    return [round(float(v), n) for v in values]


def main():
    with launch_simulation(cfg=physics_cfg, launcher_args=args_cli):
        sim_cfg = sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device, physics=physics_cfg)
        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view([3.0, -2.5, 2.5], [0.0, 0.0, 1.4])
        scene = instantiate(CheckSceneCfg(num_envs=1, env_spacing=5.0))
        sim.reset()
        robot, dev = scene["robot"], sim.device
        origin = scene.env_origins[0]
        jn, bn = robot.joint_names, robot.body_names
        results = []

        # 1. names
        drive = sv.SIM_JOINTS if args_cli.version != "real" else [f"leg_{i}" for i in range(6)]
        arm_joints = RB10_1300E_JOINT_NAMES + [GRIPPER_JOINT_NAME] + GRIPPER_MIMIC_JOINT_NAMES
        missing = [n for n in drive + arm_joints if n not in jn]
        missing += [n for n in (sv.TOP_BODY, "link0", "wrist_camera") if n not in bn]
        print(f"[check] backend={args_cli.backend} version={args_cli.version} joints={jn}\n  bodies={bn}")
        results.append(("names", not missing, f"dof={robot.num_joints} bodies={robot.num_bodies} missing={missing}"))
        d_ids = [jn.index(n) for n in drive]
        a_ids = [jn.index(n) for n in RB10_1300E_JOINT_NAMES]
        top, l0 = bn.index(sv.TOP_BODY), bn.index("link0")

        # 2. mass
        masses = robot.data.body_mass.torch[0].cpu().numpy()
        asm = {lk.get("name") for lk in ET.parse(ASM_URDF).getroot().iter("link")}
        arm_mass = float(sum(m for n, m in zip(bn, masses, strict=True) if n in asm))
        ref = urdf_total_mass(ASM_URDF)
        results.append(
            (
                "mass",
                abs(arm_mass - ref) < 1e-3,
                f"assembly {arm_mass:.4f} kg (urdf {ref:.4f}), platform part {float(masses.sum()) - arm_mass:.3f} kg",
            )
        )

        home = torch.tensor([RB10_1300E_HOME_JOINT_POS[n] for n in RB10_1300E_JOINT_NAMES], device=dev)[None]
        zero = torch.zeros(1, 6, device=dev)

        def command(pose, pose_vel, arm_q):
            if args_cli.version == "real":
                robot.set_joint_position_target_index(target=sv.real_leg_targets(pose), joint_ids=d_ids)
                robot.set_joint_velocity_target_index(
                    target=sv.real_leg_velocity_targets(pose, pose_vel), joint_ids=d_ids
                )
            else:
                pos, vel = sv.sim_joint_targets(pose, pose_vel)
                robot.set_joint_position_target_index(target=pos, joint_ids=d_ids)
                robot.set_joint_velocity_target_index(target=vel, joint_ids=d_ids)
            robot.set_joint_position_target_index(target=arm_q, joint_ids=a_ids)

        def step(pose, pose_vel=None, arm_q=None):
            command(pose, torch.zeros_like(pose) if pose_vel is None else pose_vel, home if arm_q is None else arm_q)
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)

        def body(i):
            pw = robot.data.body_link_pose_w.torch[0, i]
            return pw[:3] - origin, quat_to_matrix(pw[3:7])

        def plate_error(pose):
            p, r = body(top)
            ref_p = pose[0, :3] + torch.tensor([0.0, 0.0, st.HEIGHT], device=dev)
            return float((p - ref_p).norm()), angle_deg(st.rotation(pose[0, 3:]).T @ r)

        def mount_error():
            (pt, rt), (pa, ra) = body(top), body(l0)
            ref = pt + rt @ torch.tensor(sv.ARM_MOUNT_POS, device=dev)
            return float((pa - ref).norm()), angle_deg(rt.T @ ra)

        def arm_error(q):
            return float(np.degrees((robot.data.joint_pos.torch[0, a_ids] - q[0]).abs().max().cpu()))

        # start: arm at home, platform at the center
        robot.write_joint_position_to_sim_index(position=home, joint_ids=a_ids)
        # 3. rest
        for _ in range(int(2.0 / SIM_DT)):
            step(zero)
        ep, er = plate_error(zero)
        mp, mr = mount_error()
        ea = arm_error(home)
        (lp, lr), _ = LIMITS[args_cli.version]
        results.append(
            (
                "rest",
                mp < 1e-4 and mr < 0.01 and ep < lp and er < lr and ea < 0.1,
                f"mount {mp * 1000:.4f} mm {mr:.4f} deg; plate {ep * 1000:.3f} mm {er:.4f} deg; arm {ea:.3f} deg",
            )
        )

        # 4. track / hold
        motion = st.SineMotion(1, dev, generator=torch.Generator(device=dev).manual_seed(0))
        motion.reset(torch.arange(1, device=dev), torch.ones(1, device=dev))
        max_p = max_r = max_m = max_a = 0.0
        tau_max = np.zeros(6)
        for k in range(int(6.0 / SIM_DT)):
            t = torch.tensor([(k + 1) * SIM_DT], device=dev)
            moving = args_cli.version != "stable"
            pose = motion.pose(t) if moving else zero
            step(pose, motion.velocity(t) if moving else None)
            if k * SIM_DT > 1.0:
                ep, er = plate_error(pose)
                max_p, max_r = max(max_p, ep), max(max_r, er)
                max_m, max_a = max(max_m, mount_error()[0]), max(max_a, arm_error(home))
                tau = robot.data.applied_torque.torch[0, a_ids].abs().cpu().numpy()
                tau_max = np.maximum(tau_max, tau)
        _, (tp, tr) = LIMITS[args_cli.version]
        results.append(
            (
                "track" if args_cli.version != "stable" else "hold",
                max_p < tp and max_r < tr and max_m < 5e-4 and max_a < 1.0,
                f"plate {max_p * 1000:.3f} mm {max_r:.4f} deg (limit {tp * 1000:.0f} mm {tr} deg); mount "
                f"{max_m * 1000:.4f} mm; arm {max_a:.3f} deg, peak torque {rl(tau_max, 1)} N·m",
            )
        )

        # 5. reaction to the arm moving
        for _ in range(int(1.5 / SIM_DT)):
            step(zero)
        delta = torch.zeros(1, 6, device=dev)
        delta[0, 1] = delta[0, 2] = math.radians(30.0)
        p0, r0 = body(top)  # settled pose (includes the static sag): the reaction is measured from here
        max_p = max_r = 0.0
        for k in range(int(3.0 / SIM_DT)):
            t = (k + 1) * SIM_DT
            s = (0.5 - 0.5 * math.cos(math.pi * t)) if t <= 1.0 else (0.5 + 0.5 * math.cos(math.pi * min(t - 1.0, 1.0)))
            step(zero, arm_q=home + s * delta)
            p, r = body(top)
            max_p, max_r = max(max_p, float((p - p0).norm())), max(max_r, angle_deg(r0.T @ r))
        results.append(
            (
                "react",
                max_p < lp and max_r < lr,
                f"shoulder + elbow 30 deg in 1 s and back: plate moved {max_p * 1000:.3f} mm {max_r:.4f} deg "
                f"(limit {lp * 1000:.0f} mm {lr} deg)",
            )
        )

        print(f"\n[check_arm_on_stewart_v2] backend={args_cli.backend} version={args_cli.version}")
        for name, ok, detail in results:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:6s} {detail}")
        print(f"[check_arm_on_stewart_v2] {sum(ok for _, ok, _ in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
