"""Check the v2 arm assembly (``assets/arms.py`` ``RB10_1300E_RH_P12_D456_CFG``; ``--mount v3_demo``: the D456 upside
down on wrist mount v3_demo, ``--mount v2_ra``: v2 with a right-angle USB-C channel): RB10 + wrist mount + gripper
bracket + RH-P12-RN(A) + D456, base fixed at the world origin. Prints PASS/FAIL (INFO is not graded):

1. names     six arm joints, the gripper leader and its three mimic followers; the mount, bracket, gripper and
             camera bodies
2. mass      total mass equals the generated URDF (v2 37.750 kg, on the flange 0.655 kg; v3_demo and v2_ra 0.664 kg)
3. frames    gripper TCP (``rh_p12_rn_base`` + 0.11 m) and the camera body (``wrist_camera``) vs URDF forward
             kinematics at three held poses: < 1 mm, < 0.2 deg
4. clear     no finger inside the camera body box, gripper open and closed (geometry, from the colliders; the
             simulation has self collisions on and would push them apart instead): smallest gap > 5 mm
5. sag       stretched pose (shoulder 90 deg) with the tool: joint error < 0.1 deg, shoulder torque < rated 281 N·m
6. step      +0.5 deg on every arm joint from the home pose: settle < 0.5 s, overshoot < 5 %
7. close     gripper closes with the profile (0.516 rad/s target) on the arm: ends 62..65.1 deg, 62 deg in 1.9..2.4 s,
             mimic error < 1.5 deg, TCP moves < 0.5 mm (the arm holds still)
8. open      reopens below 2 deg within 2.6 s

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_arm_assembly.py --backend isaacsim_physx
    uv run python scripts/check_arm_assembly.py --backend newton_mjwarp
    uv run --extra isaacsim python scripts/check_arm_assembly.py --backend isaacsim_physx --mount v3_demo
"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the v2 arm assembly.")
parser.add_argument("--backend", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--mount", default="v2", choices=["v2", "v3_demo", "v2_ra"], help="wrist mount of the assembly")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = args_cli.backend

import numpy as np  # noqa: E402
import torch  # noqa: E402
from urdf_kinematics import quat_xyzw_matrix, urdf_fk, urdf_total_mass  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402

from drone_grasp_rl.assets.arms import (  # noqa: E402
    RB10_1300E_JOINT_NAMES,
    RB10_1300E_RATED_TORQUE,
    RB10_1300E_RH_P12_D456_CFG,
    RB10_1300E_RH_P12_D456_TOOL_MASS,
    RB10_1300E_RH_P12_D456_URDF_PATH,
    RB10_1300E_RH_P12_D456_V2_RA_CFG,
    RB10_1300E_RH_P12_D456_V2_RA_TOOL_MASS,
    RB10_1300E_RH_P12_D456_V2_RA_URDF_PATH,
    RB10_1300E_RH_P12_D456_V3_DEMO_CFG,
    RB10_1300E_RH_P12_D456_V3_DEMO_TOOL_MASS,
    RB10_1300E_RH_P12_D456_V3_DEMO_URDF_PATH,
)
from drone_grasp_rl.assets.grippers import (  # noqa: E402
    FINGER_BODY_NAMES,
    GRIPPER_CLOSED_POS,
    GRIPPER_JOINT_NAME,
    GRIPPER_MIMIC_JOINT_NAMES,
    GRIPPER_PROFILE_VELOCITY,
    TCP_OFFSET_POS,
)
from drone_grasp_rl.physics import PHYSICS_VARIANT, SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

TOOL_BODIES = ["wrist_mount", "gripper_bracket", "rh_p12_rn_base", *FINGER_BODY_NAMES, "wrist_camera"]
POSES = [[0, 0, 90, 0, 90, 0], [30, 45, 60, -20, 70, 40], [-60, 20, 110, 30, 100, -90]]
"""[deg] arm poses for the frame check (gripper open)."""
STRETCHED = [0, 90, 0, 0, 0, 0]
HOME = [0, 0, 90, 0, 90, 0]

physics_cfg = getattr(DroneGraspPhysicsCfg(), args_cli.backend)
ASM_CFG, ASM_TOOL_MASS, ASM_URDF = {
    "v2": (RB10_1300E_RH_P12_D456_CFG, RB10_1300E_RH_P12_D456_TOOL_MASS, RB10_1300E_RH_P12_D456_URDF_PATH),
    "v3_demo": (
        RB10_1300E_RH_P12_D456_V3_DEMO_CFG,
        RB10_1300E_RH_P12_D456_V3_DEMO_TOOL_MASS,
        RB10_1300E_RH_P12_D456_V3_DEMO_URDF_PATH,
    ),
    "v2_ra": (
        RB10_1300E_RH_P12_D456_V2_RA_CFG,
        RB10_1300E_RH_P12_D456_V2_RA_TOOL_MASS,
        RB10_1300E_RH_P12_D456_V2_RA_URDF_PATH,
    ),
}[args_cli.mount]
robot_cfg = replace(ASM_CFG, prim_path="{ENV_REGEX_NS}/Robot")
robot_cfg.spawn.variants = {"Physics": PHYSICS_VARIANT[args_cli.backend]}


@configclass
class CheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.01)),
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    robot = robot_cfg


def rl(values, n):
    return [round(float(v), n) for v in values]


def finger_camera_gap(q_grip: float) -> float:
    """Smallest distance [m] from the finger collision meshes to the camera body box, in ``wrist_camera``."""
    import xml.etree.ElementTree as ET

    import trimesh  # after the app is up (an early import crashed Kit at startup)

    root = ET.parse(ASM_URDF).getroot()
    links = {lk.get("name"): lk for lk in root.iter("link")}
    q = {GRIPPER_JOINT_NAME: q_grip, **{j: q_grip for j in GRIPPER_MIMIC_JOINT_NAMES}}
    t_cam = urdf_fk(ASM_URDF, q, "wrist_camera")
    box = links["wrist_camera"].find("collision")
    size = np.array(list(map(float, box.find("geometry/box").get("size").split())))
    center = np.array(list(map(float, box.find("origin").get("xyz").split())))
    gap = math.inf
    for name in FINGER_BODY_NAMES:
        col = links[name].find("collision")
        mesh = col.find("geometry/mesh")
        path = (ASM_URDF.parent / mesh.get("filename")).resolve()
        m = trimesh.load(path, force="mesh")
        m.apply_scale(float(mesh.get("scale", "1 1 1").split()[0]))
        t = np.linalg.inv(t_cam) @ urdf_fk(ASM_URDF, q, name)
        pts = np.asarray(m.vertices) @ t[:3, :3].T + t[:3, 3] - center  # in the box frame
        d = np.maximum(np.abs(pts) - size / 2, 0.0)
        gap = min(gap, float(np.linalg.norm(d, axis=1).min()))
    return gap


def main():
    with launch_simulation(cfg=physics_cfg, launcher_args=args_cli):
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device, physics=physics_cfg)
        )
        sim.set_camera_view([1.8, -1.4, 1.3], [0.3, 0.0, 0.6])
        scene = instantiate(CheckSceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        robot, dev = scene["robot"], sim.device
        results = []

        # 1. names
        joints = RB10_1300E_JOINT_NAMES + [GRIPPER_JOINT_NAME] + GRIPPER_MIMIC_JOINT_NAMES
        missing = [n for n in joints if n not in robot.joint_names]
        missing += [n for n in TOOL_BODIES if n not in robot.body_names]
        print(f"[check] backend={args_cli.backend} joints={robot.joint_names}\n  bodies={robot.body_names}")
        results.append(("names", not missing and robot.num_joints == 10, f"dof={robot.num_joints} missing={missing}"))
        a_ids = [robot.joint_names.index(n) for n in RB10_1300E_JOINT_NAMES]
        g_id = robot.joint_names.index(GRIPPER_JOINT_NAME)
        m_ids = [robot.joint_names.index(n) for n in GRIPPER_MIMIC_JOINT_NAMES]
        bn = robot.body_names

        # 2. mass
        masses = robot.data.body_mass.torch[0].cpu().numpy()
        total, ref = float(masses.sum()), urdf_total_mass(ASM_URDF)
        tool = float(sum(masses[bn.index(n)] for n in TOOL_BODIES))
        results.append(
            (
                "mass",
                abs(total - ref) < 1e-3 and abs(tool - ASM_TOOL_MASS) < 1e-3,
                f"sim {total:.4f} kg, urdf {ref:.4f} kg; on the flange {tool:.4f} kg",
            )
        )

        def set_arm(q):
            robot.actuators.target_command.set_position_index(value=q.view(1, 6), joint_ids=a_ids)

        def set_grip(v):
            robot.actuators.target_command.set_position_index(value=torch.full((1, 1), v, device=dev), joint_ids=[g_id])

        def step():
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)

        def teleport(q, grip=0.0):
            q = q.view(1, 6)
            robot.write_joint_position_to_sim_index(position=q, joint_ids=a_ids)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=a_ids)
            g = torch.full((1, 4), grip, device=dev)
            robot.write_joint_position_to_sim_index(position=g, joint_ids=[g_id, *m_ids])
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(g), joint_ids=[g_id, *m_ids])
            set_arm(q)
            set_grip(grip)

        def deg(v):
            return torch.tensor(np.radians(v), device=dev, dtype=torch.float32)

        def pose_of(name):
            p = robot.data.body_link_pose_w.torch[0, bn.index(name)].cpu().numpy()
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = quat_xyzw_matrix(p[3:]), p[:3]
            return t

        def tcp_w():
            return (pose_of("rh_p12_rn_base") @ np.array([*TCP_OFFSET_POS, 1.0]))[:3]

        # 3. frames
        worst_p, worst_a = 0.0, 0.0
        for pose in POSES:
            teleport(deg(pose))
            for _ in range(30):
                step()
            qs = robot.data.joint_pos.torch[0].cpu().numpy()
            q = {n: float(qs[robot.joint_names.index(n)]) for n in joints}
            t0 = np.linalg.inv(pose_of("link0"))
            for name, off in (("rh_p12_rn_base", TCP_OFFSET_POS), ("wrist_camera", (0.0, 0.0, 0.0))):
                t_sim = t0 @ pose_of(name)
                t_ref = urdf_fk(ASM_URDF, q, name)
                p_sim = (t_sim @ np.array([*off, 1.0]))[:3]
                p_ref = (t_ref @ np.array([*off, 1.0]))[:3]
                r_err = t_sim[:3, :3].T @ t_ref[:3, :3]
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r_err) - 1) / 2))))
                worst_p, worst_a = max(worst_p, float(np.linalg.norm(p_sim - p_ref))), max(worst_a, ang)
        results.append(
            (
                "frames",
                worst_p < 1e-3 and worst_a < 0.2,
                f"TCP and camera: worst {worst_p * 1000:.3f} mm, {worst_a:.3f} deg",
            )
        )

        # 4. clearance (geometry)
        g_open, g_closed = finger_camera_gap(0.0), finger_camera_gap(GRIPPER_CLOSED_POS)
        results.append(
            (
                "clear",
                min(g_open, g_closed) > 0.005,
                f"fingers to the camera box: open {g_open * 1000:.1f} mm, closed {g_closed * 1000:.1f} mm",
            )
        )

        # 5. sag
        q = deg(STRETCHED)
        teleport(q)
        for _ in range(int(1.5 / SIM_DT)):
            step()
        err = np.degrees(np.abs(robot.data.joint_pos.torch[0, a_ids].cpu().numpy() - q.cpu().numpy()))
        tau = np.abs(robot.data.applied_torque.torch[0, a_ids].cpu().numpy())
        results.append(
            (
                "sag",
                err.max() < 0.1 and tau[1] < RB10_1300E_RATED_TORQUE["shoulder"],
                f"joint error {rl(err, 3)} deg; holding torque {rl(tau, 1)} N·m",
            )
        )

        # 6. step
        home = deg(HOME)
        teleport(home)
        for _ in range(60):
            step()
        s0 = robot.data.joint_pos.torch[0, a_ids].cpu().numpy()
        set_arm(home + math.radians(0.5))
        trace = []
        for _ in range(int(1.5 / SIM_DT)):
            step()
            trace.append(robot.data.joint_pos.torch[0, a_ids].cpu().numpy())
        trace = np.array(trace)
        frac = (trace - s0) / (trace[-1] - s0)
        settle = []
        for j in range(6):
            out = np.where(np.abs(frac[:, j] - 1.0) > 0.02)[0]
            settle.append(0.0 if not len(out) else (out[-1] + 2) * SIM_DT)
        over = (frac.max(axis=0) - 1.0) * 100
        results.append(
            ("step", max(settle) < 0.5 and over.max() < 5.0, f"settle {rl(settle, 3)} s, overshoot {rl(over, 2)} %")
        )

        # 7. close + 8. open (arm at home)
        teleport(home)
        for _ in range(60):
            step()
        tcp0 = tcp_w()
        target, t62, mimic_err, tcp_move = 0.0, None, 0.0, 0.0
        for k in range(int(3.0 / SIM_DT)):
            target = min(GRIPPER_CLOSED_POS, target + GRIPPER_PROFILE_VELOCITY * SIM_DT)
            set_grip(target)
            step()
            qg = robot.data.joint_pos.torch[0].cpu().numpy()
            if t62 is None and math.degrees(qg[g_id]) >= 62.0:
                t62 = (k + 1) * SIM_DT
            mimic_err = max(mimic_err, math.degrees(float(np.abs(qg[m_ids] - qg[g_id]).max())))
            tcp_move = max(tcp_move, float(np.linalg.norm(tcp_w() - tcp0)))
        end = math.degrees(float(robot.data.joint_pos.torch[0, g_id]))
        ok = 62.0 <= end <= 65.1 and t62 is not None and 1.9 <= t62 <= 2.4 and mimic_err < 1.5 and tcp_move < 5e-4
        results.append(
            (
                "close",
                ok,
                f"end {end:.1f} deg, 62 deg at {t62 if t62 is None else round(t62, 2)} s, mimic error "
                f"{mimic_err:.2f} deg, TCP moved {tcp_move * 1000:.3f} mm",
            )
        )
        t_open = None
        for k in range(int(3.0 / SIM_DT)):
            target = max(0.0, target - GRIPPER_PROFILE_VELOCITY * SIM_DT)
            set_grip(target)
            step()
            if t_open is None and math.degrees(float(robot.data.joint_pos.torch[0, g_id])) < 2.0:
                t_open = (k + 1) * SIM_DT
        opened = t_open is not None and t_open <= 2.6
        results.append(("open", opened, f"below 2 deg at {t_open if t_open is None else round(t_open, 2)} s"))

        print(f"\n[check_arm_assembly] backend={args_cli.backend}")
        for name, ok, detail in results:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:6s} {detail}")
        print(f"[check_arm_assembly] {sum(ok for _, ok, _ in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
