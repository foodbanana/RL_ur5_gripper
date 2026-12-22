"""Check the standalone RB10-1300 arm asset (``assets/arms.py``) against its source URDF and the gain design.

Spawns the arm with its base fixed at the world origin. Prints PASS/FAIL for each check:

1. names    six joints ``base`` .. ``wrist3`` and bodies ``link0`` .. ``link6``
2. mass     total mass equals the source URDF (37.095 kg: E links 34.195 + estimated base 2.9)
3. limits   joint position limits, velocity limit 3.14159 rad/s and effort limits as in ``arms.py``
4. fk       flange face center (link6 + RB10_FLANGE_OFFSET_POS) and tool axis vs a URDF forward kinematics at
            five held poses: position < 1 mm, axis < 0.2 deg
5. sag      stretched pose (shoulder 90 deg, arm horizontal): steady joint error < 0.1 deg (design 0.05 deg with
            the payload) and shoulder holding torque below the rated 281 N·m
6. step     +0.5 deg target step on every joint at once from the home pose (the gain design):
            settles within 2 % of the final position in < 0.5 s (design 0.3 s), overshoot < 5 %, final error
            < 0.1 deg (gravity sag); 2 and 10 deg steps are printed for information
            (torque-saturated: the overshoot depends on the backend, see ``SAT_STEPS``)
7. jitter   hold for 2 s after the step: joint speed RMS < 1e-3 rad/s
8. speed    90 deg target jump on ``base`` and ``wrist3``: peak speed <= 3.14159 rad/s * 1.05 (PhysX; information
            only on MJWarp, which does not enforce joint velocity limits)

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_arm.py --backend isaacsim_physx
    uv run python scripts/check_arm.py --backend newton_mjwarp
    # add --viz kit or --viz newton_gl to watch
"""

import argparse
import math
import xml.etree.ElementTree as ET

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the standalone RB10-1300 arm asset.")
parser.add_argument("--backend", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--step-deg", type=float, default=0.5, help="Pass/fail target step [deg].")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = args_cli.backend

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402

from drone_grasp_rl.assets.arms import (  # noqa: E402
    RB10_1300E_CFG,
    RB10_FLANGE_BODY_NAME,
    RB10_FLANGE_OFFSET_POS,
    RB10_JOINT_NAMES,
    RB10_MAX_TORQUE,
    RB10_MAX_VELOCITY,
    RB10_RATED_TORQUE,
    RB10_URDF_PATH,
)
from drone_grasp_rl.physics import PHYSICS_VARIANT, SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

FK_POSES = [
    [0, 0, 0, 0, 0, 0],
    [0, -30, 90, 30, 90, 0],
    [45, 60, -100, 20, -45, 30],
    [-120, 20, 140, -80, 10, -170],
    [90, 90, 0, 90, 90, 90],
]
"""[deg] poses for the forward kinematics check."""
STRETCHED = [0, 90, 0, 0, 0, 0]
"""[deg] shoulder 90 deg: upper arm, forearm and wrist horizontal (largest shoulder gravity torque)."""
STEP = math.radians(args_cli.step_deg)
"""[rad] pass/fail step: the gain design (near-linear drive)."""
SAT_STEPS = (math.radians(2.0), math.radians(10.0))
"""[rad] info only: K * step is far above the effort limit (shoulder 433 N·m at 0.13 deg), so the drive saturates.
2 deg ~ one 30 Hz policy step at 60 deg/s. The overshoot then depends on the backend (PhysX clamps inside its implicit
solve; MJWarp clips the actuator force), so the task should ramp the joint targets like the real ``move_servo_j``."""

physics_cfg = getattr(DroneGraspPhysicsCfg(), args_cli.backend)
arm_cfg = replace(RB10_1300E_CFG, prim_path="{ENV_REGEX_NS}/Arm")
arm_cfg.spawn.variants = {"Physics": PHYSICS_VARIANT[args_cli.backend]}


@configclass
class CheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.01)),
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    arm = arm_cfg


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def axis_angle(axis, q):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


def urdf_fk(q):
    """Flange (URDF ``tcp``) position and rotation in ``link0`` from the source URDF."""
    root = ET.parse(RB10_URDF_PATH).getroot()
    joints = {j.find("child").get("link"): j for j in root.iter("joint")}
    chain, link = [], "tcp"
    while link in joints:
        chain.append(joints[link])
        link = joints[link].find("parent").get("link")
    T = np.eye(4)
    for j in reversed(chain):
        o = j.find("origin")
        A = np.eye(4)
        A[:3, :3] = rpy_matrix(*map(float, o.get("rpy", "0 0 0").split()))
        A[:3, 3] = list(map(float, o.get("xyz", "0 0 0").split()))
        if j.get("type") == "revolute":
            B = np.eye(4)
            B[:3, :3] = axis_angle(
                list(map(float, j.find("axis").get("xyz").split())), q[RB10_JOINT_NAMES.index(j.get("name"))]
            )
            A = A @ B
        T = T @ A
    return T[:3, 3], T[:3, :3]


def quat_xyzw_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rl(values, n):
    """Plain rounded list for printing."""
    return [round(float(v), n) for v in values]


def urdf_total_mass() -> float:
    return sum(float(m.get("value")) for m in ET.parse(RB10_URDF_PATH).getroot().iter("mass"))


def main():
    with launch_simulation(cfg=physics_cfg, launcher_args=args_cli):
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device, physics=physics_cfg)
        )
        sim.set_camera_view([2.2, -2.2, 1.6], [0.0, 0.0, 0.7])
        scene = instantiate(CheckSceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        arm = scene["arm"]
        dev = sim.device
        results = []

        # 1. names
        bodies = [f"link{i}" for i in range(7)]
        missing = [n for n in RB10_JOINT_NAMES if n not in arm.joint_names] + [
            n for n in bodies if n not in arm.body_names
        ]
        print(f"[check] backend={args_cli.backend} joints={arm.joint_names} bodies={arm.body_names}")
        results.append(("names", not missing and arm.num_joints == 6, f"dof={arm.num_joints} missing={missing}"))
        ids = [arm.joint_names.index(n) for n in RB10_JOINT_NAMES]
        f_id = arm.body_names.index(RB10_FLANGE_BODY_NAME)
        b_id = arm.body_names.index("link0")

        # 2. mass
        mass = float(arm.data.body_mass.torch[0].sum())
        ref = urdf_total_mass()
        results.append(("mass", abs(mass - ref) < 1e-3, f"sim={mass:.4f} kg urdf={ref:.4f} kg"))

        # 3. limits
        root = ET.parse(RB10_URDF_PATH).getroot()
        ulim = {j.get("name"): j.find("limit") for j in root.iter("joint") if j.get("type") == "revolute"}
        lim = arm.data.joint_pos_limits.torch[0].cpu().numpy()[ids]
        vel = arm.data.joint_vel_limits.torch[0].cpu().numpy()[ids]
        eff = arm.data.joint_effort_limits.torch[0].cpu().numpy()[ids]
        bad = []
        for k, n in enumerate(RB10_JOINT_NAMES):
            lo, hi = float(ulim[n].get("lower")), float(ulim[n].get("upper"))
            if abs(lim[k, 0] - lo) > 1e-3 or abs(lim[k, 1] - hi) > 1e-3:
                bad.append(f"{n} pos {lim[k].round(4).tolist()} vs {lo}..{hi}")
            if abs(vel[k] - RB10_MAX_VELOCITY) > 1e-3:
                bad.append(f"{n} vel {vel[k]:.4f}")
            if abs(eff[k] - RB10_MAX_TORQUE[n]) > 1e-3:
                bad.append(f"{n} effort {eff[k]:.1f}")
        results.append(
            ("limits", not bad, "; ".join(bad) or f"vel {vel[0]:.5f} rad/s, effort {eff.round(0).tolist()} N·m")
        )

        def set_target(q):
            arm.actuators.target_command.set_position_index(value=q.view(1, 6), joint_ids=ids)

        def step():
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)

        def teleport(q):
            q = q.view(1, 6)
            arm.write_joint_position_to_sim_index(position=q, joint_ids=ids)
            arm.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=ids)
            set_target(q)

        def deg(v):
            return torch.tensor(np.radians(v), device=dev, dtype=torch.float32)

        # 4. fk
        worst_p, worst_a = 0.0, 0.0
        for pose in FK_POSES:
            q = deg(pose)
            teleport(q)
            for _ in range(30):
                step()
            qs = arm.data.joint_pos.torch[0, ids].cpu().numpy()  # FK at the reached joint angles
            pw = arm.data.body_link_pose_w.torch[0].cpu().numpy()
            R0, p0 = quat_xyzw_matrix(pw[b_id, 3:]), pw[b_id, :3]
            R6, p6 = quat_xyzw_matrix(pw[f_id, 3:]), pw[f_id, :3]
            p_sim = R0.T @ (p6 + R6 @ np.array(RB10_FLANGE_OFFSET_POS) - p0)
            axis_sim = R0.T @ R6 @ np.array([0.0, -1.0, 0.0])
            p_ref, R_ref = urdf_fk(qs)
            axis_ref = R_ref @ np.array([0.0, -1.0, 0.0])
            worst_p = max(worst_p, float(np.linalg.norm(p_sim - p_ref)))
            worst_a = max(worst_a, math.degrees(math.acos(min(1.0, float(axis_sim @ axis_ref)))))
            print(f"  fk {pose}: sim {np.round(p_sim, 4).tolist()} urdf {np.round(p_ref, 4).tolist()}")
        results.append(
            ("fk", worst_p < 1e-3 and worst_a < 0.2, f"worst position {worst_p * 1000:.3f} mm, axis {worst_a:.3f} deg")
        )

        # 5. sag
        q = deg(STRETCHED)
        teleport(q)
        for _ in range(int(1.5 / SIM_DT)):
            step()
        err = np.degrees(np.abs(arm.data.joint_pos.torch[0, ids].cpu().numpy() - q.cpu().numpy()))
        tau = arm.data.applied_torque.torch[0, ids].cpu().numpy()
        sh = abs(float(tau[1]))
        results.append(
            (
                "sag",
                err.max() < 0.1 and sh < RB10_RATED_TORQUE["shoulder"],
                f"joint error {rl(err, 3)} deg; holding torque {rl(np.abs(tau), 1)} N·m "
                f"(rated {list(RB10_RATED_TORQUE.values())})",
            )
        )

        # 6. step + 7. jitter
        home = deg([0, 0, 90, 0, 90, 0])

        def step_response(size):
            """Settle times [s], overshoot [%] and the joint speeds after 0.5 s for a target step on every joint."""
            teleport(home)
            for _ in range(60):
                step()
            s0 = arm.data.joint_pos.torch[0, ids].cpu().numpy()
            goal = home + size
            set_target(goal)
            t, pos, vel = [], [], []
            for k in range(int(2.5 / SIM_DT)):
                step()
                t.append((k + 1) * SIM_DT)
                pos.append(arm.data.joint_pos.torch[0, ids].cpu().numpy())
                vel.append(arm.data.joint_vel.torch[0, ids].cpu().numpy())
            pos = np.array(pos)
            # progress toward the final position (the gravity sag differs between start and goal)
            frac = (pos - s0) / (pos[-1] - s0)
            settle = []
            for j in range(6):
                out = np.where(np.abs(frac[:, j] - 1.0) > 0.02)[0]
                settle.append(0.0 if not len(out) else (t[out[-1] + 1] if out[-1] + 1 < len(t) else math.inf))
            ss = np.degrees(np.abs(pos[-1] - goal.cpu().numpy()))
            return np.array(settle), (frac.max(axis=0) - 1.0) * 100, ss, np.array(vel)[np.array(t) > 0.5]

        settle, overshoot, ss, tail = step_response(STEP)
        results.append(
            (
                "step",
                settle.max() < 0.5 and overshoot.max() < 5.0 and ss.max() < 0.1,
                f"{math.degrees(STEP):g} deg: settle {rl(settle, 3)} s, overshoot {rl(overshoot, 2)} %, "
                f"final error {rl(ss, 3)} deg",
            )
        )
        for size in SAT_STEPS:
            big_settle, big_overshoot, _, _ = step_response(size)
            results.append(
                (
                    "sat",
                    None,
                    f"{math.degrees(size):g} deg (torque-saturated): settle {rl(big_settle, 3)} s, overshoot "
                    f"{rl(big_overshoot, 1)} %",
                )
            )
        rms = float(np.sqrt((tail**2).mean()))
        results.append(("jitter", rms < 1e-3, f"joint speed RMS after 0.5 s {rms:.2e} rad/s"))

        # 8. speed
        teleport(home)
        for _ in range(30):
            step()
        jump = home.clone()
        jump[0] += math.pi / 2
        jump[5] += math.pi / 2
        set_target(jump)
        peak = np.zeros(6)
        for _ in range(int(1.5 / SIM_DT)):
            step()
            peak = np.maximum(peak, np.abs(arm.data.joint_vel.torch[0, ids].cpu().numpy()))
        reached = np.degrees(arm.data.joint_pos.torch[0, ids].cpu().numpy() - home.cpu().numpy())
        results.append(
            (
                "speed",
                # MJWarp does not enforce joint velocity limits (see grasp_env_cfg.py): information only there
                peak[[0, 5]].max() <= RB10_MAX_VELOCITY * 1.05 if args_cli.backend != "newton_mjwarp" else None,
                f"peak base {peak[0]:.3f} wrist3 {peak[5]:.3f} rad/s (limit {RB10_MAX_VELOCITY}); moved "
                f"{reached[0]:.1f} / {reached[5]:.1f} deg in 1.5 s",
            )
        )

        print(f"\n[check_arm] backend={args_cli.backend}")
        for name, ok, detail in results:
            print(f"  {'INFO' if ok is None else 'PASS' if ok else 'FAIL'}  {name:7s} {detail}")
        graded = [ok for _, ok, _ in results if ok is not None]
        print(f"[check_arm] {sum(graded)}/{len(graded)} passed")


if __name__ == "__main__":
    main()
