"""Compute the RB10-1300 joint gains (``assets/arms.py`` ``RB10_1300E_STIFFNESS`` / ``RB10_1300E_DAMPING``)
from the simulator.

The v1 method (``data_collection_ur5_gripper`` ``isaacsim/scripts/compute_gain_seed.py``), redone for the v2 arm:

    I     = largest diagonal of the joint-space mass matrix over random poses, with and without the payload
            (so the drive is at least critically damped in every pose)
    tau_g = largest gravity torque per joint over the same poses and payload directions
    w     = max(w_settle = 5.83 / 0.3 s, w_grav = sqrt(tau_g / (0.05 deg * I)), 100 rad/s tracking lag)
    K     = I w^2,  D = 2 I w  (critical damping)

Payload on the flange (link6, tool axis -y), added to link6 in memory only: the v2 tool (gripper 0.5 kg spec + mount
0.043 + D456 0.116 = 0.66 kg, 5 cm out) and a 1.0 kg drone (Mavic 3 0.895 kg rounded up) at the gripper TCP
(flange + 5 mm plate + 0.11 m), 5 cm off the tool axis in each of four directions (v1: 1.5 kg Iris, 5 cm).

Usage (from the repository root):

    uv run --extra isaacsim python scripts/compute_arm_gains.py
"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Compute the RB10 joint gains.")
parser.add_argument("--samples", type=int, default=300, help="Random poses.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = "isaacsim_physx"

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402

from drone_grasp_rl.assets.arms import RB10_1300E_CFG, RB10_1300E_FLANGE_BODY_NAME, RB10_1300E_JOINT_NAMES  # noqa: E402
from drone_grasp_rl.physics import SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

SETTLE = 0.3
"""[s] settle time design (2 % with critical damping ~ 5.83 / w)."""
SAG = math.radians(0.05)
"""[rad] allowed static sag from gravity."""
W_LAG = 100.0
"""[rad/s] tracking lag floor (v1)."""
FLANGE_Y = -0.1153
"""[m] flange face along link6 y (URDF tcp)."""
TOOL = (0.66, 0.05)
"""(mass [kg], distance from the flange along the tool axis [m]): gripper + mount + D456."""
DRONE = (1.0, 0.005 + 0.11, 0.05)
"""(mass [kg], distance along the tool axis [m], offset off the axis [m]) of the drone."""
OFF_DIRS = [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
"""Off-axis directions of the drone in link6 (perpendicular to the tool axis y)."""

physics_cfg = DroneGraspPhysicsCfg().isaacsim_physx
arm_cfg = replace(RB10_1300E_CFG, prim_path="{ENV_REGEX_NS}/Arm")
arm_cfg.actuators = {
    # stiff hold so every sampled pose stays put while the matrices are read
    "arm": ImplicitActuatorCfg(joint_names_expr=RB10_1300E_JOINT_NAMES, stiffness=1e7, damping=1e5, armature=0.0)
}


@configclass
class GainSceneCfg(InteractiveSceneCfg):
    arm = arm_cfg


def payload_inertial(m0, c0, I0, off_dir):
    """link6 mass, COM and inertia tensor (about the COM, link6 axes) with the point-mass payload added."""
    axis = np.array([0.0, -1.0, 0.0])
    pts = [(TOOL[0], np.array([0.0, FLANGE_Y, 0.0]) + TOOL[1] * axis)]
    if off_dir is not None:
        pts.append((DRONE[0], np.array([0.0, FLANGE_Y, 0.0]) + DRONE[1] * axis + DRONE[2] * np.array(off_dir, float)))
    m = m0 + sum(p[0] for p in pts)
    c = (m0 * c0 + sum(p[0] * p[1] for p in pts)) / m
    J = I0 + m0 * ((c0 - c) @ (c0 - c) * np.eye(3) - np.outer(c0 - c, c0 - c))
    for mp, r in pts:
        d = r - c
        J += mp * (d @ d * np.eye(3) - np.outer(d, d))
    return m, c, J


def set_mass(prim, m, c, J):
    from pxr import Gf, UsdPhysics

    w, V = np.linalg.eigh(J)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    q = Gf.Matrix3d(*V.T.flatten().tolist()).ExtractRotation().GetQuat()  # rows = principal axes
    api = UsdPhysics.MassAPI(prim)
    api.GetMassAttr().Set(float(m))
    api.GetCenterOfMassAttr().Set(Gf.Vec3f(*map(float, c)))
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, w)))
    api.GetPrincipalAxesAttr().Set(Gf.Quatf(q))


def main():
    # pxr only after the app is up (an early import loads a second USD build and breaks Kit)
    cases = [None, *OFF_DIRS]  # env 0: arm alone, envs 1..4: tool + drone off-axis in each direction
    with launch_simulation(cfg=physics_cfg, launcher_args=args_cli):
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device, physics=physics_cfg)
        )
        scene = instantiate(GainSceneCfg(num_envs=len(cases), env_spacing=4.0, replicate_physics=False))
        from pxr import Gf, Usd, UsdPhysics

        stage = sim.stage
        for i, off in enumerate(cases):
            root = stage.GetPrimAtPath(f"/World/envs/env_{i}/Arm")
            link6 = next(
                p
                for p in Usd.PrimRange(root)
                if p.GetName() == RB10_1300E_FLANGE_BODY_NAME and p.HasAPI(UsdPhysics.MassAPI)
            )
            api = UsdPhysics.MassAPI(link6)
            m0, c0 = api.GetMassAttr().Get(), np.array(api.GetCenterOfMassAttr().Get(), float)
            d0 = np.array(api.GetDiagonalInertiaAttr().Get(), float)
            R0 = np.array(Gf.Matrix3d(Gf.Rotation(api.GetPrincipalAxesAttr().Get())).GetTranspose(), float)
            I0 = R0 @ np.diag(d0) @ R0.T
            if i == 0:
                print(f"[gains] link6 as converted: mass {m0:.3f} kg, com {np.round(c0, 4).tolist()}")
                continue
            m, c, J = payload_inertial(m0, c0, I0, off)
            set_mass(link6, m, c, J)
            if i == 1:
                print(f"[gains] link6 + payload: mass {m:.3f} kg, com {np.round(c, 4).tolist()} m")
        sim.reset()
        arm = scene["arm"]
        ids = [arm.joint_names.index(n) for n in RB10_1300E_JOINT_NAMES]
        n = len(cases)
        rng = np.random.default_rng(0)
        lim = arm.data.joint_pos_limits.torch[0].cpu().numpy()[ids]
        lo, hi = np.maximum(lim[:, 0], -math.pi), np.minimum(lim[:, 1], math.pi)
        poses = [np.zeros(6), np.array([0, math.pi / 2, 0, 0, 0, 0]), np.array([0, math.pi / 2, 0, math.pi / 2, 0, 0])]
        poses += [rng.uniform(lo, hi) for _ in range(args_cli.samples)]
        I_all, G_all = [], []
        for q in poses:
            qt = torch.tensor(np.tile(q, (n, 1)), device=sim.device, dtype=torch.float32)
            for _ in range(2):
                arm.write_joint_position_to_sim_index(position=qt, joint_ids=ids)
                arm.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qt), joint_ids=ids)
                arm.actuators.target_command.set_position_index(value=qt, joint_ids=ids)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(SIM_DT)
            M = arm.data.mass_matrix.torch.cpu().numpy()
            g = arm.data.gravity_compensation_forces.torch.cpu().numpy()
            I_all.append(np.stack([np.diag(M[e])[ids] for e in range(n)]))
            G_all.append(np.abs(g[:, ids]))
            err = float(np.abs(arm.data.joint_pos.torch.cpu().numpy()[:, ids] - q).max())
            if err > 1e-3:
                raise RuntimeError(f"pose not held ({err:.4f} rad)")
        I_all, G_all = np.array(I_all), np.array(G_all)  # (pose, env, joint)
        i_max = I_all.max(axis=(0, 1))
        g_max = G_all.max(axis=(0, 1))
        w_settle = 5.83 / SETTLE
        w_grav = np.sqrt(g_max / (SAG * i_max))
        w = np.maximum(np.maximum(w_settle, w_grav), W_LAG)
        K, D = i_max * w**2, 2 * i_max * w
        print(f"[gains] {len(poses)} poses x {n} payload cases, dt {SIM_DT:.5f} s; w_settle {w_settle:.1f} rad/s")
        print(
            f"  {'joint':9s} {'I_max':>8s} {'I_alone':>8s} {'tau_g':>8s} {'w_grav':>7s} {'w':>7s} {'K':>11s} {'D':>9s}"
            f" {'w*dt':>5s}"
        )
        for j, name in enumerate(RB10_1300E_JOINT_NAMES):
            print(
                f"  {name:9s} {i_max[j]:8.4f} {I_all[:, 0, j].max():8.4f} {g_max[j]:8.2f} {w_grav[j]:7.1f} {w[j]:7.1f} "
                f"{K[j]:11.1f} {D[j]:9.2f} {w[j] * SIM_DT:5.2f}"
            )
        print(
            "RB10_1300E_STIFFNESS = {"
            + ", ".join(f'"{nm}": {K[j]:.1f}' for j, nm in enumerate(RB10_1300E_JOINT_NAMES))
            + "}"
        )
        print(
            "RB10_1300E_DAMPING = {"
            + ", ".join(f'"{nm}": {D[j]:.2f}' for j, nm in enumerate(RB10_1300E_JOINT_NAMES))
            + "}"
        )
        print(
            "gravity torque max (N·m): "
            + ", ".join(f"{nm} {g_max[j]:.1f}" for j, nm in enumerate(RB10_1300E_JOINT_NAMES))
        )


if __name__ == "__main__":
    main()
