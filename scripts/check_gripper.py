"""Check the standalone RH-P12-RN(A) gripper asset (``assets/grippers.py``) against the v1 / measured values.

Spawns the gripper fixed in the air (fingers pointing +z) and a free 0.8 kg box without gravity (like the hovering
v1 drone, so both finger sides must carry the same force), as wide as the v1 drone waist (81.3 mm). The box waits
away from the gripper for the empty checks and is then placed between the fingers.
Prints PASS/FAIL for each check:

1. names    leader, mimic followers, base and finger bodies exist (4 DOF)
2. mass     total mass equals the source URDF (0.416 kg)
3. limits   all four joints 0 .. 1.1351 rad
4. close    empty close with the profile (0.516 rad/s target) ends at 62..65.1 deg, 62 deg reached in 1.9..2.4 s
            (real gripper: full stroke in about 2.24 s)
5. mimic    followers track the leader during the close (max error < 1.5 deg)
6. open     reopens below 2 deg within 2.6 s (real: about 2.20 s)
7. grasp    closing on the box stalls below 62 deg (v1 judge: a grasp, not an empty close)
8. squeeze  steady normal force per side 15..40 N (data_collection_ur5_gripper: about 22-25 N per finger with
            effort 2.28 N·m and armature 0.01; target 400 mA ~ 20 N)

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_gripper.py --backend isaacsim_physx
    uv run python scripts/check_gripper.py --backend newton_mjwarp
    # add --viz kit or --viz newton_gl to watch
"""

import argparse
import math
import xml.etree.ElementTree as ET

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the standalone RH-P12-RN(A) gripper asset.")
parser.add_argument("--backend", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = args_cli.backend

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402

from drone_grasp_rl.assets.grippers import (  # noqa: E402
    FINGER_BODY_NAMES,
    GRIPPER_BASE_BODY_NAME,
    GRIPPER_BODY_PRIM_PATHS,
    GRIPPER_CLOSED_POS,
    GRIPPER_JOINT_NAME,
    GRIPPER_MIMIC_JOINT_NAMES,
    GRIPPER_PROFILE_VELOCITY,
    RH_P12_RN_A_CFG,
    RH_P12_RN_A_URDF_PATH,
    TCP_OFFSET_POS,
)
from drone_grasp_rl.physics import PHYSICS_VARIANT, SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

GRIPPER_POS = (0.0, 0.0, 1.0)
"""Gripper mount face in the world [m] (fingers point +z)."""
BOX_SIZE = (0.04, 0.0813, 0.03)
"""Box [m]: y = v1 drone waist width (``drones.DRONE_GRASP_WIDTH``) along the finger opening direction."""
BOX_GRASP_POS = (GRIPPER_POS[0], GRIPPER_POS[1], GRIPPER_POS[2] + TCP_OFFSET_POS[2])
BOX_AWAY_POS = (1.0, 0.0, 1.0)

physics_cfg = getattr(DroneGraspPhysicsCfg(), args_cli.backend)
gripper_cfg = replace(RH_P12_RN_A_CFG, prim_path="{ENV_REGEX_NS}/Gripper")
gripper_cfg.spawn.variants = {"Physics": PHYSICS_VARIANT[args_cli.backend]}
gripper_cfg.init_state.pos = GRIPPER_POS


@configclass
class CheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    gripper = gripper_cfg
    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=BOX_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.3, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=BOX_AWAY_POS),
    )


# one filtered contact sensor per finger link (as the v1 judge does with the drone)
for _name in FINGER_BODY_NAMES:
    setattr(
        CheckSceneCfg,
        f"contact_{_name}",
        ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Gripper/" + GRIPPER_BODY_PRIM_PATHS[_name],
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Box"],
        ),
    )


def urdf_total_mass() -> float:
    return sum(float(m.get("value")) for m in ET.parse(RH_P12_RN_A_URDF_PATH).getroot().iter("mass"))


def main():
    with launch_simulation(cfg=physics_cfg, launcher_args=args_cli):
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device, physics=physics_cfg)
        )
        sim.set_camera_view([0.35, -0.35, 1.25], [0.0, 0.0, 1.08])
        scene = instantiate(CheckSceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        gripper, box = scene["gripper"], scene["box"]
        results = []

        # 1. names
        joints = [GRIPPER_JOINT_NAME] + GRIPPER_MIMIC_JOINT_NAMES
        missing = [n for n in joints if n not in gripper.joint_names]
        missing += [n for n in [GRIPPER_BASE_BODY_NAME] + FINGER_BODY_NAMES if n not in gripper.body_names]
        print(f"[check] backend={args_cli.backend} joints={gripper.joint_names} bodies={gripper.body_names}")
        results.append(("names", not missing and gripper.num_joints == 4, f"dof={gripper.num_joints} missing={missing}"))
        g_id = gripper.joint_names.index(GRIPPER_JOINT_NAME)
        m_ids = [gripper.joint_names.index(n) for n in GRIPPER_MIMIC_JOINT_NAMES]

        # 2. mass
        mass = float(gripper.data.body_mass.torch[0].sum())
        ref = urdf_total_mass()
        results.append(("mass", abs(mass - ref) < 1e-3, f"sim={mass:.4f} kg urdf={ref:.4f} kg"))

        # 3. limits
        lim = gripper.data.joint_pos_limits.torch[0]
        ok = bool(torch.allclose(lim[:, 0], torch.zeros(4, device=sim.device), atol=1e-4)) and bool(
            torch.allclose(lim[:, 1], torch.full((4,), GRIPPER_CLOSED_POS, device=sim.device), atol=1e-3)
        )
        results.append(("limits", ok, f"lower={lim[:, 0].tolist()} upper={[round(v, 4) for v in lim[:, 1].tolist()]}"))

        def place_box(pos):
            pose = torch.tensor([[*pos, 0.0, 0.0, 0.0, 1.0]], device=sim.device)
            pose[:, :3] += scene.env_origins
            box.write_root_pose_to_sim_index(root_pose=pose)
            box.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=sim.device))

        def step(target: float):
            gripper.actuators.target_command.set_position_index(
                value=torch.full((1, 1), target, device=sim.device), joint_ids=[g_id]
            )
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)

        def profile(goal: float, seconds: float, start: float):
            """Move the target toward ``goal`` at the profile speed (as the task's action term does)."""
            target, trace = start, []
            for k in range(int(seconds / SIM_DT)):
                target = min(goal, target + GRIPPER_PROFILE_VELOCITY * SIM_DT) if goal > start else max(
                    goal, target - GRIPPER_PROFILE_VELOCITY * SIM_DT
                )
                step(target)
                q = gripper.data.joint_pos.torch[0]
                trace.append(((k + 1) * SIM_DT, float(q[g_id]), float((q[m_ids] - q[g_id]).abs().max())))
            return trace

        gripper.write_joint_position_to_sim_index(position=gripper.data.default_joint_pos.torch.clone())
        gripper.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(gripper.data.default_joint_vel.torch))
        place_box(BOX_AWAY_POS)
        scene.reset()
        for _ in range(60):
            step(0.0)

        # 4./5. empty close
        trace = profile(GRIPPER_CLOSED_POS, 4.0, 0.0)
        t_62 = next((t for t, q, _ in trace if math.degrees(q) >= 62.0), None)
        closed = math.degrees(trace[-1][1])
        mimic_err = math.degrees(max(e for _, _, e in trace))
        results.append(
            ("close", 62.0 <= closed <= 65.1 and t_62 is not None and 1.9 <= t_62 <= 2.4,
             f"final={closed:.2f} deg, 62 deg at {t_62} s")
        )
        results.append(("mimic", mimic_err < 1.5, f"max |follower - leader|={mimic_err:.3f} deg"))

        # 6. open
        trace = profile(0.0, 4.0, GRIPPER_CLOSED_POS)
        t_open = next((t for t, q, _ in trace if math.degrees(q) < 2.0), None)
        results.append(
            ("open", t_open is not None and t_open <= 2.6, f"final={math.degrees(trace[-1][1]):.2f} deg, <2 deg at {t_open} s")
        )

        # 7./8. grasp the box at the TCP
        place_box(BOX_GRASP_POS)
        for _ in range(30):
            step(0.0)
        trace = profile(GRIPPER_CLOSED_POS, 4.0, 0.0)
        stall = math.degrees(trace[-1][1])
        q = gripper.data.joint_pos.torch[0]
        print(f"[check] stalled joints {dict(zip(gripper.joint_names, [round(math.degrees(v), 2) for v in q.tolist()]))}")
        shift = (box.data.root_pos_w.torch[0] - scene.env_origins[0] - torch.tensor(BOX_GRASP_POS, device=sim.device))
        print(f"[check] box moved {[round(v * 1000, 2) for v in shift.tolist()]} mm")
        sides = {"right": 0.0, "left": 0.0}
        for name in FINGER_BODY_NAMES:
            f = scene[f"contact_{name}"].data.force_matrix_w.torch[0].sum(dim=(0, 1))
            print(f"[check] contact {name}: force {[round(v, 2) for v in f.tolist()]} N")
            # y = finger opening direction; names end in r1/r2 (right) or l1/l2 (left)
            sides["right" if name[-2] == "r" else "left"] += float(f[1].abs())
        results.append(("grasp", stall < 62.0, f"stalled at {stall:.2f} deg"))
        results.append(
            ("squeeze", all(15.0 <= v <= 40.0 for v in sides.values()),
             f"normal force right={sides['right']:.1f} N left={sides['left']:.1f} N")
        )

        print("[check] ---------------- results ----------------")
        for name, ok, info in results:
            print(f"[check] {'PASS' if ok else 'FAIL'}  {name:8s} {info}")
        print(f"[check] {sum(ok for _, ok, _ in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
