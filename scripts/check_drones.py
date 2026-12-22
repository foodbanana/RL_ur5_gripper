"""Check the measured drone assets (SPRY+ and Mavic 3, ``assets/drones.py``) on one backend.

Spawns both drones over a ground plane and prints PASS/FAIL per drone:

1. names   bodies ``body`` + ``rotor0..3`` and joints ``joint0..3`` (the Iris layout)
2. mass    total mass = the module's ``MASS`` (< 1 g) and the body CoM = the module's ``COM`` (< 0.5 mm)
3. hover   with per-body gravity compensation the drone drifts < 5 mm and tilts < 1 deg in 2 s
4. rest    dropped from 5 mm above the ground it settles (speed < 5 mm/s) on its supports: SPRY+ level (< 1 deg) with
           the origin 49 mm up (+-2 mm), Mavic 3 nose-up 4.3 deg (front feet and rear motors; +-1.5 deg)
5. disk    a 20 mm cube dropped on the swept propeller disk of rotor 2, outside the body, stays on it (rests on top of
           the disk, +-3 mm) and the drone does not move (the disk collides; parent-child contacts are filtered)

``--mesh`` loads the local detailed Mavic 3 visual (if built) instead of the piece visual; physics is the same.

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_drones.py --backend isaacsim_physx
    uv run python scripts/check_drones.py --backend newton_mjwarp
    # add --viz kit or --viz newton_gl to watch
"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the measured drone assets.")
parser.add_argument("--backend", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--mesh", action="store_true", help="Use the local detailed Mavic 3 visual if it exists.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = args_cli.backend

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402

from drone_grasp_rl.assets import mavic3, spry_plus  # noqa: E402
from drone_grasp_rl.assets.drones import IRIS_CFG, SPRY_PLUS_USD_PATH, mavic3_usd_path  # noqa: E402
from drone_grasp_rl.physics import SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

physics_cfg = getattr(DroneGraspPhysicsCfg(), args_cli.backend)
HOVER_Z = 1.0
MAVIC_REST_PITCH = math.degrees(math.atan2(19.0, 115.7 + 121.2 + 13.0))
"""Front foot pads (x 115.7, z -60) and the rear rim of the rear motor bottoms (x -134.2, z -41)."""
DRONES = {
    "spry_plus": (spry_plus, str(SPRY_PLUS_USD_PATH), (0.0, -0.4)),
    "mavic3": (mavic3, str(mavic3_usd_path(prefer_mesh=args_cli.mesh)), (0.0, 0.4)),
}


def drone_cfg(name: str):
    _, usd, (x, y) = DRONES[name]
    cfg = IRIS_CFG.replace(prim_path="{ENV_REGEX_NS}/" + name, spawn=IRIS_CFG.spawn.replace(usd_path=usd))
    cfg.init_state.pos = (x, y, HOVER_Z)
    return cfg


@configclass
class CheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    spry_plus = drone_cfg("spry_plus")
    mavic3 = drone_cfg("mavic3")
    cube_spry_plus = None
    cube_mavic3 = None


CUBE = 0.02


def cube_cfg(name: str, y: float) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube_" + name,
        spawn=sim_utils.CuboidCfg(
            size=(CUBE, CUBE, CUBE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.3, 0.9)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, y, CUBE / 2)),
    )


def main():
    with launch_simulation(cfg=physics_cfg, launcher_args=args_cli):
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device, physics=physics_cfg)
        )
        sim.set_camera_view([0.9, -0.9, 0.6], [0.0, 0.0, 0.1])
        scene_cfg = CheckSceneCfg(num_envs=1, env_spacing=3.0)
        scene_cfg.cube_spry_plus = cube_cfg("spry_plus", -0.4)
        scene_cfg.cube_mavic3 = cube_cfg("mavic3", 0.4)
        scene = instantiate(scene_cfg)
        sim.reset()
        drones = {n: scene[n] for n in DRONES}
        dev = sim.device
        results = []
        print(f"[check] backend={args_cli.backend} mavic3 usd={DRONES['mavic3'][1].split('drones/')[-1]}")

        hover = {}
        for n, d in drones.items():
            mod = DRONES[n][0]
            names_ok = d.body_names[0] == "body" or "body" in d.body_names
            names_ok &= all(f"rotor{i}" in d.body_names for i in range(4))
            names_ok &= sorted(d.joint_names) == [f"joint{i}" for i in range(4)]
            results.append((n, "names", names_ok, f"bodies={d.body_names} joints={d.joint_names}"))
            masses = d.data.body_mass.torch[0]
            total = float(masses.sum())
            b = d.body_names.index("body")
            com = d.data.body_com_pos_b.torch[0, b].cpu().tolist()
            com_err = max(abs(c - e) for c, e in zip(com, mod.COM, strict=True)) * 1000
            results.append(
                (
                    n,
                    "mass",
                    abs(total - mod.MASS) < 1e-3 and com_err < 0.5,
                    f"total={total:.4f} kg (module {mod.MASS}), body CoM={[round(c * 1000, 2) for c in com]} mm "
                    f"(module {[c * 1000 for c in mod.COM]})",
                )
            )
            f = torch.zeros(1, d.num_bodies, 3, device=dev)
            f[0, :, 2] = masses * 9.81
            hover[n] = f

        def step(n_steps: int, wrench: bool):
            for _ in range(n_steps):
                for n, d in drones.items():
                    forces = hover[n] if wrench else torch.zeros_like(hover[n])
                    d.permanent_wrench_composer.set_forces_and_torques_index(
                        forces=forces, body_ids=list(range(d.num_bodies)), is_global=True
                    )
                scene.write_data_to_sim()
                sim.step()
                scene.update(SIM_DT)

        def place(z_of: dict):
            for n, d in drones.items():
                pose = d.data.default_root_pose.torch.clone()
                pose[:, :3] += scene.env_origins
                pose[:, 2] = z_of[n]
                d.write_root_pose_to_sim_index(root_pose=pose)
                d.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(d.data.default_root_vel.torch))
            scene.reset()

        # 3. hover
        place({n: HOVER_Z for n in drones})
        start = {n: d.data.root_pose_w.torch[0, :3].clone() for n, d in drones.items()}
        step(int(2.0 / SIM_DT), wrench=True)
        for n, d in drones.items():
            p = d.data.root_pose_w.torch[0]
            drift = float(torch.linalg.norm(p[:3] - start[n])) * 1000
            tilt = math.degrees(
                float(
                    math_utils.quat_error_magnitude(
                        p[3:7].unsqueeze(0), torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=dev)
                    )[0]
                )
            )
            results.append((n, "hover", drift < 5.0 and tilt < 1.0, f"drift={drift:.2f} mm tilt={tilt:.3f} deg"))

        # 4. rest on the ground
        place({"spry_plus": spry_plus.GROUND_TO_ORIGIN / 1000 + 0.005, "mavic3": 0.060 + 0.005})
        step(int(3.0 / SIM_DT), wrench=False)
        for n, d in drones.items():
            p = d.data.root_pose_w.torch[0]
            x_axis = math_utils.quat_apply(p[3:7].unsqueeze(0), torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]
            y_axis = math_utils.quat_apply(p[3:7].unsqueeze(0), torch.tensor([[0.0, 1.0, 0.0]], device=dev))[0]
            pitch_up = math.degrees(math.asin(float(x_axis[2])))
            roll = math.degrees(math.asin(float(y_axis[2])))
            speed = float(torch.linalg.norm(d.data.root_lin_vel_w.torch[0])) * 1000
            z_mm = float(p[2]) * 1000
            info = f"origin z={z_mm:.1f} mm nose-up={pitch_up:.2f} deg roll={roll:.2f} deg speed={speed:.2f} mm/s"
            if n == "spry_plus":
                ok = abs(pitch_up) < 1.0 and abs(roll) < 1.0 and abs(z_mm - spry_plus.GROUND_TO_ORIGIN) < 2.0
            else:
                ok = abs(pitch_up - MAVIC_REST_PITCH) < 1.5 and abs(roll) < 1.0
                info += f" (expected {MAVIC_REST_PITCH:.2f})"
            results.append((n, "rest", ok and speed < 5.0, info))

        # 5. a cube dropped on the propeller disk of rotor 2 (front left), 0.7 R outward from the hub
        before = {n: d.data.root_pose_w.torch[0, :3].clone() for n, d in drones.items()}
        hub_top = {}
        for n, d in drones.items():
            mod = DRONES[n][0]
            hub = d.data.body_pose_w.torch[0, d.body_names.index("rotor2"), :3]
            c = scene[f"cube_{n}"]
            pose = c.data.default_root_pose.torch.clone()
            pose[0, :3] = hub + torch.tensor([0.0, 0.7 * mod.PROP_RADIUS / 1000, 0.03], device=dev)
            c.write_root_pose_to_sim_index(root_pose=pose)
            c.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(c.data.default_root_vel.torch))
            hub_top[n] = float(hub[2]) + mod.PROP_DISK_HEIGHT / 2000
        step(int(1.5 / SIM_DT), wrench=False)
        for n, d in drones.items():
            cz = float(scene[f"cube_{n}"].data.root_pose_w.torch[0, 2])
            moved = float(torch.linalg.norm(d.data.root_pose_w.torch[0, :3] - before[n])) * 1000
            err = (cz - CUBE / 2 - hub_top[n]) * 1000
            info = f"cube bottom - disk top = {err:+.1f} mm (top z {hub_top[n] * 1000:.1f}), drone moved {moved:.2f} mm"
            results.append((n, "disk", abs(err) < 3.0 and moved < 2.0, info))

        print("[check] ---------------- results ----------------")
        for n, name, ok, info in results:
            print(f"[check] {'PASS' if ok else 'FAIL'}  {n:9s} {name:6s} {info}")
        print(f"[check] {sum(ok for *_, ok, _ in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
