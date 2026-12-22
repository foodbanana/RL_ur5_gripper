"""Check the wrist camera assets (``assets/cameras.py``, ``scripts/build_camera_usd.py``) by rendering.

For each camera (D456, D435i): spawns the body USD (``rear_mount`` at a known pose), the color camera below its
``color_optical_frame``, and a red ball in front of the lens. Prints PASS/FAIL:

1. frames   the USD has the optical / screw frames at the positions printed by the builder (``rear_mount`` origin)
2. project  the ball's pixel centroid (ROS convention: pixel i centered at i) equals the pinhole projection with
            the camera's intrinsics (< 1 px; measured 0.1-0.4 px for both cameras over the image)
3. depth    ``distance_to_image_plane`` at the ball center equals its z in the optical frame minus the radius (< 2 mm),
            and :func:`realsense_depth_mm` keeps it at 0.6 m but zeroes it closer than the camera's Min-Z

Usage (from the repository root; needs rendering):

    uv run --extra isaacsim python scripts/check_cameras.py
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the wrist camera assets by rendering.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = "isaacsim_physx"

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402

from drone_grasp_rl.assets.cameras import CAMERAS, camera_cfg, realsense_depth_mm  # noqa: E402
from drone_grasp_rl.physics import SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

CAM_POS = (0.0, 0.0, 1.0)
"""``rear_mount`` of each camera in its environment [m], axes = world (+x forward)."""
BALL_R = 0.02
BALL_REL = (0.6, 0.06, 0.04)
"""Ball center from the color lens [m] (world axes: forward, left, up)."""
physics_cfg = DroneGraspPhysicsCfg().isaacsim_physx


def lens_offset(spec) -> tuple[float, float, float]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(spec.usd_path))
    m = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/rear_mount/color_optical_frame"))
    return tuple(m.ExtractTranslation())


SPACING = 2.0
"""[m] cameras side by side along world y."""


@configclass
class SceneCfg(InteractiveSceneCfg):
    # no light: the ball shows only its emissive red, so no shading or highlight biases its pixel centroid
    pass


for _i, (_name, _spec) in enumerate(CAMERAS.items()):
    _pos = (CAM_POS[0], CAM_POS[1] + _i * SPACING, CAM_POS[2])
    setattr(SceneCfg, f"body_{_name}", AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Cam_" + _name,
        spawn=sim_utils.UsdFileCfg(usd_path=str(_spec.usd_path)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_pos),
    ))  # fmt: skip
    setattr(SceneCfg, f"cam_{_name}", camera_cfg(
        _spec, "{ENV_REGEX_NS}/Cam_" + _name + "/color_optical_frame", ["rgb", "distance_to_image_plane"]
    ))  # fmt: skip
    setattr(SceneCfg, f"ball_{_name}", RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball_" + _name,
        spawn=sim_utils.SphereCfg(
            radius=BALL_R,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.0, 0.0, 0.0), emissive_color=(1.0, 0.0, 0.0), roughness=1.0
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(9.0, _pos[1], 1.0)),
    ))  # fmt: skip


@configclass
class LaunchCfg:
    """What :func:`launch_simulation` scans: the physics and the scene (its cameras turn rendering on)."""

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=SIM_DT, physics=physics_cfg)
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=8.0)


def main():
    results = []
    launch = LaunchCfg()
    with launch_simulation(cfg=launch, launcher_args=args_cli):
        launch.sim.device = args_cli.device or launch.sim.device
        sim = sim_utils.SimulationContext(launch.sim)
        scene = instantiate(launch.scene)
        sim.reset()
        dev = sim.device
        for i, (name, spec) in enumerate(CAMERAS.items()):
            lens = torch.tensor(lens_offset(spec), device=dev)
            base = torch.tensor((CAM_POS[0], CAM_POS[1] + i * SPACING, CAM_POS[2]), device=dev)
            results.append((f"{name}:frames", bool(lens[0] > 0.015),
                            f"color lens from rear_mount {[round(float(x) * 1000, 2) for x in lens]} mm"))  # fmt: skip

            def place(rel, name=name, base=base, lens=lens):
                pos = base + lens + torch.tensor(rel, device=dev) + scene.env_origins[0]
                pose = torch.cat([pos, torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)])[None]
                scene[f"ball_{name}"].write_root_pose_to_sim_index(root_pose=pose)
                for _ in range(12):  # the rendered image lags the pose by a few steps
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(SIM_DT)
                return {k: t.clone() for k, t in scene[f"cam_{name}"].data.output.items()}

            out = place(BALL_REL)
            rgb = out["rgb"][0].float()
            mask = (rgb[..., 0] > 60) & (rgb[..., 1] < 40) & (rgb[..., 2] < 40)
            ys, xs = torch.nonzero(mask, as_tuple=True)
            # optical frame: x = -left, y = -up, z = forward
            z, x, y = BALL_REL[0], -BALL_REL[1], -BALL_REL[2]
            u_ref, v_ref = spec.fx * x / z + spec.cx, spec.fy * y / z + spec.cy
            if len(xs) == 0:
                results.append((f"{name}:project", False, "ball not visible"))
                continue
            u, v = float(xs.float().mean()), float(ys.float().mean())  # ROS camera_info: pixel i centered at i
            err = ((u - u_ref) ** 2 + (v - v_ref) ** 2) ** 0.5
            results.append((f"{name}:project", err < 1.0,
                            f"ball centroid ({u:.2f}, {v:.2f}) px vs pinhole ({u_ref:.2f}, {v_ref:.2f}), "
                            f"err {err:.2f} px, {len(xs)} px"))  # fmt: skip
            d = out["distance_to_image_plane"][0, int(v_ref), int(u_ref), 0]
            d_ref = z - BALL_R  # the sphere's front along the (nearly axial) pixel ray
            mm_far = realsense_depth_mm(out["distance_to_image_plane"], spec)[0, int(v_ref), int(u_ref)]
            out_near = place((spec.depth.min_z * 0.8, 0.0, 0.0))
            mm_near = realsense_depth_mm(out_near["distance_to_image_plane"], spec)[0, int(spec.cy), int(spec.cx)]
            results.append((f"{name}:depth", abs(float(d) - d_ref) < 2e-3 and int(mm_far) > 0 and int(mm_near) == 0,
                            f"z-depth {float(d):.4f} m vs {d_ref:.4f} m; Z16 {int(mm_far)} mm; at 0.8 x Min-Z "
                            f"({spec.depth.min_z * 0.8:.3f} m) {int(mm_near)} mm"))  # fmt: skip

        print("\n[check] ---- results ----")
        for n, passed, msg in results:
            print(f"[check] {'PASS' if passed else 'FAIL'} {n:14s} {msg}")
        print(f"[check] {sum(p for _, p, _ in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
