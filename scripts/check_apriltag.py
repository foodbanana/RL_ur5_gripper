"""Check the AprilTag plate on the v2 Stewart platform (``assets/apriltag.py``, ``scripts/build_stewart_v2_usd.py``).

Spawns the ``sim`` and the ``real`` platform side by side with a camera 1.2 m above each tag (looking down, image top
= platform +x, D456 color intrinsics) and a dome light. Prints PASS/FAIL per version:

1. frame    ``top_plate/apriltag/apriltag_frame`` at the configured place (top face) and the plate has a collider
2. detect   OpenCV (DICT_APRILTAG_36h11) finds only the configured id in the rendered image
3. pose     the tag's edge in the image is f x size / height (< 2 px), its center is at the principal point
            (< 3 px), and it is upright: image top = platform +x, as on the Gazebo boat. The black square renders
            about 1 px smaller than its geometry at any distance (edge blur seen through the display gamma, also in
            50 % intensity crossings): 1.1 px at 1.2 m, 1.4 px at 0.6 m, so the solvePnP distance reads 1-2 % long.
            At 2.4 m (32 px, 4 px per cell) OpenCV no longer finds the tag.

Usage (from the repository root; needs rendering):

    uv run --extra isaacsim python scripts/check_apriltag.py
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the AprilTag plate on the v2 Stewart platform by rendering.")
parser.add_argument("--cam-height", type=float, default=1.2, help="[m] camera above the tag's top face")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = "isaacsim_physx"

import math  # noqa: E402

import numpy as np  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402

from drone_grasp_rl.assets import apriltag as at  # noqa: E402
from drone_grasp_rl.assets import stewart as st  # noqa: E402
from drone_grasp_rl.assets import stewart_v2 as sv  # noqa: E402
from drone_grasp_rl.assets.cameras import D456, pinhole_spawn_cfg  # noqa: E402
from drone_grasp_rl.physics import SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

VERSIONS = ("sim", "real")
SPACING = 3.0
"""[m] platforms side by side along world y."""
CAM_HEIGHT = args_cli.cam_height
"""[m] camera above the tag's top face."""
# ROS optical axes in the world: x = -y (image right), y = -x (image down: image top = +x), z = -z (looking down);
# a half turn about (1, -1, 0) / sqrt(2), quaternion (x, y, z, w)
CAM_ROT = (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0)
physics_cfg = DroneGraspPhysicsCfg().isaacsim_physx


def subpix_parameters():
    """ArUco detector parameters with sub-pixel corners: the default (no refinement) takes the corners about 1 px
    inside the black square, so a marker of 50 px reads about 2 % too far."""
    import cv2

    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return p


def tag_top_in_platform():
    p = sv.APRILTAG_POS_TOP
    return (p[0], p[1], st.HEIGHT + p[2] + at.APRILTAG_THICKNESS)


@configclass
class SceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


for _i, _v in enumerate(VERSIONS):
    _y = _i * SPACING
    _tag = tag_top_in_platform()
    setattr(SceneCfg, f"stewart_{_v}", sv.stewart_v2_cfg(_v).replace(
        prim_path="{ENV_REGEX_NS}/Stewart_" + _v,
        init_state=sv.stewart_v2_cfg(_v).init_state.replace(pos=(0.0, _y, 0.0)),
    ))  # fmt: skip
    setattr(SceneCfg, f"cam_{_v}", CameraCfg(
        prim_path="{ENV_REGEX_NS}/TagCam_" + _v,
        offset=CameraCfg.OffsetCfg(pos=(_tag[0], _y + _tag[1], _tag[2] + CAM_HEIGHT), rot=CAM_ROT, convention="ros"),
        spawn=pinhole_spawn_cfg(D456),
        data_types=["rgb"],
        width=D456.width,
        height=D456.height,
    ))  # fmt: skip


@configclass
class LaunchCfg:
    """What :func:`launch_simulation` scans: the physics and the scene (its cameras turn rendering on)."""

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=SIM_DT, physics=physics_cfg)
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=8.0)


def check_frame(version):
    from pxr import Usd, UsdGeom, UsdPhysics

    path = sv.STEWART_REAL_USD_PATH if version == "real" else sv.STEWART_SIM_USD_PATH
    stage = Usd.Stage.Open(str(path))
    xc = UsdGeom.XformCache()
    top = stage.GetPrimAtPath(f"/stewart/{sv.TOP_BODY}")
    frame = stage.GetPrimAtPath(f"/stewart/{sv.APRILTAG_FRAME}")
    plate = stage.GetPrimAtPath(f"/stewart/{sv.TOP_BODY}/apriltag/plate")
    if not (top and frame and plate):
        return False, "apriltag prims missing"
    rel = xc.GetLocalToWorldTransform(frame) * xc.GetLocalToWorldTransform(top).GetInverse()
    pos = np.array(rel.ExtractTranslation())
    want = np.array(sv.APRILTAG_POS_TOP) + np.array((0.0, 0.0, at.APRILTAG_THICKNESS))
    collider = plate.HasAPI(UsdPhysics.CollisionAPI)
    ok = bool(np.abs(pos - want).max() < 1e-6) and collider
    return ok, f"apriltag_frame in top_plate {np.round(pos, 4).tolist()} (want {want.tolist()}), collider {collider}"


def main():
    import cv2

    if not at.APRILTAG:
        print("[check] assets/apriltag.py APRILTAG is False (the Isaac default): no tag to check. Set it True and run "
              "scripts/build_stewart_v2_usd.py first.")  # fmt: skip
        return
    results = []
    launch = LaunchCfg()
    with launch_simulation(cfg=launch, launcher_args=args_cli):
        launch.sim.device = args_cli.device or launch.sim.device
        sim = sim_utils.SimulationContext(launch.sim)
        scene = instantiate(launch.scene)
        sim.reset()
        for _ in range(30):  # settle and let the renderer catch up
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)
        detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), subpix_parameters()
        )
        k = np.array([[D456.fx, 0, D456.cx], [0, D456.fy, D456.cy], [0, 0, 1]])
        h = at.APRILTAG_SIZE / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
        for v in VERSIONS:
            ok, msg = check_frame(v)
            results.append((f"{v}:frame", ok, msg))
            img = scene[f"cam_{v}"].data.output["rgb"][0].cpu().numpy().astype(np.uint8)
            corners, ids, _ = detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
            found = [] if ids is None else ids.flatten().tolist()
            results.append((f"{v}:detect", found == [at.APRILTAG_ID], f"ids {found} (want [{at.APRILTAG_ID}])"))
            if found != [at.APRILTAG_ID]:
                continue
            c = corners[0].reshape(4, 2).astype(np.float64)
            _, _, tvec = cv2.solvePnP(obj, c, k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            dist = float(tvec[2, 0])
            center = c.mean(0)
            off = float(np.hypot(center[0] - D456.cx, center[1] - D456.cy))
            top_edge = c[1] - c[0]  # corner 0 -> 1 = the tag's top edge, left to right
            upright = top_edge[0] > 0 and abs(top_edge[1]) < 0.05 * abs(top_edge[0]) and c[3, 1] > c[0, 1]
            edge = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
            edge_ref = D456.fx * at.APRILTAG_SIZE / CAM_HEIGHT
            ok = abs(edge - edge_ref) < 2.0 and off < 3.0 and upright
            results.append((f"{v}:pose", ok,
                            f"edge {edge:.2f} px vs {edge_ref:.2f} px, distance {dist:.4f} m (camera {CAM_HEIGHT} m), "
                            f"center off {off:.2f} px, upright {upright}"))  # fmt: skip

        print("\n[check] ---- results ----")
        for n, passed, msg in results:
            print(f"[check] {'PASS' if passed else 'FAIL'} {n:12s} {msg}")
        print(f"[check] {sum(p for _, p, _ in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
