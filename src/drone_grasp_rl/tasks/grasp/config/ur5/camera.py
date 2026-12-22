# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wrist camera (D435i color) of the UR5 for VLA demonstrations: the only camera of the data set.

Values copied from the data collection repo (``isaacsim/config/wrist_camera.yaml``, real ``camera_info`` of the D435i
serial 843112074130, 640x480). The camera prim sits below ``wrist_camera_color_optical_frame`` of the robot USD (ROS
optical convention: +z forward, +y down). No third-view camera: on the Stewart platform (and the earlier Husky) there
is no place for one, so all recordings use the wrist camera alone.

Intrinsics to USD as in the data collection repo: pixel size = horizontal aperture / width, focal length = fx x pixel
size, aperture offsets = (-(cx + 0.5 - width/2), cy + 0.5 - height/2) x pixel size (horizontal sign reversed, 0.5 =
pixel-center convention, checked there with markers). USD has one focal length, so fy is approximated by fx (0.07 %).
Isaac Lab's ``PinholeCameraCfg.from_intrinsic_matrix`` drops the offsets (cx is 12 px off center here), so the
attributes are set directly.
"""

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg

from ...mdp.frames import base_pos_w, base_quat_w
from ...mdp.observations import _quat_from_rotvec, frame_pose_b

WRIST_CAMERA_WIDTH = 640
WRIST_CAMERA_HEIGHT = 480
WRIST_CAMERA_INTRINSICS = {
    "fx": 618.5508422851562,
    "fy": 618.956298828125,
    "cx": 332.2762756347656,
    "cy": 239.38070678710938,
}
"""Real D435i color ``camera_info`` (plumb_bob distortion, all coefficients 0)."""
WRIST_CAMERA_HORIZONTAL_APERTURE = 20.955
"""Sensor width in the USD camera units; only the ratios matter."""
WRIST_CAMERA_CLIPPING = (0.01, 10.0)
"""[m] The fingers are a few cm from the camera."""
WRIST_CAMERA_FRAME = (
    "Geometry/robot_mount/base_link/base_link_inertia/shoulder_link/upper_arm_link/forearm_link/wrist_1_link"
    "/wrist_2_link/wrist_3_link/flange/tool0/wrist_mount/wrist_camera_mount/wrist_camera_bottom_screw_frame"
    "/wrist_camera_link/wrist_camera_color_frame/wrist_camera_color_optical_frame"
)
"""Optical frame below the robot prim (fixed links of the URDF kept as Xforms)."""


def wrist_camera_spawn_cfg() -> PinholeCameraCfg:
    """USD camera attributes from the real intrinsics."""
    w, h, k = WRIST_CAMERA_WIDTH, WRIST_CAMERA_HEIGHT, WRIST_CAMERA_INTRINSICS
    pixel = WRIST_CAMERA_HORIZONTAL_APERTURE / w
    return PinholeCameraCfg(
        focal_length=k["fx"] * pixel,
        horizontal_aperture=WRIST_CAMERA_HORIZONTAL_APERTURE,
        vertical_aperture=h * pixel,
        horizontal_aperture_offset=-(k["cx"] + 0.5 - w / 2) * pixel,
        vertical_aperture_offset=(k["cy"] + 0.5 - h / 2) * pixel,
        clipping_range=WRIST_CAMERA_CLIPPING,
    )


def wrist_camera_cfg(data_types: list[str] | None = None) -> CameraCfg:
    """Wrist camera sensor, rendered once per policy step (the scene's render interval)."""
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + WRIST_CAMERA_FRAME + "/wrist_cam",
        offset=CameraCfg.OffsetCfg(convention="ros"),  # the parent frame is the ROS optical frame
        spawn=wrist_camera_spawn_cfg(),
        data_types=data_types or ["rgb"],
        width=WRIST_CAMERA_WIDTH,
        height=WRIST_CAMERA_HEIGHT,
    )


# --- depth (D435i depth stream aligned to the color image) ---
# The real recordings had depth off (launch/cameras.launch.py: color only). To record it on the robot, enable the depth
# stream at 640x480 and align it to color (aligned_depth_to_color), so it matches the simulated depth pixel for pixel.
# The simulated depth is the camera's ``distance_to_image_plane`` (z in the optical frame, like RealSense depth), made
# real-like by :func:`realsense_depth_mm`.

DEPTH_BASELINE = 0.050
"""[m] D435i stereo baseline."""
DEPTH_FOCAL_PX = 337.0
"""Focal length of the 640x480 depth stream [px]: 87 deg horizontal field of view."""
DEPTH_MIN = 0.14
"""[m] Closest measurable depth at 640x480: focal x baseline / 126 disparities (= 0.134 m), rounded up. Closer pixels
read 0, as on the real camera; at the grasp the drone is about 0.11 m from the camera, so its depth is missing there."""
DEPTH_MAX = 10.0
"""[m] Farther pixels (and pixels that hit nothing) read 0."""
DEPTH_SUBPIXEL = 0.08
"""RMS disparity error [px]: depth noise std = subpixel x z^2 / (focal x baseline) (4.7 mm at 1 m)."""
DEPTH_EDGE_JUMP = 0.05
"""Pixels next to a depth jump larger than this fraction of their depth read 0 (stereo misses at object edges)."""


def realsense_depth_mm(depth_m, generator=None):
    """Real-like D435i depth from simulated depth [m] (N, H, W) or (N, H, W, 1) -> millimeters (N, H, W), int32.

    Out of range (closer than :data:`DEPTH_MIN`, farther than :data:`DEPTH_MAX`, no hit) and edge pixels read 0, the
    rest gets depth-dependent noise and 1 mm steps, like the camera's ``Z16`` format (save as uint16).
    """
    z = depth_m.squeeze(-1) if depth_m.dim() == 4 else depth_m
    z = torch.nan_to_num(z.float(), nan=0.0, posinf=0.0, neginf=0.0)
    valid = (z >= DEPTH_MIN) & (z <= DEPTH_MAX)
    # edges: a neighbor (4-connected) differs by more than the jump fraction
    pad = torch.nn.functional.pad(z.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
    jump = torch.zeros_like(z, dtype=torch.bool)
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
        nb = pad[:, dy : dy + z.shape[1], dx : dx + z.shape[2]]
        jump |= (nb - z).abs() > DEPTH_EDGE_JUMP * z
    valid &= ~jump
    sigma = DEPTH_SUBPIXEL * z * z / (DEPTH_FOCAL_PX * DEPTH_BASELINE)
    noisy = z + sigma * torch.randn(z.shape, device=z.device, generator=generator)
    mm = torch.where(valid, (noisy * 1000.0).round(), torch.zeros_like(z)).clamp(0, 65535)
    return mm.to(torch.int32)


# --- camera pose without rendering ---

MARKER_OFFSET = (0.0, 0.0, -0.045)
"""Candidate marker position in the drone body frame [m]: center of the underside (body bottom at about -0.050 m)."""


class WristCameraModel:
    """Pose of the wrist camera from the gripper base body and a fixed offset read from the robot USD (no rendering).

    The optical frame (ROS: +z forward, +y down) and the gripper base are rigidly linked; their relative transform is
    taken once from environment 0's USD prims.
    """

    def __init__(self, env):
        from pxr import UsdGeom

        import isaaclab.sim as sim_utils

        from drone_grasp_rl.assets.robots import BODY_PRIM_PATHS, TCP_BODY_NAME

        self.env, self.k = env, WRIST_CAMERA_INTRINSICS
        stage = sim_utils.get_current_stage()
        root = "/World/envs/env_0/Robot/"
        cache = UsdGeom.XformCache()
        m_body = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root + BODY_PRIM_PATHS[TCP_BODY_NAME]))
        m_opt = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root + WRIST_CAMERA_FRAME))
        rel = torch.tensor([list(row) for row in (m_opt * m_body.GetInverse())], dtype=torch.float32)
        rel[:3, :3] /= rel[:3, :3].norm(dim=1, keepdim=True)  # drop the scale (USD row-vector matrices)
        self.p_rel = rel[3, :3].to(env.device)  # optical origin in the body frame
        self.r_rel = rel[:3, :3].T.contiguous().to(env.device)  # columns: optical axes in the body frame
        robot = env.scene["robot"]
        self.robot, self.body = robot, robot.body_names.index(TCP_BODY_NAME)

    def pose(self):
        """Camera position (N, 3) and rotation (N, 3, 3), columns = optical axes (x right, y down, z forward)."""
        import isaaclab.utils.math as math_utils

        pose = self.robot.data.body_link_pose_w.torch[:, self.body]
        r_body = math_utils.matrix_from_quat(pose[:, 3:7])
        return pose[:, :3] + (r_body @ self.p_rel), r_body @ self.r_rel

    def project(self, points_w):
        """Pixel (u, v), depth z and angle off the optical axis [deg] of world points, shape (N, 4)."""
        pos, rot = self.pose()
        p = torch.einsum("nji,nj->ni", rot, points_w - pos)
        u = self.k["fx"] * p[:, 0] / p[:, 2] + self.k["cx"]
        v = self.k["fy"] * p[:, 1] / p[:, 2] + self.k["cy"]
        off = torch.rad2deg(torch.atan2(p[:, :2].norm(dim=-1), p[:, 2]))
        return torch.stack([u, v, p[:, 2], off], dim=-1)

    def tcp_pixel(self):
        from drone_grasp_rl.tasks.grasp.mdp import frame_pose_w

        uv = self.project(frame_pose_w(self.env, "tcp")[0])[0]
        return f"({uv[0]:.1f}, {uv[1]:.1f})"

    def in_image(self, proj):
        w, h = WRIST_CAMERA_WIDTH, WRIST_CAMERA_HEIGHT
        u, v, z = proj[:, 0], proj[:, 1], proj[:, 2]
        return (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    def view(self, dist):
        """Rows (distance [m], center in image, marker in image, center angle [deg], marker angle [deg])."""
        import isaaclab.utils.math as math_utils

        drone = self.env.scene["drone"].data
        center = drone.root_pos_w.torch
        marker = center + math_utils.quat_apply(
            drone.root_quat_w.torch, torch.tensor(MARKER_OFFSET, device=center.device).expand_as(center)
        )
        pc, pm = self.project(center), self.project(marker)
        return torch.stack([dist, self.in_image(pc).float(), self.in_image(pm).float(), pc[:, 3], pm[:, 3]], -1)

    def yaw_error(self):
        """Angle between the gripper's closing axis (TCP y) and the drone's y axis, either sign [deg], shape (N,)."""
        import isaaclab.utils.math as math_utils

        from drone_grasp_rl.tasks.grasp.mdp import frame_pose_w

        _, tcp_q = frame_pose_w(self.env, "tcp")
        y_tcp = math_utils.matrix_from_quat(tcp_q)[..., 1]
        y_drone = math_utils.matrix_from_quat(self.env.scene["drone"].data.root_quat_w.torch)[..., 1]
        return torch.rad2deg(torch.acos((y_tcp * y_drone).sum(-1).abs().clamp(max=1.0)))


# --- ArUco marker observation (step 2 of the real-deployment plan) ---

MARKER_LAYOUT = ((0.040, -0.002, 0.0), (0.020, 0.035, 0.0))
"""Markers on the drone underside: (black square side [m], x [m], y [m]) in the drone body frame, at
:data:`MARKER_Z`, facing down. ``scripts/study_aruco.py`` (teacher, 48 episodes, rendered wrist images, OpenCV): a
40 mm marker at the center for the far approach and a 20 mm one on the camera side (+x) for the last centimeters
found at least one marker in 95 % of the steps beyond 30 cm and 100 % from 30 cm to the end of the hold; the center
marker alone in 0 % within the last 5 cm (out of the view of the camera beside the gripper)."""
MARKER_Z = -0.0315
"""Marker plane in the drone body frame [m], just below the lowest flat part of the underside."""
MARKER_POS_ERR = 0.0027
"""Position error of one marker's pose: norm ~= MARKER_POS_ERR * distance^2 / side (median; fits all study points,
0.9 mm at 0.08 m to 22 mm at 0.41 m for 20 mm, 3 to 12 mm for 40 mm)."""
MARKER_NORMAL_ERR_DEG = {
    0.020: ((0.08, 0.7), (0.17, 2.2), (0.29, 7.5), (0.45, 8.0)),
    0.040: ((0.2, 0.8), (0.3, 1.6), (0.45, 1.8)),
}
"""Median error of the marker normal [deg] at camera distance [m] per marker side (study, linear in between)."""
MARKER_MISS_IN_VIEW = 0.03
"""Probability that a marker fully in the image is not detected in a frame (study: 0-3.5 %)."""


def _interp(table, d):
    """Piecewise-linear lookup of ``table`` ((x, y), ...) at ``d``, clamped at the ends."""
    xs = torch.tensor([t[0] for t in table], device=d.device)
    ys = torch.tensor([t[1] for t in table], device=d.device)
    d = d.clamp(float(xs[0]), float(xs[-1]))
    idx = torch.searchsorted(xs, d.contiguous()).clamp(1, len(xs) - 1)
    x0, x1, y0, y1 = xs[idx - 1], xs[idx], ys[idx - 1], ys[idx]
    return y0 + (y1 - y0) * (d - x0) / (x1 - x0)


MARKER_MAX_VIEW_ANGLE_DEG = 75.0
"""Largest angle between the marker normal and the line to the camera at which ArUco still detects it (assumed)."""
FINGER_OCCLUSION_MARGIN = 0.002
"""[m] The finger links' boxes are inflated by this for the line-of-sight test."""


class MarkerVisibility:
    """Which ArUco markers (:data:`MARKER_LAYOUT`) the wrist camera can see, without rendering: all four corners in
    the image in front of the camera, the marker facing the camera within :data:`MARKER_MAX_VIEW_ANGLE_DEG` (markers
    face down, -z of the drone), and, with ``occlusion``, no gripper finger link on the line from the camera to any
    corner (each finger link is its geometry's box in the link frame, read once from environment 0's USD).
    Propellers and the drone's own arms are not checked (the markers are at the center of the underside)."""

    def __init__(self, env, occlusion: bool = True):
        dev = env.device
        self.env, self.cam = env, WristCameraModel(env)
        self.sides = torch.tensor([m[0] for m in MARKER_LAYOUT], device=dev)
        self.centers = torch.tensor([[m[1], m[2], MARKER_Z] for m in MARKER_LAYOUT], device=dev)
        half = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]], device=dev, dtype=torch.float32) * 0.5
        corners = self.centers[:, None, :2] + half * self.sides[:, None, None]
        self.corners = torch.cat([corners, torch.full_like(corners[..., :1], MARKER_Z)], -1)  # (M, 4, 3)
        self.cos_max = math.cos(math.radians(MARKER_MAX_VIEW_ANGLE_DEG))
        self.occlusion = occlusion
        if occlusion:
            self._finger_geometry(env)

    def _finger_geometry(self, env):
        """Per finger link: the box of its visual meshes (prefilter) and their triangles, in the link frame."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        import isaaclab.sim as sim_utils

        from drone_grasp_rl.assets.robots import BODY_PRIM_PATHS, FINGER_BODY_NAMES

        stage = sim_utils.get_current_stage()
        robot = env.scene["robot"]
        xc = UsdGeom.XformCache()
        lo, hi, ids, tris = [], [], [], []
        for name in FINGER_BODY_NAMES:
            body = stage.GetPrimAtPath("/World/envs/env_0/Robot/" + BODY_PRIM_PATHS[name])
            to_body = xc.GetLocalToWorldTransform(body).GetInverse()
            rng, faces = Gf.Range3d(), []
            it = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
            for prim in it:
                if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):  # the next finger link: its own entry
                    it.PruneChildren()
                    continue
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                if UsdGeom.Imageable(prim).ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                    continue  # collision meshes are "guide"; the camera sees the visual ones
                mesh = UsdGeom.Mesh(prim)
                m = xc.GetLocalToWorldTransform(prim) * to_body
                pts = [m.Transform(Gf.Vec3d(*pt)) for pt in mesh.GetPointsAttr().Get()]
                idx = list(mesh.GetFaceVertexIndicesAttr().Get())
                k = 0
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = idx[k : k + count]
                    k += count
                    for j in range(1, count - 1):  # fan triangulation
                        faces.append([list(pts[face[0]]), list(pts[face[j]]), list(pts[face[j + 1]])])
                for pt in pts:
                    rng.UnionWith(pt)
            if not faces:
                continue
            lo.append(list(rng.GetMin()))
            hi.append(list(rng.GetMax()))
            ids.append(robot.body_names.index(name))
            tris.append(faces)
        tmax = max(len(t) for t in tris)
        tri = torch.zeros(len(tris), tmax, 3, 3)
        for f, faces in enumerate(tris):
            tri[f, : len(faces)] = torch.tensor(faces)
        self.tri = tri.to(env.device)  # (F, T, 3 vertices, 3); padding triangles are degenerate (never hit)
        dev = env.device
        self.box_lo = torch.tensor(lo, device=dev) - FINGER_OCCLUSION_MARGIN  # (F, 3) in the link frame
        self.box_hi = torch.tensor(hi, device=dev) + FINGER_OCCLUSION_MARGIN
        self.box_body = ids

    def compute(self, d_pos: torch.Tensor, r_d: torch.Tensor):
        """Visible (N, M) bool, corner points in the camera frame (N, M, 4, 3), pixel (u, v) (N, M, 4, 2) and the
        finger-occluded flag (N, M), for the drone at ``d_pos`` (N, 3) with rotation ``r_d`` (N, 3, 3)."""
        cam_pos, cam_rot = self.cam.pose()
        corners_w = d_pos[:, None, None] + torch.einsum("nij,mcj->nmci", r_d, self.corners)
        pc = torch.einsum("nji,nmcj->nmci", cam_rot, corners_w - cam_pos[:, None, None])
        k = self.cam.k
        u = k["fx"] * pc[..., 0] / pc[..., 2] + k["cx"]
        v = k["fy"] * pc[..., 1] / pc[..., 2] + k["cy"]
        in_view = (
            (pc[..., 2] > 0.02) & (u >= 0) & (u < WRIST_CAMERA_WIDTH) & (v >= 0) & (v < WRIST_CAMERA_HEIGHT)
        ).all(-1)
        centers_w = d_pos[:, None] + torch.einsum("nij,mj->nmi", r_d, self.centers)
        to_cam = cam_pos[:, None] - centers_w
        normal = -r_d[:, None, :, 2]  # markers face down (drone -z)
        facing = (to_cam * normal).sum(-1) > self.cos_max * to_cam.norm(dim=-1)
        occluded = torch.zeros_like(in_view)
        if self.occlusion:
            occluded = self._occluded(cam_pos, corners_w)
        return in_view & facing & ~occluded, pc, torch.stack([u, v], -1), occluded

    def _occluded(self, cam_pos: torch.Tensor, corners_w: torch.Tensor) -> torch.Tensor:
        """(N, M): a finger link's visual mesh lies on the line from the camera to any corner of the marker. Boxes
        first; the triangles only for the environments where a segment crosses a box."""
        import isaaclab.utils.math as math_utils

        n, m, c, _ = corners_w.shape
        pose = self.env.scene["robot"].data.body_link_pose_w.torch[:, self.box_body]  # (N, F, 7)
        box_hit = segment_hits_boxes(pose, self.box_lo, self.box_hi, cam_pos, corners_w, reduce=False)
        out = torch.zeros(n, m * c, dtype=torch.bool, device=cam_pos.device)
        envs = torch.nonzero(box_hit.flatten(1).any(-1)).flatten()
        if envs.numel() == 0:
            return out.view(n, m, c).any(-1)
        rot = math_utils.matrix_from_quat(pose[envs, :, 3:7])  # (E, F, 3, 3)
        a = torch.einsum("efji,efj->efi", rot, cam_pos[envs, None] - pose[envs, :, :3])  # (E, F, 3)
        ends = corners_w[envs].reshape(len(envs), 1, m * c, 3) - pose[envs, :, None, :3]
        b = torch.einsum("efji,efsj->efsi", rot, ends)  # (E, F, S, 3)
        hit = torch.zeros(len(envs), m * c, dtype=torch.bool, device=cam_pos.device)
        for f in range(self.tri.shape[0]):
            hit |= segment_hits_triangles(a[:, f], b[:, f], self.tri[f])
        out[envs] = hit
        return out.view(n, m, c).any(-1)


def segment_hits_triangles(start: torch.Tensor, ends: torch.Tensor, tri: torch.Tensor) -> torch.Tensor:
    """Whether the segments ``start`` (E, 3) -> ``ends`` (E, S, 3) cross any triangle of ``tri`` (T, 3, 3);
    (E, S) bool (Moller-Trumbore, segment parameter in (0, 1))."""
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]  # (T, 3)
    d = (ends - start[:, None])[:, None]  # (E, 1, S, 3)
    pvec = torch.linalg.cross(d, e2[None, :, None].expand_as(d.expand(-1, e2.shape[0], -1, -1)), dim=-1)
    det = (e1[None, :, None] * pvec).sum(-1)  # (E, T, S)
    ok = det.abs() > 1e-12
    inv = 1.0 / torch.where(ok, det, torch.ones_like(det))
    tvec = (start[:, None] - v0[None])[:, :, None]  # (E, T, 1, 3)
    u = (tvec * pvec).sum(-1) * inv
    qvec = torch.linalg.cross(tvec, e1[None, :, None].expand_as(tvec), dim=-1)  # (E, T, 1, 3)
    v = (d * qvec).sum(-1) * inv
    t = (e2[None, :, None] * qvec).sum(-1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t < 1 - 1e-4)
    return hit.any(dim=1)


def segment_hits_boxes(box_pose, box_lo, box_hi, start, ends, reduce: bool = True):
    """Whether the segments from ``start`` (N, 3) to any of the points ``ends`` (N, M, C, 3) pass through any of the
    boxes ``[box_lo, box_hi]`` (F, 3) given in the frames ``box_pose`` (N, F, 7: position, quaternion x, y, z, w);
    (N, M) bool, or (N, F, M, C) with ``reduce=False`` (slab test)."""
    import isaaclab.utils.math as math_utils

    rot = math_utils.matrix_from_quat(box_pose[..., 3:7])  # (N, F, 3, 3)
    a = torch.einsum("nfji,nfj->nfi", rot, start[:, None] - box_pose[..., :3])[:, :, None, None]
    b = torch.einsum("nfji,nfmcj->nfmci", rot, ends[:, None] - box_pose[..., None, None, :3])
    d = b - a
    d = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    lo, hi = box_lo[None, :, None, None], box_hi[None, :, None, None]
    t1, t2 = (lo - a) / d, (hi - a) / d
    t_in = torch.minimum(t1, t2).amax(-1)
    t_out = torch.maximum(t1, t2).amin(-1)
    hit = (t_out >= t_in.clamp(min=0.0)) & (t_in <= 1.0)  # (N, F, M, C)
    return hit.any(dim=1).any(dim=-1) if reduce else hit


class marker_drone_pose_b(ManagerTermBase):
    """Drone pose in the robot base frame as the wrist camera's ArUco detection reports it, shape (N, 8):
    x, y, z, qx, qy, qz, qw, age [s] of the reading (0 = fresh, clipped at ``max_age``).

    No rendering: each policy step, for each marker of :data:`MARKER_LAYOUT`, the camera model
    (:class:`WristCameraModel`) checks that all four corners are in the image in front of the camera; a visible
    marker is still missed with :data:`MARKER_MISS_IN_VIEW`. Of the detected markers the one with the smallest
    expected error (largest side / distance^2) gives the drone pose, with position noise
    ``MARKER_POS_ERR * d^2 / side`` (median of the norm; per axis std = median / 1.54) and rotation noise from
    :data:`MARKER_NORMAL_ERR_DEG` (per axis std = median / 1.18). Then, as in the mocap model: latency (``latency``
    plus the frame age, uniform within one camera period) and a constant hand-eye calibration bias per episode.
    With no marker detected the last reading is repeated and its age grows, as a
    robot-side estimator would hold it.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.vis = MarkerVisibility(env, occlusion=cfg.params.get("occlusion", True))
        self.cam, self.sides = self.vis.cam, self.vis.sides
        self._blackout = torch.zeros(n, device=dev)
        self.occluded_rate = torch.zeros((), device=dev)
        self._pos_bias = torch.zeros(n, 3, device=dev)
        self._rot_bias = torch.zeros(n, 4, device=dev)
        self._rot_bias[:, 3] = 1.0
        self._last = torch.zeros(n, 7, device=dev)
        self._age = torch.zeros(n, device=dev)
        self._valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.visible_rate = torch.zeros((), device=dev)
        # drone velocity estimate from the fresh readings (world frame), for the arm action's relative-speed
        # slowdown on the deployable student (``drone_velocity="marker"``)
        self.drone_vel_w_est = torch.zeros(n, 3, device=dev)
        self._prev_w = torch.zeros(n, 3, device=dev)
        self._since_prev = torch.zeros(n, device=dev)
        self._prev_ok = torch.zeros(n, dtype=torch.bool, device=dev)
        # constant-velocity Kalman filter per axis (world frame), shared 2x2 covariance per env
        self._kf_x = torch.zeros(n, 3, 2, device=dev)  # position, velocity
        self._kf_p = torch.zeros(n, 3, device=dev)  # covariance p00, p01, p11
        self._kf_ok = torch.zeros(n, dtype=torch.bool, device=dev)
        self._pos_std = torch.full((n,), 0.01, device=dev)
        # source="image": the grasp point from the wrist image (image_estimator.DroneImageEstimator) instead of markers
        self._source = cfg.params.get("source", "marker")
        self._est = None
        self._img_buf = torch.zeros(n, cfg.params.get("image_delay_steps", 1) + 1, 4, device=dev)
        env.__dict__["_drone_grasp_marker_term"] = self

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        num = self._pos_bias[ids].shape[0]
        pos_bias = self.cfg.params.get("pos_bias", 0.002)
        rot_bias = math.radians(self.cfg.params.get("rot_bias_deg", 0.5))
        self._pos_bias[ids] = math_utils.sample_uniform(-pos_bias, pos_bias, (num, 3), self.device)
        axis = torch.randn(num, 3, device=self.device)
        self._rot_bias[ids] = math_utils.quat_from_angle_axis(
            math_utils.sample_uniform(0.0, rot_bias, (num,), self.device), axis
        )
        self._valid[ids] = False
        self._age[ids] = 0.0
        self._blackout[ids] = 0.0
        self.drone_vel_w_est[ids] = 0.0
        self._prev_ok[ids] = False
        self._since_prev[ids] = 0.0
        self._kf_ok[ids] = False
        self._img_buf[ids] = 0.0

    def __call__(
        self,
        env,
        latency: float = 0.045,
        frame_period: float = 1.0 / 30.0,
        pos_bias: float = 0.002,
        rot_bias_deg: float = 0.5,
        max_age: float = 1.0,
        velocity_filter: str = "ema",
        occlusion: bool = True,
        blackout_rate: float = 0.0,
        blackout_duration: tuple[float, float] = (0.2, 1.0),
        source: str = "marker",
        model_path: str | None = None,
        image_delay_steps: int = 1,
        view_threshold: float = 0.5,
        max_std: float = 0.03,
    ) -> torch.Tensor:
        if source == "image":
            return self._image_reading(env, model_path, view_threshold, max_std, max_age, velocity_filter)
        drone = env.scene["drone"].data
        d_pos, d_quat = drone.root_pos_w.torch, drone.root_quat_w.torch
        r_d = math_utils.matrix_from_quat(d_quat)
        in_view, pc, _, occluded = self.vis.compute(d_pos, r_d)
        self.occluded_rate = occluded.any(-1).float().mean()
        detected = in_view & (torch.rand_like(in_view, dtype=torch.float32) >= MARKER_MISS_IN_VIEW)
        # long losses (training robustness): a blackout starts with ``blackout_rate`` per step and hides the markers
        # for ``blackout_duration`` [s]
        if blackout_rate > 0.0:
            start = (torch.rand_like(self._blackout) < blackout_rate) & (self._blackout <= 0.0)
            length = torch.empty_like(self._blackout).uniform_(*blackout_duration)
            self._blackout = torch.where(start, length, self._blackout - env.step_dt)
            detected = detected & (self._blackout <= 0.0)[:, None]
        dist = pc.mean(dim=2).norm(dim=-1)  # (N, M) camera to marker center
        quality = torch.where(detected, self.sides / dist.square(), torch.zeros_like(dist))
        best = quality.argmax(dim=-1)
        any_det = detected.any(dim=-1)
        side = self.sides[best]
        d = dist.gather(1, best[:, None]).squeeze(1)
        pos_std = MARKER_POS_ERR * d.square() / side / 1.54
        rot_med = torch.where(
            side < 0.03, _interp(MARKER_NORMAL_ERR_DEG[0.020], d), _interp(MARKER_NORMAL_ERR_DEG[0.040], d)
        )
        rot_std = torch.deg2rad(rot_med / 1.18)
        # true pose in the base frame, moved back by the latency
        pos, quat = frame_pose_b(env, "drone")
        base_quat = base_quat_w(env.scene["robot"])
        lin_vel = math_utils.quat_apply_inverse(base_quat, drone.root_lin_vel_w.torch)
        ang_vel = math_utils.quat_apply_inverse(base_quat, drone.root_ang_vel_w.torch)
        delay = latency + frame_period * torch.rand(pos.shape[0], 1, device=pos.device)
        pos = pos - lin_vel * delay
        quat = math_utils.quat_mul(_quat_from_rotvec(-ang_vel * delay), quat)
        pos = pos + self._pos_bias + pos_std[:, None] * torch.randn_like(pos)
        quat = math_utils.quat_mul(self._rot_bias, quat)
        quat = math_utils.quat_mul(_quat_from_rotvec(rot_std[:, None] * torch.randn_like(pos)), quat)
        reading = torch.cat([pos, math_utils.quat_unique(quat)], dim=-1)
        # first reading of an episode: take it even if not detected, so the hold has a start value (the real
        # robot starts with the drone in view; the age says how fresh it is)
        use = any_det | ~self._valid
        self._last = torch.where(use[:, None], reading, self._last)
        self._age = torch.where(any_det, torch.zeros_like(self._age), self._age + env.step_dt).clamp(max=max_age)
        self._valid |= True
        self.visible_rate = any_det.float().mean()
        self._pos_std = torch.where(any_det, pos_std, self._pos_std)
        if velocity_filter == "kalman":
            self._update_velocity_kalman(env, any_det)
        else:
            self._update_velocity(env, any_det)
        return torch.cat([self._last, self._age[:, None]], dim=-1)

    def _image_reading(self, env, model_path, view_threshold, max_std, max_age, velocity_filter) -> torch.Tensor:
        """``source="image"``: the grasp point from the wrist RGB-D image by the trained estimator, in the robot base
        frame through the camera pose (forward kinematics + hand-eye calibration on the real robot). A reading counts
        as fresh when the estimator sees the drone (view probability > ``view_threshold``) with a predicted std below
        ``max_std`` [m]; it is used ``image_delay_steps`` policy steps late (camera latency). ``_last`` then holds the
        grasp point itself (identity orientation)."""
        from .image_estimator import load_estimator

        if self._est is None:
            if model_path is None:
                raise ValueError("marker_drone_pose_b(source='image') needs model_path (the image estimator).")
            self._est = load_estimator(model_path, self.device)
        img = wrist_rgbd_image(env)
        level = _image_noise_level(env)
        if level > 0.0:
            n = img.shape[0]
            img = augment_rgbd(img, torch.ones(n, 4, device=self.device), torch.ones(n, 3, device=self.device), level)
        with torch.no_grad():
            pos_c, std, logit = self._est(img)
        cam_pos, cam_rot = self.cam.pose()  # arm forward kinematics + the fixed camera mount
        robot = env.scene["robot"]
        p_w = cam_pos + torch.einsum("nij,nj->ni", cam_rot, pos_c)
        p_b = math_utils.quat_apply_inverse(base_quat_w(robot), p_w - base_pos_w(robot))
        ok = (torch.sigmoid(logit) > view_threshold) & (std.norm(dim=-1) < max_std)
        self._img_buf = torch.roll(self._img_buf, 1, dims=1)
        self._img_buf[:, 0] = torch.cat([p_b, ok.float()[:, None]], dim=-1)
        delayed = self._img_buf[:, -1]
        std_now = std.mean(dim=-1)
        any_det = delayed[:, 3] > 0.5
        unit = torch.cat([torch.zeros_like(p_b), torch.ones_like(p_b[:, :1])], -1)
        # first reading of an episode: the current estimate (nothing delayed yet), so the hold has a start value
        first = torch.cat([p_b, unit], -1)
        reading = torch.cat([delayed[:, :3], unit], -1)
        self._last = torch.where(any_det[:, None], reading, torch.where(self._valid[:, None], self._last, first))
        self._age = torch.where(any_det, torch.zeros_like(self._age), self._age + env.step_dt).clamp(max=max_age)
        self._valid |= True
        self.visible_rate = any_det.float().mean()
        self._pos_std = torch.where(any_det, std_now, self._pos_std)
        if velocity_filter == "kalman":
            self._update_velocity_kalman(env, any_det)
        else:
            self._update_velocity(env, any_det)
        return torch.cat([self._last, self._age[:, None]], dim=-1)

    def grasp_distance(self, env, grasp_offset) -> torch.Tensor:
        """Distance from the TCP to the grasp point [m], (N, 1), from the last marker reading and the TCP by the arm's
        forward kinematics (both in the robot base frame): what the real robot can compute."""
        tcp_b = frame_pose_b(env, "tcp")[0]
        if self._source == "image":  # the reading is the grasp point itself
            return (tcp_b - self._last[:, :3]).norm(dim=-1, keepdim=True)
        offset = torch.tensor(grasp_offset, device=env.device).expand_as(tcp_b)
        grasp_b = self._last[:, :3] + math_utils.quat_apply(self._last[:, 3:7], offset)
        return (tcp_b - grasp_b).norm(dim=-1, keepdim=True)

    def _update_velocity_kalman(
        self,
        env,
        fresh: torch.Tensor,
        accel_std: float = 0.8,
        min_pos_std: float = 0.003,
        gate: float = 4.0,
        vel_tau: float = 1.0,
        max_speed: float = 0.6,
    ):
        """Constant-velocity Kalman filter on the drone position in the world (per axis, white acceleration
        ``accel_std`` [m/s^2]); measurement noise from the reading's expected error (distance and marker size).
        Predicts every policy step, updates on fresh readings; ``drone_vel_w_est`` is the filtered velocity.

        Written out per element (state: position and velocity per axis; covariance p00, p01, p11 per environment)
        on positions relative to the environment origin. With matrix products the training run broke it: the RL
        trainer allows TF32 matrix products (about 3 significant digits), and on world positions tens of meters
        from the origin (1024 environments on a grid) the predicted position was off by centimeters, so the
        velocity estimate came out at 0.14 m/s for a 0.05 m/s drone and a student distilled with this filter did
        not learn (training success 6 % vs 51 % with the EMA)."""
        robot = env.scene["robot"]
        z = base_pos_w(robot) - env.scene.env_origins + math_utils.quat_apply(base_quat_w(robot), self._last[:, :3])
        dt = env.step_dt
        # the velocity decays toward 0 with ``vel_tau`` (a hovering drone): without readings (marker hidden for a
        # while, e.g. right at the gripper) a stale velocity does not persist; capped at ``max_speed`` (drone following
        # limit 0.5 m/s). Without these the student failed to learn (the estimate jumped after long gaps).
        alpha = math.exp(-dt / vel_tau)
        a2 = accel_std**2
        pos, vel = self._kf_x[..., 0], self._kf_x[..., 1]  # (N, 3)
        p00, p01, p11 = self._kf_p[:, 0], self._kf_p[:, 1], self._kf_p[:, 2]  # (N,)
        # predict: x <- F x, P <- F P F^T + Q with F = [[1, dt], [0, alpha]]
        pos = pos + dt * vel
        vel = alpha * vel
        p00, p01, p11 = (
            p00 + 2.0 * dt * p01 + dt * dt * p11 + a2 * dt**4 / 4,
            alpha * (p01 + dt * p11) + a2 * dt**3 / 2,
            alpha * alpha * p11 + a2 * dt**2,
        )
        r = self._pos_std.clamp(min=min_pos_std) ** 2  # (N,)
        s = p00 + r
        k0, k1 = p00 / s, p01 / s
        innov = z - pos  # (N, 3)
        # a reading far off the prediction (marker switch, a jump after a gap) restarts the filter instead of
        # kicking the velocity
        outlier = (innov.norm(dim=-1) > gate * s.sqrt()) & fresh & self._kf_ok
        self.kf_restart = outlier
        self._kf_ok &= ~outlier
        upd = fresh & self._kf_ok
        pos = torch.where(upd[:, None], pos + k0[:, None] * innov, pos)
        vel = torch.where(upd[:, None], vel + k1[:, None] * innov, vel)
        p00, p01, p11 = (
            torch.where(upd, (1.0 - k0) * p00, p00),
            torch.where(upd, (1.0 - k0) * p01, p01),
            torch.where(upd, p11 - k1 * p01, p11),
        )
        # start on the first fresh reading; a restart keeps the last velocity estimate (an outlier is usually a
        # position jump, not a speed change)
        init = fresh & ~self._kf_ok
        pos = torch.where(init[:, None], z, pos)
        vel = torch.where(init[:, None], torch.where(outlier[:, None], self.drone_vel_w_est, torch.zeros_like(z)), vel)
        p00 = torch.where(init, r, p00)
        p01 = torch.where(init, torch.zeros_like(p01), p01)
        p11 = torch.where(init, torch.full_like(p11, 0.25), p11)
        self._kf_ok |= fresh
        speed = vel.norm(dim=-1, keepdim=True)
        vel = vel * (max_speed / speed.clamp(min=1e-6)).clamp(max=1.0)
        self._kf_x = torch.stack([pos, vel], dim=-1)
        self._kf_p = torch.stack([p00, p01, p11], dim=-1)
        self.drone_vel_w_est = torch.where(self._kf_ok[:, None], vel, torch.zeros_like(z))

    def _update_velocity(self, env, fresh: torch.Tensor, smoothing: float = 0.3):
        """Drone velocity in the world from successive fresh readings (base pose from the robot's own state, as the
        real robot knows it from its kinematics), low-pass filtered; held while no marker is seen."""
        robot = env.scene["robot"]
        pos_w = base_pos_w(robot) + math_utils.quat_apply(base_quat_w(robot), self._last[:, :3])
        self._since_prev += env.step_dt
        raw = (pos_w - self._prev_w) / self._since_prev.clamp(min=1e-3)[:, None]
        update = fresh & self._prev_ok
        filtered = smoothing * raw + (1.0 - smoothing) * self.drone_vel_w_est
        self.drone_vel_w_est = torch.where(update[:, None], filtered, self.drone_vel_w_est)
        self._prev_w = torch.where(fresh[:, None], pos_w, self._prev_w)
        self._since_prev = torch.where(fresh, torch.zeros_like(self._since_prev), self._since_prev)
        self._prev_ok |= fresh


# --- image student: the wrist camera image as a policy input ---
IMAGE_STUDENT_WIDTH = 128
IMAGE_STUDENT_HEIGHT = 96
"""Wrist image size for the image student [px]: the 640x480 D435i color view (same field of view) downsampled 5x."""
IMAGE_DEPTH_MAX = 2.0
"""[m] Depth range of the image student's depth channel (the drone is within ~0.6 m during the approach)."""


def wrist_rgbd_image(env, sensor_name: str = "wrist_cam") -> torch.Tensor:
    """Wrist camera RGB and depth as a (N, 4, H, W) image for a CNN: RGB in [0, 1], depth in [0, 1] over
    [``DEPTH_MIN``, ``IMAGE_DEPTH_MAX``] with 0 where the real camera reads nothing (closer than ``DEPTH_MIN`` or
    no return)."""
    out = env.scene[sensor_name].data.output
    rgb = out["rgb"]
    rgb = getattr(rgb, "torch", rgb)[..., :3].float() / 255.0  # (N, H, W, 3)
    depth = out["distance_to_image_plane"]
    depth = getattr(depth, "torch", depth)[..., :1].float()  # (N, H, W, 1)
    valid = torch.isfinite(depth) & (depth >= DEPTH_MIN) & (depth <= IMAGE_DEPTH_MAX)
    depth = torch.where(valid, depth / IMAGE_DEPTH_MAX, torch.zeros_like(depth))
    return torch.cat([rgb, depth], dim=-1).permute(0, 3, 1, 2).contiguous()


class marker_view(ManagerTermBase):
    """Teacher reward for keeping an ArUco marker in the wrist camera's view while approaching, shape (N,):
    ``visible_weight`` x (1 when a marker is visible (:class:`MarkerVisibility`: in the image, facing the camera, not
    hidden by a finger) with all corners at least ``edge_margin_px`` inside the 640x480 image, 0.5 when visible
    closer to the edge) - ``lost_weight`` while no marker has been visible for more than ``lost_time`` [s]. Only
    during the approach (judge phase APPROACH) and farther than ``min_distance`` [m] from the grasp point: in the last
    centimeters the fingers may hide the markers, and the student has its last reading then. The real robot reads
    the drone pose from this camera, so a teacher that keeps the markers in view gives the deployable student (and
    the VLA data) fewer gaps. Use with weight 1 (the weights are parameters, so the visibility is computed once)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.vis = MarkerVisibility(env)
        self._lost = torch.zeros(env.num_envs, device=env.device)
        self.visible_rate = torch.zeros((), device=env.device)

    def reset(self, env_ids=None):
        self._lost[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env,
        visible_weight: float = 0.25,
        lost_weight: float = 0.5,
        min_distance: float = 0.05,
        lost_time: float = 0.2,
        edge_margin_px: float = 20.0,
    ) -> torch.Tensor:
        from ...mdp.judge import APPROACH, get_judge
        from ...mdp.rewards import tcp_in_grasp_frame

        drone = env.scene["drone"].data
        r_d = math_utils.matrix_from_quat(drone.root_quat_w.torch)
        visible, _, uv, _ = self.vis.compute(drone.root_pos_w.torch, r_d)
        m = edge_margin_px
        inside = (
            (uv[..., 0] >= m)
            & (uv[..., 0] < WRIST_CAMERA_WIDTH - m)
            & (uv[..., 1] >= m)
            & (uv[..., 1] < WRIST_CAMERA_HEIGHT - m)
        ).all(-1)
        any_visible = visible.any(-1)
        self._lost = torch.where(any_visible, torch.zeros_like(self._lost), self._lost + env.step_dt)
        gate = (get_judge(env).phase == APPROACH) & (tcp_in_grasp_frame(env).norm(dim=-1) > min_distance)
        self.visible_rate = any_visible[gate].float().mean() if gate.any() else self.visible_rate
        score = torch.where((visible & inside).any(-1), 1.0, torch.where(any_visible, 0.5, 0.0))
        lost = (self._lost > lost_time).float()
        return (visible_weight * score - lost_weight * lost) * gate.float()


# --- image noise for the image student (ranges from ViserDex Table XV and the D435 depth model; to be replaced by
# measurements of the real D435i), scaled by the curriculum level in [0, 1] ---
IMAGE_NOISE = {
    "photometric_prob": 0.5,  # brightness, contrast, saturation, gamma: each x[1 - r, 1 + r], r = 0.5 * level
    "photometric_range": 0.5,
    "color_prob": 0.2,  # per-channel gain x[1 - 0.2 * level, 1 + 0.2 * level]
    "color_range": 0.2,
    "sensor_prob": 0.25,  # Gaussian pixel noise, std up to 0.03 * level
    "sensor_std": 0.03,
    "motion_prob": 0.5,  # rolling-shutter / motion blur along x or y, up to 3 px * level (640 px: 3-17 px)
    "motion_px": 3,
    "focus_prob": 0.3,  # Gaussian blur sigma up to 1 px * level
    "focus_sigma": 1.0,
    "cutout_prob": 0.2,  # one gray rectangle up to 25 % x 25 % of the image * level
    "cutout_frac": 0.25,
    "depth_hole": 0.1,  # fraction of 8x8 px blocks without depth * level
}


def _set_image_noise_level(env, level: float):
    env.__dict__["_drone_grasp_image_noise"] = float(level)


def _image_noise_level(env) -> float:
    return env.__dict__.get("_drone_grasp_image_noise", 0.0)


class wrist_rgbd_image_aug(ManagerTermBase):
    """:func:`wrist_rgbd_image` with camera noise for the image student, (N, 4, H, W). The strength is the curriculum
    level (:class:`ramp_image_noise`, 0 = clean). Per episode: brightness, contrast, saturation, gamma, channel gains.
    Per frame: Gaussian sensor noise, motion blur, focus blur, a cutout; depth: the D435 noise model
    (``DEPTH_SUBPIXEL`` z^2 / (focal x baseline)), missing blocks and missing pixels at depth edges."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self._photo = torch.ones(n, 4, device=dev)  # brightness, contrast, saturation, gamma
        self._gain = torch.ones(n, 3, device=dev)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        num = self._photo[ids].shape[0]
        level, c = _image_noise_level(self._env), IMAGE_NOISE
        r = c["photometric_range"] * level
        on = (torch.rand(num, 4, device=self.device) < c["photometric_prob"]).float()
        self._photo[ids] = 1.0 + on * torch.empty(num, 4, device=self.device).uniform_(-r, r)
        g = c["color_range"] * level
        on = (torch.rand(num, 1, device=self.device) < c["color_prob"]).float()
        self._gain[ids] = 1.0 + on * torch.empty(num, 3, device=self.device).uniform_(-g, g)

    def __call__(self, env, sensor_name: str = "wrist_cam") -> torch.Tensor:
        img = wrist_rgbd_image(env, sensor_name)
        level = _image_noise_level(env)
        if level <= 0.0:
            return img
        return augment_rgbd(img, self._photo, self._gain, level)


def augment_rgbd(img: torch.Tensor, photo: torch.Tensor, gain: torch.Tensor, level: float) -> torch.Tensor:
    """Camera noise on an (N, 4, H, W) RGB-D image (see :class:`wrist_rgbd_image_aug`). Depth noise per pixel at the
    native stream's scale (std 1 cm at 1.5 m, 0.8 mm at 0.4 m), edges taken from the clean depth."""
    import torch.nn.functional as F  # noqa: N812

    c = IMAGE_NOISE
    n, _, h, w = img.shape
    dev = img.device
    rgb, depth = img[:, :3], img[:, 3:4]
    b, ct, sat, gam = (photo[:, i].view(n, 1, 1, 1) for i in range(4))
    rgb = rgb * b
    mean = rgb.mean(dim=(1, 2, 3), keepdim=True)
    rgb = (rgb - mean) * ct + mean
    gray = rgb.mean(dim=1, keepdim=True)
    rgb = gray + (rgb - gray) * sat
    rgb = rgb.clamp(0.0, 1.0) ** gam
    rgb = rgb * gain.view(n, 3, 1, 1)

    def pick(p):
        return torch.rand(n, 1, 1, 1, device=dev) < p

    # motion blur: average of the image shifted 0..L px along x or y
    length = max(1, round(c["motion_px"] * level))
    variants = [rgb]
    for dim in (3, 2):
        acc = rgb.clone()
        for k in range(1, length + 1):
            acc = acc + torch.roll(rgb, shifts=k, dims=dim)
        variants.append(acc / (length + 1))
    choice = torch.randint(0, 3, (n,), device=dev) * pick(c["motion_prob"]).view(n).long()
    rgb = torch.stack(variants)[choice, torch.arange(n, device=dev)]
    # focus blur
    sigma = c["focus_sigma"] * level
    if sigma > 0.05:
        x = torch.arange(-2, 3, device=dev, dtype=rgb.dtype)
        k1 = torch.exp(-(x**2) / (2 * sigma**2))
        k1 = k1 / k1.sum()
        k2 = (k1[:, None] * k1[None, :]).expand(3, 1, 5, 5)
        blurred = F.conv2d(F.pad(rgb, (2, 2, 2, 2), mode="replicate"), k2, groups=3)
        rgb = torch.where(pick(c["focus_prob"]), blurred, rgb)
    # sensor noise
    std = torch.rand(n, 1, 1, 1, device=dev) * c["sensor_std"] * level * pick(c["sensor_prob"]).float()
    rgb = rgb + std * torch.randn_like(rgb)
    # cutout
    frac = c["cutout_frac"] * level
    if frac > 0.0:
        cw = (torch.rand(n, device=dev) * frac * w).long().view(n, 1, 1)
        chh = (torch.rand(n, device=dev) * frac * h).long().view(n, 1, 1)
        x0 = (torch.rand(n, device=dev) * w).long().view(n, 1, 1)
        y0 = (torch.rand(n, device=dev) * h).long().view(n, 1, 1)
        yy = torch.arange(h, device=dev).view(1, h, 1)
        xx = torch.arange(w, device=dev).view(1, 1, w)
        box = (xx >= x0) & (xx < x0 + cw) & (yy >= y0) & (yy < y0 + chh)
        box = box[:, None] & pick(c["cutout_prob"])
        rgb = torch.where(box, torch.rand(n, 1, 1, 1, device=dev), rgb)
    rgb = rgb.clamp(0.0, 1.0)
    # depth: D435 stereo noise (focal scaled to this width), missing blocks, missing pixels at depth edges
    z = depth * IMAGE_DEPTH_MAX
    valid = z > 0
    # edges from the clean depth (geometry), then the stereo noise at the native 640 px stream's focal length
    pad = F.pad(z, (1, 1, 1, 1), mode="replicate")
    jump = torch.maximum(
        (pad[..., 1:-1, 2:] - pad[..., 1:-1, :-2]).abs(), (pad[..., 2:, 1:-1] - pad[..., :-2, 1:-1]).abs()
    )
    edge = jump > DEPTH_EDGE_JUMP * z.clamp(min=1e-3)
    z = z + level * DEPTH_SUBPIXEL * z.square() / (DEPTH_FOCAL_PX * DEPTH_BASELINE) * torch.randn_like(z)
    holes = torch.rand(n, 1, (h + 7) // 8, (w + 7) // 8, device=dev) < c["depth_hole"] * level
    holes = F.interpolate(holes.float(), size=(h, w), mode="nearest") > 0.5
    ok = valid & ~holes & ~edge & (z >= DEPTH_MIN) & (z <= IMAGE_DEPTH_MAX)
    depth = torch.where(ok, z / IMAGE_DEPTH_MAX, torch.zeros_like(z))
    return torch.cat([rgb, depth], dim=1)


class ramp_image_noise(ManagerTermBase):
    """Curriculum: raise the image noise level from ``initial`` to ``final`` while the training success rate (judge
    HELD at reset, EMA) stays at least ``min_success``, like ``mdp.ramp_base_motion``."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._success = 0.0
        self._level = cfg.params.get("initial", 0.0)
        _set_image_noise_level(env, self._level)

    def __call__(
        self,
        env,
        env_ids,
        initial: float = 0.0,
        final: float = 1.0,
        resets_to_full: float = 60000.0,
        min_success: float = 0.8,
    ):
        from ...mdp.judge import HELD, get_judge

        phase = get_judge(env).phase[env_ids]
        if phase.numel() > 0:
            held = (phase == HELD).float().mean().item()
            self._success = 0.95 * self._success + 0.05 * held
            if self._success >= min_success:
                self._level = min(final, self._level + (final - initial) * phase.numel() / resets_to_full)
        _set_image_noise_level(env, self._level)
        return self._level
