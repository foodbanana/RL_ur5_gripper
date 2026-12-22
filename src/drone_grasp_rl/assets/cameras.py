# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wrist cameras of v2: Intel RealSense D456 (default) and D435i, both mountable on the v2 wrist mount
(``cad/wrist_mount_v2``) by their two rear screws.

Per camera: the color stream (USD pinhole camera from the intrinsics), the depth model (real-like depth from the
simulated z-depth), the body (USD from ``scripts/build_camera_usd.py``) and the mechanical values the mount needs.
Sources:

- D400 datasheet: RealSense D400 Series Product Family Datasheet, Rev 023 (Mar 2026), doc. 337029-017:
  Table 3-49 (baselines), 3-52 / 3-53 (housing sizes), section 3.8.1 (weights), Table 4-12 (Min-Z), Fig. 10-9 (D435),
  Fig. 10-12 / 10-15 (D455 / D456: the same drawing MD0645501, so the same housing and screw pattern)
- realsense2_description 4.58.4 (Apache-2.0, ``assets/data/source/realsense``): meshes, lens and frame offsets
- intrinsics: factory calibration of one physical unit per model, named by :attr:`RealSenseSpec.serial`. Units of
  the same model differ by a few px (cx, cy) and a few tenths of a mm (baseline): when the wrist camera is swapped,
  read the new unit with ``scripts/read_realsense_calibration.py`` and replace ``serial`` and the values together

Frames of the camera USD (root = ``rear_mount``): origin at the middle of the two rear screw holes on the back face,
axes as ROS ``camera_link`` (+x out of the lenses, +y left, +z up). Children: ``color_optical_frame`` and
``depth_optical_frame`` (ROS optical: +z forward, +y down), ``bottom_screw_frame`` (1/4-20) and the screw holes.
"""

import math
from dataclasses import dataclass

import torch

from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg

from . import DRONE_GRASP_RL_ASSETS_DIR

REALSENSE_SOURCE_DIR = DRONE_GRASP_RL_ASSETS_DIR / "source" / "realsense"
CAMERAS_DIR = DRONE_GRASP_RL_ASSETS_DIR / "cameras"


@dataclass(frozen=True)
class DepthModel:
    """Stereo depth of a RealSense at one resolution (see :func:`realsense_depth_mm`)."""

    baseline: float
    """[m] stereo baseline (datasheet Table 3-49)."""
    focal_px: float
    """[px] depth focal length at the stream resolution (640x480 depth ``camera_info``; the 4:3 modes crop the sides of
    the sensor, so this is larger than 320 / tan(HFOV / 2))."""
    cx_px: float
    """[px] depth principal point x at the stream resolution."""
    color_offset: float
    """[m] color optical center from the left imager (depth origin) along the depth optical +x (right). With
    ``baseline`` it gives the parts of the color image that one of the two imagers does not see (no depth there)."""
    min_z: float
    """[m] closer pixels read 0 (at 640x480: focal baseline / 126 disparities)."""
    max_z: float = 10.0
    """[m] farther pixels and misses read 0."""
    subpixel: float = 0.08
    """RMS disparity error [px]: depth noise std = subpixel z^2 / (focal baseline)."""
    edge_jump: float = 0.05
    """Pixels next to a depth jump larger than this fraction of their depth read 0 (stereo misses at edges)."""


@dataclass(frozen=True)
class ColorModel:
    """Measured color image imperfections of one unit (``scripts/measure_realsense_color.py``), the lower bound for the
    image augmentation of the student (the training ranges are wider). Values in DN of 8-bit images (0..255)."""

    pixel_noise_dn: tuple[float, float, float]
    """Per-pixel temporal noise std (R, G, B) after removing whole-frame brightness changes; nearly independent of the
    brightness (on-camera processing), a little larger in the darkest and near-clipped pixels."""
    frame_brightness_jitter: float
    """Frame-to-frame std of the whole-image brightness, relative (auto exposure / light flicker)."""
    blur_sigma_px: tuple[tuple[float, float], ...]
    """(distance [m], Gaussian sigma [px] equivalent to the measured edge width: 10-90 % rise / 2.563) of the
    fixed-focus lens, sharpest far away (focus beyond 1 m)."""
    conditions: str
    """Where and how it was measured."""


@dataclass(frozen=True)
class RealSenseSpec:
    name: str
    xacro_prefix: str
    """Property prefix in the realsense2_description xacro (``d435`` / ``d455``)."""
    mesh: str
    """Body mesh in ``assets/data/source/realsense/meshes``."""
    width: int
    height: int
    fps: float
    fx: float
    fy: float
    cx: float
    cy: float
    """Color intrinsics [px] at ``width`` x ``height`` of the unit :attr:`serial`."""
    serial: str
    """Serial number of the physical camera the intrinsics and depth model were read from."""
    calibration: str
    """How and when the intrinsics were read (tool, date)."""
    depth: DepthModel
    mass: float
    """[kg] datasheet 3.8.1, Tables 3-52 (D43x) / 3-53 (D455, D455f, D456): +-10 %, without the 2.3 g USB cap."""
    rear_thread: str
    rear_pitch: float
    """[m] distance between the two rear screw holes (symmetric about the housing center, at mid-height)."""
    rear_max_insertion: float
    """[m] maximum screw insertion depth into the rear holes."""
    clipping: tuple[float, float] = (0.01, 10.0)
    """[m] near / far plane: the fingers are a few cm from the camera."""
    horizontal_aperture: float = 20.955
    """Sensor width in USD camera units; only the ratios matter."""
    color: ColorModel | None = None
    """Measured color noise and blur of the unit :attr:`serial` (None: not measured)."""

    @property
    def usd_path(self):
        return CAMERAS_DIR / self.name / f"{self.name}.usdc"


D456 = RealSenseSpec(
    name="d456",
    xacro_prefix="d455",  # the D456 has the D455 housing and optics (datasheet Fig. 10-12 = 10-15)
    mesh="d455.stl",
    width=640,
    height=480,
    fps=30.0,
    # wrist D456 (fw 5.17.3.10, also the third-view camera of data_collection_ur5_gripper); its color distortion
    # (inverse Brown-Conrady, k1 -0.056, about 5 px at the corners) is not modeled
    fx=386.4129,
    fy=386.0544,
    cx=325.2080,
    cy=242.7554,
    serial="252122301126",
    calibration="factory calibration, scripts/read_realsense_calibration.py (pyrealsense2 2.59.2), 2026-12-22",
    # depth: 640x480 depth fx = fy, cx, IR1 -> IR2 baseline and depth -> color offset of the same unit. Measured on a
    # flat floor (scripts/measure_realsense_depth_noise.py, 2026-12-22, hand-held, 0.26-1.22 m): no depth at 0.26 m,
    # 92 % at 0.30 m (theory 389.3 x 0.0948 / 126 = 0.293 m; datasheet Min-Z 0.32 m); subpixel 0.14-0.17 px on white
    # paper, 0.04-0.06 px on carpet (spatial RMS 1.2 mm at 0.5 m, 3.9 mm at 1.0 m); bias -0.1 .. -0.4 % (not modeled)
    depth=DepthModel(
        baseline=0.09476, focal_px=389.316, cx_px=318.043, color_offset=0.059008, min_z=0.29, subpixel=0.10
    ),
    mass=0.116,
    rear_thread="M4",
    rear_pitch=0.095,
    rear_max_insertion=0.004,
    clipping=(0.01, 20.0),
    color=ColorModel(
        pixel_noise_dn=(1.51, 1.22, 1.52),
        frame_brightness_jitter=0.028,
        blur_sigma_px=(
            (0.084, 1.52),
            (0.111, 1.05),
            (0.134, 0.87),
            (0.185, 0.66),
            (0.214, 0.63),
            (0.233, 0.59),
            (0.271, 0.58),
            (0.48, 0.49),
            (0.98, 0.47),
        ),
        conditions="lab ceiling light, auto exposure and white balance (exposure option 166, gain 64), 2026-12-22; "
        "noise with the camera fixed at 0.5 m, blur hand-held against ArUco markers of 40 mm (< 0.2 m) and 150 mm "
        "(both 0.18 m: 1.67 / 1.71 px edge width)",
    ),
)
"""Intel RealSense D456 (IP65 D455): 124 x 29 x 26 mm, color lens 11.5 mm right of center (seen from behind: left),
Min-Z 0.32 m at 640x480 (0.52 m at 1280x720), so the gripper and a drone at the grasp have no depth."""

D435I = RealSenseSpec(
    name="d435i",
    xacro_prefix="d435",
    mesh="d435.dae",
    width=640,
    height=480,
    fps=30.0,
    # real camera_info of the v1 wrist D435i (plumb_bob, all distortion coefficients 0)
    fx=618.5508422851562,
    fy=618.956298828125,
    cx=332.2762756347656,
    cy=239.38070678710938,
    serial="843112074130",
    calibration="ROS camera_info of the v1 wrist camera (realsense2_camera)",
    # depth not measured: focal 87 deg HFOV over 640 px as in v1 (the 4:3 mode likely gives ~380 px), cx at the image
    # center, color 15 mm left of the left imager (realsense2_description d435_cam_depth_to_color_offset), Min-Z from
    # the datasheet, subpixel as in v1
    depth=DepthModel(baseline=0.050, focal_px=337.0, cx_px=320.0, color_offset=-0.015, min_z=0.175),
    mass=0.075,
    rear_thread="M3",
    rear_pitch=0.045,
    rear_max_insertion=0.003,
)
"""Intel RealSense D435i (v1 wrist camera): 90 x 25 x 25 mm, color lens 32.5 mm left of center (seen from behind:
right). v1 used Min-Z 0.14 m (126 disparities); the datasheet gives 0.175 m at 640x480."""

CAMERAS = {"d456": D456, "d435i": D435I}
WRIST_CAMERA_DEFAULT = "d456"


def pinhole_spawn_cfg(spec: RealSenseSpec) -> PinholeCameraCfg:
    """USD camera attributes from the intrinsics, as in v1 (``tasks/grasp/config/ur5/camera.py``): pixel size =
    aperture / width, focal = fx x pixel, offsets = (-(cx + 0.5 - w/2), cy + 0.5 - h/2) x pixel (fy ~ fx)."""
    w, h = spec.width, spec.height
    pixel = spec.horizontal_aperture / w
    return PinholeCameraCfg(
        focal_length=spec.fx * pixel,
        horizontal_aperture=spec.horizontal_aperture,
        vertical_aperture=h * pixel,
        horizontal_aperture_offset=-(spec.cx + 0.5 - w / 2) * pixel,
        vertical_aperture_offset=(spec.cy + 0.5 - h / 2) * pixel,
        clipping_range=spec.clipping,
    )


def camera_cfg(spec: RealSenseSpec, optical_frame_prim: str, data_types: list[str] | None = None) -> CameraCfg:
    """Color camera sensor below an optical frame prim (ROS optical convention), e.g. the ``color_optical_frame`` of
    the camera USD inside an assembled robot."""
    return CameraCfg(
        prim_path=optical_frame_prim + "/cam",
        offset=CameraCfg.OffsetCfg(convention="ros"),
        spawn=pinhole_spawn_cfg(spec),
        data_types=data_types or ["rgb"],
        width=spec.width,
        height=spec.height,
    )


def horizontal_fov_deg(spec: RealSenseSpec) -> float:
    return math.degrees(2 * math.atan(spec.width / (2 * spec.fx)))


def realsense_depth_mm(depth_m: torch.Tensor, spec: RealSenseSpec, generator=None) -> torch.Tensor:
    """Real-like RealSense depth aligned to the color image, from simulated z-depth [m] of the color camera (N, H, W)
    or (N, H, W, 1) -> millimeters (N, H, W), int32 (v1 model with the camera's own parameters, plus the side bands):
    out of range and edge pixels read 0, and so do pixels that one of the two imagers does not see (the invalid band
    on the left of the depth image, f b / z px wide, and the color image's side margins beyond the depth view); the
    rest gets depth-dependent noise and 1 mm steps like the ``Z16`` format."""
    d = spec.depth
    z = depth_m.squeeze(-1) if depth_m.dim() == 4 else depth_m
    z = torch.nan_to_num(z.float(), nan=0.0, posinf=0.0, neginf=0.0)
    valid = (z >= d.min_z) & (z <= d.max_z)
    # column of each pixel in the left (u_l) and right (u_r) imagers at its own depth
    u = torch.arange(z.shape[-1], device=z.device, dtype=z.dtype)
    zs = z.clamp_min(1e-3)
    u_l = d.focal_px * ((u - spec.cx) / spec.fx + d.color_offset / zs) + d.cx_px
    u_r = u_l - d.focal_px * d.baseline / zs
    w = z.shape[-1]
    valid &= (u_l <= w - 0.5) & (u_r >= -0.5)
    pad = torch.nn.functional.pad(z.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
    jump = torch.zeros_like(z, dtype=torch.bool)
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
        nb = pad[:, dy : dy + z.shape[1], dx : dx + z.shape[2]]
        jump |= (nb - z).abs() > d.edge_jump * z
    valid &= ~jump
    sigma = d.subpixel * z * z / (d.focal_px * d.baseline)
    noisy = z + sigma * torch.randn(z.shape, device=z.device, generator=generator)
    mm = torch.where(valid, (noisy * 1000.0).round(), torch.zeros_like(z)).clamp(0, 65535)
    return mm.to(torch.int32)
