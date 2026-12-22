# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the depth noise of a connected RealSense against a flat wall with an ArUco marker on it, for ``DepthModel``
in ``drone_grasp_rl.assets.cameras`` (``subpixel``, ``min_z``).

1. Print the target (A4 PDF, DICT_4X4_50 id 0, 150 mm black square, at 100 % scale), measure the printed black square
   edge with a ruler and tape the sheet flat on a flat, matte wall::

       uv run --no-project --with pyrealsense2 --with numpy --with opencv-python-headless --with pillow \\
           python scripts/measure_realsense_depth_noise.py --make-target outputs/realsense_depth_noise/target.pdf

2. Keep the camera still (tripod or desk; by hand works too, see temporal std), the marker near the image center, and
   run once per distance
   (``--marker-size`` = the measured edge [m]; ``--label`` is free text)::

       uv run --no-project --with pyrealsense2 --with numpy --with opencv-python-headless \\
           python scripts/measure_realsense_depth_noise.py --marker-size 0.150 --label 1.0m

The streams are the ones the robot uses (depth 640x480 z16 and color 640x480 at 30 fps) with the camera's current
options; nothing is changed on the camera and no post-processing filter is applied (the simulated depth has none
either). Per run:

- marker: pose from the color image (IPPE square, color intrinsics and distortion), moved to the depth frame with the
  factory extrinsics: the reference distance (also when the depth is empty, below Min-Z) and the wall tilt
- depth bias: median depth around the marker center minus the marker distance
- fill rate: valid (non-zero) pixels in the central ROI
- spatial RMS: per frame, fit a plane (1/z is linear in the pixel coordinates for a plane) and take the RMS of the depth
  residual, as the datasheet's RMS error; the median over the frames
- temporal std: per-pixel std over the frames (pixels valid in every frame), median over the ROI; also after removing
  each frame's fitted plane (``detrended``, used for ``subpixel_temporal_px``), which a hand-held camera does not
  inflate. ``camera_motion_std_mm`` = std of the fitted distance over the frames (camera shake)
- subpixel: the RMS converted to disparity, rms f b / z^2 [px] (``DepthModel.subpixel``)

Results go to ``outputs/realsense_depth_noise/<serial>.jsonl`` (one line per run).
"""

import argparse
import datetime
import json
import pathlib

import numpy as np

WIDTH, HEIGHT, FPS = 640, 480, 30
MARKER_DICT, MARKER_ID, MARKER_MM = "DICT_4X4_50", 0, 150.0


def subpix_parameters():
    """ArUco detector parameters with sub-pixel corners: the default (no refinement) takes the corners about 1 px
    inside the black square, so a marker of 50 px reads about 2 % too far."""
    import cv2

    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return p


def make_target(path, size_mm=MARKER_MM, dict_name=MARKER_DICT):
    """A4 page at 300 dpi: marker id 0 (``size_mm`` black square, white quiet zone) and a 100 mm scale bar."""
    import cv2
    from PIL import Image

    dpi = 300
    mm = dpi / 25.4
    page = np.full((round(297 * mm), round(210 * mm)), 255, np.uint8)
    side = round(size_mm * mm)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)), 0, side)
    y0, x0 = round(40 * mm), (page.shape[1] - side) // 2
    page[y0 : y0 + side, x0 : x0 + side] = marker
    bar_y, bar_x = y0 + side + round(25 * mm), round(55 * mm)
    page[bar_y : bar_y + round(1.0 * mm), bar_x : bar_x + round(100 * mm)] = 0
    for x in (bar_x, bar_x + round(100 * mm) - round(1.0 * mm)):
        page[bar_y - round(3 * mm) : bar_y + round(4 * mm), x : x + round(1.0 * mm)] = 0
    text = [
        f"{dict_name} id {MARKER_ID}, black square {size_mm:g} mm. Print at 100 % (no fit to page).",
        "Bar above: 100 mm. Measure the black square edge and pass it as --marker-size [m].",
    ]
    for i, line in enumerate(text):
        cv2.putText(page, line, (round(15 * mm), bar_y + round((15 + 8 * i) * mm)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(path, resolution=dpi)
    print(f"wrote {path} (A4, {dpi} dpi)")


def plane_residual(z, u, v):
    """Depth residual [m] after fitting 1/z = a u + b v + c (u, v: normalized coordinates) and the coefficients."""
    a = np.stack([u, v, np.ones_like(u)], axis=1)
    coef, *_ = np.linalg.lstsq(a, 1.0 / z, rcond=None)
    return z - 1.0 / (a @ coef), coef


def marker_in_depth_frame(colors, color_intr, color_to_depth, size, dict_name, rs):
    """Median marker center [m] and normal in the depth frame over the color frames where it is detected."""
    import cv2

    k = np.array([[color_intr.fx, 0, color_intr.ppx], [0, color_intr.fy, color_intr.ppy], [0, 0, 1]])
    dist = np.array(color_intr.coeffs)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)), subpix_parameters()
    )
    h = size / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
    centers, normals, px = [], [], []
    for img in colors:
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
        if ids is None or MARKER_ID not in ids.flatten():
            continue
        c = corners[list(ids.flatten()).index(MARKER_ID)].reshape(4, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, c, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        r, _ = cv2.Rodrigues(rvec)
        p = rs.rs2_transform_point_to_point(color_to_depth, [float(x) for x in tvec.flatten()])
        tip = rs.rs2_transform_point_to_point(color_to_depth, [float(x) for x in (tvec.flatten() + r[:, 2])])
        centers.append(p)
        normals.append(np.array(tip) - np.array(p))
        px.append(float(np.linalg.norm(c[0] - c[1])))
    if not centers:
        return None
    n = np.median(normals, axis=0)
    return {
        "center": np.median(centers, axis=0),
        "tilt_deg": float(np.degrees(np.arccos(abs(n[2]) / np.linalg.norm(n)))),
        "detected": len(centers),
        "edge_px": float(np.median(px)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make-target", metavar="PDF", help="only write the printable target and exit")
    parser.add_argument("--target-mm", type=float, default=MARKER_MM, help="black square edge of --make-target [mm]")
    parser.add_argument("--marker-size", type=float, help="[m] measured black square edge of the printed marker")
    parser.add_argument("--marker-dict", default=MARKER_DICT, help="OpenCV ArUco dictionary of the marker (id 0)")
    parser.add_argument("--label", help="free text saved with the result, e.g. the taped distance")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--warmup", type=int, default=45, help="frames dropped first (auto exposure)")
    parser.add_argument("--roi", type=float, default=0.2, help="central ROI as a fraction of width and height")
    parser.add_argument("--serial", default=None, help="camera serial when several are connected")
    parser.add_argument("--out", default="outputs/realsense_depth_noise")
    args = parser.parse_args()
    if args.make_target:
        make_target(args.make_target, args.target_mm, args.marker_dict)
        return
    if args.label is None:
        parser.error("--label is required")

    import pyrealsense2 as rs

    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    if args.marker_size:
        cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        dev = profile.get_device()
        sensor = dev.first_depth_sensor()
        scale = sensor.get_depth_scale()
        options = {
            str(o): sensor.get_option(o)
            for o in (rs.option.visual_preset, rs.option.emitter_enabled, rs.option.laser_power,
                      rs.option.enable_auto_exposure)
            if sensor.supports(o)
        }  # fmt: skip
        depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        intr = depth_stream.get_intrinsics()
        ir1 = ir2 = None
        for s in dev.query_sensors():
            for p in s.get_stream_profiles():
                if p.stream_type() == rs.stream.infrared and p.stream_index() == 1:
                    ir1 = ir1 or p
                if p.stream_type() == rs.stream.infrared and p.stream_index() == 2:
                    ir2 = ir2 or p
        baseline = abs(ir1.get_extrinsics_to(ir2).translation[0])
        for _ in range(args.warmup):
            pipe.wait_for_frames()
        depths, colors = [], []
        for _ in range(args.frames):
            fs = pipe.wait_for_frames()
            depths.append(np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float64) * scale)
            if args.marker_size:
                colors.append(np.asanyarray(fs.get_color_frame().get_data()).copy())
        marker = None
        if args.marker_size:
            color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
            to_depth = color_stream.get_extrinsics_to(depth_stream)
            marker = marker_in_depth_frame(
                colors, color_stream.get_intrinsics(), to_depth, args.marker_size, args.marker_dict, rs
            )
    finally:
        pipe.stop()

    depth = np.stack(depths)  # (N, H, W) [m], 0 = invalid
    result = {
        "label": args.label,
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "serial": dev.get_info(rs.camera_info.serial_number),
        "name": dev.get_info(rs.camera_info.name),
        "firmware": dev.get_info(rs.camera_info.firmware_version),
        "stream": f"{WIDTH}x{HEIGHT}@{FPS} z16",
        "options": options,
        "focal_px": intr.fx,
        "baseline_m": baseline,
        "frames": args.frames,
        "fill_rate_image": float((depth > 0).mean()),
    }

    if args.marker_size:
        result["marker_size_m"] = args.marker_size
        result["marker_dict"] = args.marker_dict
        if marker is None:
            result["marker_note"] = "marker not detected"
        else:
            center = marker["center"]
            result.update(
                {
                    "marker_distance_m": float(center[2]),
                    "marker_offset_xy_m": [float(center[0]), float(center[1])],
                    "marker_tilt_deg": marker["tilt_deg"],
                    "marker_detected_frames": marker["detected"],
                    "marker_edge_px": marker["edge_px"],
                }
            )
            u, v = rs.rs2_project_point_to_pixel(intr, [float(x) for x in center])
            u, v, w = round(u), round(v), 5
            if w <= u < WIDTH - w and w <= v < HEIGHT - w:
                patch = depth[:, v - w : v + w + 1, u - w : u + w + 1]
                ok = patch[patch > 0]
                result["marker_patch_fill"] = float((patch > 0).mean())
                if ok.size > 0.5 * patch.size:
                    result["depth_at_marker_m"] = float(np.median(ok))
                    result["depth_bias_mm"] = 1e3 * (float(np.median(ok)) - float(center[2]))

    rw, rh = round(WIDTH * args.roi / 2), round(HEIGHT * args.roi / 2)
    u0, v0 = round(intr.ppx), round(intr.ppy)
    roi = depth[:, v0 - rh : v0 + rh, u0 - rw : u0 + rw]
    vv, uu = np.mgrid[v0 - rh : v0 + rh, u0 - rw : u0 + rw].astype(np.float64)
    xn, yn = (uu - intr.ppx) / intr.fx, (vv - intr.ppy) / intr.fy
    valid = roi > 0
    fill = float(valid.mean())
    result.update({"roi_px": [2 * rw, 2 * rh], "fill_rate_roi": fill})
    if fill < 0.5:
        result["note"] = "ROI mostly empty (closer than Min-Z, too far, or not a wall)"
    else:
        rms, centers, normals = [], [], []
        resid = np.full(roi.shape, np.nan)  # depth minus the frame's own plane
        for k in range(args.frames):
            m = valid[k]
            res, coef = plane_residual(roi[k][m], xn[m], yn[m])
            resid[k][m] = res
            rms.append(float(np.sqrt(np.mean(res**2))))
            centers.append(1.0 / coef[2])  # fitted depth on the optical axis
            normals.append(coef / np.linalg.norm(coef))  # plane n . X = d: 1/z = n . (x, y, 1) / d
        z = float(np.median(centers))
        n = np.mean(normals, axis=0)
        always = valid.all(axis=0)
        temporal = float(np.median(roi[:, always].std(axis=0))) if always.any() else float("nan")
        # the same after removing each frame's plane: insensitive to a slowly moving (hand-held) camera
        temporal_detr = float(np.median(resid[:, always].std(axis=0))) if always.any() else float("nan")
        spatial = float(np.median(rms))
        motion = float(np.std(centers))
        k = intr.fx * baseline / z**2
        result.update(
            {
                "distance_m": z,
                "wall_tilt_deg": float(np.degrees(np.arccos(abs(n[2]) / np.linalg.norm(n)))),
                "spatial_rms_mm": spatial * 1e3,
                "temporal_std_mm": temporal * 1e3,
                "temporal_std_detrended_mm": temporal_detr * 1e3,
                "camera_motion_std_mm": motion * 1e3,
                "spatial_rms_pct": 100 * spatial / z,
                "subpixel_spatial_px": spatial * k,
                "subpixel_temporal_px": temporal_detr * k,
            }
        )

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{result['serial']}.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    for key, val in result.items():
        print(f"{key:>22}: {round(val, 4) if isinstance(val, float) else val}")


if __name__ == "__main__":
    main()
