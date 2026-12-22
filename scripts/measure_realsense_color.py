# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the color stream of a connected RealSense (640x480 at 30 fps, the robot's stream, current options, nothing
changed on the camera): sensor noise and sharpness against distance, for the image noise / blur of the simulated
wrist camera.

``noise`` (camera fixed, not by hand: motion would count as noise; a scene with bright, dark and mid-gray areas)::

    uv run --no-project --with pyrealsense2 --with numpy --with opencv-python-headless \\
        python scripts/measure_realsense_color.py noise --label desk-0.5m

  Per-pixel temporal mean and std over the frames, per channel, after dividing out each frame's overall brightness
  change (reported separately: auto exposure, light flicker), binned by the mean (edge and saturated pixels left
  out), and the fit var = read^2 + gain_e x mean (signal-independent read noise plus shot noise) [DN, 0..255]. Also the
  frame metadata (exposure, gain, white balance) and the frame-to-frame brightness change.

``sharpness`` (hand-held is fine; an ArUco marker in view, e.g. the depth target)::

    uv run --no-project --with pyrealsense2 --with numpy --with opencv-python-headless \\
        python scripts/measure_realsense_color.py sharpness --marker-size 0.150 --marker-dict DICT_6X6_50 --label 0.15m

  Edge width of the marker's outer border: 10-90 % rise of the intensity profile across the edge [px], averaged along
  the four edges; the median over the frames, with the marker distance from its pose. An in-focus edge spans about
  1-2 px (sensor sampling and demosaicing); larger means defocus or motion blur.

Results go to ``outputs/realsense_color/<serial>_<mode>.jsonl`` (one line per run).
"""

import argparse
import datetime
import json
import pathlib

import numpy as np

WIDTH, HEIGHT, FPS = 640, 480, 30


def subpix_parameters():
    """ArUco detector parameters with sub-pixel corners: the default (no refinement) takes the corners about 1 px
    inside the black square, so a marker of 50 px reads about 2 % too far."""
    import cv2

    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return p


def capture(n, warmup, serial):
    import pyrealsense2 as rs

    cfg = rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        dev = profile.get_device()
        color_sensor = next(s for s in dev.query_sensors() if s.get_info(rs.camera_info.name) == "RGB Camera")
        options = {
            str(o): color_sensor.get_option(o)
            for o in (rs.option.enable_auto_exposure, rs.option.exposure, rs.option.gain,
                      rs.option.enable_auto_white_balance, rs.option.white_balance, rs.option.power_line_frequency)
            if color_sensor.supports(o)
        }  # fmt: skip
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        for _ in range(warmup):
            pipe.wait_for_frames()
        imgs, meta = [], []
        keys = {"exposure_us": rs.frame_metadata_value.actual_exposure, "gain": rs.frame_metadata_value.gain_level,
                "white_balance": rs.frame_metadata_value.white_balance,
                "timestamp_ms": rs.frame_metadata_value.frame_timestamp}  # fmt: skip
        for _ in range(n):
            f = pipe.wait_for_frames().get_color_frame()
            imgs.append(np.asanyarray(f.get_data()).copy())
            meta.append({k: f.get_frame_metadata(v) for k, v in keys.items() if f.supports_frame_metadata(v)})
        info = {
            "serial": dev.get_info(rs.camera_info.serial_number),
            "name": dev.get_info(rs.camera_info.name),
            "firmware": dev.get_info(rs.camera_info.firmware_version),
            "options": options,
        }
    finally:
        pipe.stop()
    return np.stack(imgs), meta, info, intr


def meta_summary(meta):
    out = {}
    for k in ("exposure_us", "gain", "white_balance"):
        vals = [m[k] for m in meta if k in m]
        if vals:
            out[k] = [int(min(vals)), int(np.median(vals)), int(max(vals))]
    ts = [m["timestamp_ms"] for m in meta if "timestamp_ms" in m]
    if len(ts) > 1:
        out["frame_interval_ms"] = float(np.median(np.diff(ts))) / 1000.0  # metadata timestamp is in us
    return out


def noise(args):
    import cv2

    imgs, meta, info, _ = capture(args.frames, args.warmup, args.serial)
    x = imgs.astype(np.float64)  # (N, H, W, 3)
    frame_mean = x.mean(axis=(1, 2, 3))
    # whole-frame brightness changes (auto exposure, light flicker) scale every pixel: divide them out per frame and
    # channel so that the per-pixel std is the sensor noise
    scale = x.mean(axis=(1, 2), keepdims=True) / x.mean(axis=(0, 1, 2), keepdims=True)
    mean, std = x.mean(0), (x / scale).std(0, ddof=1)
    gray = cv2.cvtColor(mean.astype(np.float32), cv2.COLOR_RGB2GRAY)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    flat = grad < args.max_gradient  # [DN/px]: sub-pixel shake on edges would look like noise
    result = {"mode": "noise", "label": args.label, "time": datetime.datetime.now().isoformat(timespec="seconds"),
              **info, "frames": args.frames, "metadata": meta_summary(meta), "flat_pixel_fraction": float(flat.mean()),
              "frame_brightness_std_dn": float(frame_mean.std()),
              "frame_brightness_std_pct": float(100 * frame_mean.std() / frame_mean.mean()),
              "channels": {}}  # fmt: skip
    edges = np.arange(0, 257, 16)
    for c, name in enumerate("RGB"):
        m, s = mean[..., c][flat], std[..., c][flat]
        keep = (m > 2) & (m < 250)  # clipped pixels have no noise
        m, s = m[keep], s[keep]
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            sel = (m >= lo) & (m < hi)
            if sel.sum() >= 200:
                bins.append([float(lo + hi) / 2, int(sel.sum()), float(np.median(s[sel]))])
        if len(bins) >= 2:
            centers, _, sd = np.array(bins).T
            gain_e, read2 = np.polyfit(centers, sd**2, 1)
            fit = {"read_noise_dn": float(np.sqrt(max(read2, 0.0))), "shot_gain_dn": float(gain_e)}
        else:
            fit = {}
        result["channels"][name] = {"median_std_dn": float(np.median(s)), "bins": bins, **fit}
    write(args, info["serial"], result)
    print(f"{'label':>16}: {args.label}\n{'metadata':>16}: {result['metadata']}\n{'options':>16}: {info['options']}")
    print(f"{'flat pixels':>16}: {result['flat_pixel_fraction']:.2f}, frame brightness std "
          f"{result['frame_brightness_std_dn']:.2f} DN")  # fmt: skip
    for name, ch in result["channels"].items():
        read, shot = ch.get("read_noise_dn", float("nan")), ch.get("shot_gain_dn", float("nan"))
        fit = f"read {read:.2f} DN, shot gain {shot:.4f}"
        print(f"{name:>16}: median std {ch['median_std_dn']:.2f} DN; {fit}")
        print(" " * 18 + "  ".join(f"{b[0]:.0f}:{b[2]:.2f}" for b in ch["bins"]))


def edge_width(gray, corners, bits, step=0.25):
    """10-90 % rise [px] of the mean profile across each outer edge of the marker (corners in order). The profile
    stays inside the black border cell (``bits`` + 2 cells per side) and its white margin, so it is a single step."""
    import cv2

    widths = []
    center = corners.mean(0)
    side = np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)])
    half = min(8.0, 0.45 * side / (bits + 2))
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-t[1], t[0]])
        if np.dot((a + b) / 2 - center, nrm) < 0:
            nrm = -nrm  # outward: dark (marker) -> bright (white margin)
        s = np.linspace(0.2, 0.8, 25)[:, None]  # along the edge, away from the corners
        d = np.arange(-half, half + step, step)[None, :]
        pts = (a + s * (b - a))[:, None, :] + d[..., None] * nrm
        prof = cv2.remap(gray, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        p = prof.mean(0)
        lo, hi = np.percentile(p[: len(p) // 4], 50), np.percentile(p[-len(p) // 4 :], 50)
        if hi - lo < 20:
            continue
        q = (p - lo) / (hi - lo)
        d1 = d.flatten()
        x10 = np.interp(0.1, np.maximum.accumulate(q), d1)
        x90 = np.interp(0.9, np.maximum.accumulate(q), d1)
        widths.append(float(x90 - x10))
    return widths


def sharpness(args):
    import cv2

    imgs, meta, info, intr = capture(args.frames, args.warmup, args.serial)
    k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.marker_dict)), subpix_parameters()
    )
    h = args.marker_size / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
    bits = int(args.marker_dict.split("_")[1].split("X")[0])  # DICT_6X6_50 -> 6
    widths, dists = [], []
    for img in imgs:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        corners, ids, _ = detector.detectMarkers(gray.astype(np.uint8))
        if ids is None or 0 not in ids.flatten():
            continue
        c = corners[list(ids.flatten()).index(0)].reshape(4, 2).astype(np.float64)
        ok, _, tvec = cv2.solvePnP(obj, c, k, np.array(intr.coeffs), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        w = edge_width(gray, c, bits)
        if ok and w:
            widths.append(float(np.mean(w)))
            dists.append(float(tvec[2, 0]))
    result = {"mode": "sharpness", "label": args.label, "time": datetime.datetime.now().isoformat(timespec="seconds"),
              **info, "frames": args.frames, "metadata": meta_summary(meta), "marker_dict": args.marker_dict,
              "marker_size_m": args.marker_size, "detected_frames": len(widths)}  # fmt: skip
    if widths:
        result.update(
            {
                "marker_distance_m": float(np.median(dists)),
                "edge_width_px": float(np.median(widths)),
                "edge_width_min_px": float(np.min(widths)),
                "edge_width_p90_px": float(np.percentile(widths, 90)),
            }
        )
    else:
        result["note"] = "marker not detected"
    write(args, info["serial"], result)
    for key, val in result.items():
        if key not in ("options", "serial", "name", "firmware", "time"):
            print(f"{key:>18}: {round(val, 3) if isinstance(val, float) else val}")


def write(args, serial, result):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{serial}_{result['mode']}.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("noise", "sharpness"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--frames", type=int, default=None, help="default: 90 (noise), 15 (sharpness)")
    parser.add_argument("--warmup", type=int, default=60, help="frames dropped first (auto exposure, white balance)")
    parser.add_argument("--max-gradient", type=float, default=2.0, help="[DN/px] flat pixels for the noise")
    parser.add_argument("--marker-size", type=float, default=0.150, help="[m] black square edge")
    parser.add_argument("--marker-dict", default="DICT_6X6_50")
    parser.add_argument("--serial", default=None)
    parser.add_argument("--out", default="outputs/realsense_color")
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 90 if args.mode == "noise" else 15
    noise(args) if args.mode == "noise" else sharpness(args)


if __name__ == "__main__":
    main()
