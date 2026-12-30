"""Measure real ArUco detection of the drone sticker with the wrist D456, for the realistic marker view of the v2 task
(``mdp/sensors.py`` ``drone_estimate(realistic=...)``): detection rate against the camera-to-marker distance, the
line-of-sight distance error of ``solvePnP``, and which gripper configurations hide the marker.

Stream: color 1280x800 at 30 fps (what the real detector runs). Sticker: DICT_4X4_50 id 0, 30 mm black square in a
40 mm white sticker (5 mm quiet zone), as in the simulation. Detector: sub-pixel corners and
``perspectiveRemoveIgnoredMarginPerCell`` 0.25, the settings of the simulated table
(``outputs/drone_assets_preview/spry_aruco/sticker_experiment.md``). Camera options are left as they are.

One call is one shot: hold the geometry still (camera on its mount, sticker or drone fixed), take ``--frames``
frames, and give the geometry on the command line::

    # A. range: camera front glass to sticker center along the optical axis [cm], sticker tilt from facing the camera
    uv run --no-project --with pyrealsense2 --with numpy --with opencv-python \\
        python scripts/measure_aruco_real.py --part range --dist-cm 30 --angle-deg 0
    # B. fingers: wrist camera with the gripper, TCP to the grasp point [cm], opening (open / half / closed / mm)
    ... --part fingers --tcp-cm 5 --opening open
    # C. motion: the camera moved by hand during the shot (free label, e.g. speed and distance); the actual speed is
    # measured from the detected frames (PnP position change between frames 1-2 apart, in m/s)
    ... --part motion --label hand-0.3mps-25cm

``--preview`` first shows the live image with the detection drawn and a cross at the optical axis (any key: take
the shot). It needs a display and ``opencv-python`` (``opencv-python-headless`` has no windows; fine without it).
Each shot appends one line to ``outputs/real_aruco/<serial>.jsonl`` and saves the first, middle and last frame plus
up to three missed frames as PNG in ``outputs/real_aruco/<serial>/``, plus the per-frame record
``<shot>_<part>_frames.json`` (frame time [ms], marker center [px], marker position in the camera frame [m] or null).
A camera serial other than the wrist D456 of ``assets/cameras.py`` is reported as a warning.
"""

import argparse
import datetime
import json
import pathlib
import re
import sys

import numpy as np

WIDTH, HEIGHT, FPS = 1280, 800, 30
WRIST_D456_SERIAL = "252122301126"  # assets/cameras.py
MARKER_ID = 0
BLACK_SIDE_M = 0.030


def make_detector():
    import cv2

    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.perspectiveRemoveIgnoredMarginPerCell = 0.25
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)


def detect(detector, rgb, k, dist):
    """Marker id 0 in one RGB frame: (corners (4, 2) or None, distance [m] or None, camera z [m] or None, side [px],
    view angle [deg] or None: between the marker normal and the line of sight, 0 = facing the camera)."""
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or MARKER_ID not in ids.ravel():
        return None, None, None, None, None
    c = corners[list(ids.ravel()).index(MARKER_ID)].reshape(4, 2).astype(np.float64)
    h = BLACK_SIDE_M / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, c, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    side = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))
    if not ok:
        return c, None, None, side, None
    t = tvec.ravel()
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    view = float(np.degrees(np.arccos(np.clip(-normal @ t / np.linalg.norm(t), -1.0, 1.0))))
    return c, float(np.linalg.norm(t)), float(t[2]), side, view


def start(serial):
    import pyrealsense2 as rs

    cfg = rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    dev = profile.get_device()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    info = {
        "serial": dev.get_info(rs.camera_info.serial_number),
        "name": dev.get_info(rs.camera_info.name),
        "firmware": dev.get_info(rs.camera_info.firmware_version),
        "intrinsics": [intr.fx, intr.fy, intr.ppx, intr.ppy],
    }
    return pipe, k, np.array(intr.coeffs, dtype=np.float64), info


def frame(pipe):
    import pyrealsense2 as rs

    f = pipe.wait_for_frames().get_color_frame()
    meta = {}
    for name, key in (("exposure_us", rs.frame_metadata_value.actual_exposure),
                      ("gain", rs.frame_metadata_value.gain_level)):  # fmt: skip
        if f.supports_frame_metadata(key):
            meta[name] = int(f.get_frame_metadata(key))
    meta["t_ms"] = float(f.get_timestamp())
    return np.asanyarray(f.get_data()).copy(), meta


def per_frame(dets, metas, k):
    """Per-frame record: time [ms], marker center [px] and its position in the camera frame [m] (the PnP distance
    along the ray through the center) or None, and the camera-to-marker speeds [m/s] and image speeds [px/s] between
    detected frames at most 2 frames apart."""
    kinv = np.linalg.inv(k)
    rows = []
    for (c, d, _z, _side, _view), m in zip(dets, metas, strict=True):
        uv = pos = None
        if c is not None:
            uv = c.mean(axis=0)
            if d is not None:
                ray = kinv @ np.array([uv[0], uv[1], 1.0])
                pos = d * ray / np.linalg.norm(ray)
        rows.append({"t_ms": m["t_ms"], "uv": None if uv is None else uv.tolist(),
                     "pos_m": None if pos is None else pos.tolist()})  # fmt: skip
    speed, img_speed = [], []
    for i, a in enumerate(rows):
        for b in rows[i + 1 : i + 3]:
            dt = (b["t_ms"] - a["t_ms"]) / 1000.0
            if dt <= 0 or a["uv"] is None or b["uv"] is None:
                continue
            img_speed.append(float(np.linalg.norm(np.subtract(b["uv"], a["uv"]))) / dt)
            if a["pos_m"] is not None and b["pos_m"] is not None:
                speed.append(float(np.linalg.norm(np.subtract(b["pos_m"], a["pos_m"]))) / dt)
            break
    return rows, speed, img_speed


def preview(pipe, detector, k, dist):
    import cv2

    if re.search(r"GUI:\s+NONE", cv2.getBuildInformation()):
        sys.exit("--preview needs windows: run with 'uv run --with opencv-python' (not opencv-python-headless)")
    cx, cy = int(round(k[0, 2])), int(round(k[1, 2]))
    while True:
        rgb, _ = frame(pipe)
        c, d, z, side, view = detect(detector, rgb, k, dist)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.drawMarker(bgr, (cx, cy), (255, 255, 0), cv2.MARKER_CROSS, 60, 2)  # optical axis
        if c is not None:
            cv2.polylines(bgr, [c.astype(np.int32)], True, (0, 255, 0), 2)
            text = "id 0"
            if d is not None:
                off = np.degrees(np.arccos(min(1.0, z / d)))
                text = f"id 0  {100 * d:.1f} cm  {side:.0f} px  off axis {off:.0f} deg  tilt {view:.0f} deg"
        else:
            text = "not detected"
        cv2.putText(bgr, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(bgr, "any key: take the shot", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imshow("measure_aruco_real", cv2.resize(bgr, (WIDTH // 2, HEIGHT // 2)))
        if cv2.waitKey(1) != -1:
            cv2.destroyAllWindows()
            return


def stats(x):
    x = np.asarray([v for v in x if v is not None], dtype=np.float64)
    if x.size == 0:
        return None
    return [float(np.percentile(x, 10)), float(np.median(x)), float(np.percentile(x, 90))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("range", "fingers", "motion"), required=True)
    parser.add_argument(
        "--dist-cm", type=float, default=None, help="range: tape distance, front glass to sticker center"
    )
    parser.add_argument("--angle-deg", type=float, default=None, help="range: sticker tilt from facing the camera")
    parser.add_argument("--tcp-cm", type=float, default=None, help="fingers: TCP to the grasp point")
    parser.add_argument("--opening", default=None, help="fingers: open / half / closed or the finger gap in mm")
    parser.add_argument("--label", default="", help="anything else (lighting, drone or printed sticker, speed)")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--warmup", type=int, default=30, help="frames dropped first (auto exposure)")
    parser.add_argument("--serial", default=None, help="default: the first RealSense found")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--out", default="outputs/real_aruco")
    args = parser.parse_args()
    if args.part == "range" and args.dist_cm is None:
        parser.error("--part range needs --dist-cm")
    if args.part == "fingers" and (args.tcp_cm is None or args.opening is None):
        parser.error("--part fingers needs --tcp-cm and --opening")

    import cv2

    detector = make_detector()
    pipe, k, dist, info = start(args.serial)
    if info["serial"] != WRIST_D456_SERIAL:
        print(f"WARNING: camera serial {info['serial']} is not the wrist D456 {WRIST_D456_SERIAL} (assets/cameras.py)")
    try:
        if args.preview:
            preview(pipe, detector, k, dist)
        for _ in range(args.warmup):
            frame(pipe)
        rgbs, metas, dets = [], [], []
        for _ in range(args.frames):
            rgb, meta = frame(pipe)
            rgbs.append(rgb)
            metas.append(meta)
            dets.append(detect(detector, rgb, k, dist))
    finally:
        pipe.stop()

    found = [d[0] is not None for d in dets]
    rate = float(np.mean(found))
    pnp = stats([d[1] for d in dets])
    rows, speed, img_speed = per_frame(dets, metas, k)
    now = datetime.datetime.now()
    tag = now.strftime("%Y%m%d-%H%M%S")
    result = {
        "time": now.isoformat(timespec="seconds"),
        "part": args.part,
        "dist_cm": args.dist_cm,
        "angle_deg": args.angle_deg,
        "tcp_cm": args.tcp_cm,
        "opening": args.opening,
        "label": args.label,
        "frames": args.frames,
        "detected": rate,
        "pnp_dist_mm": None if pnp is None else [1000 * v for v in pnp],
        "pnp_z_mm": None if stats([d[2] for d in dets]) is None else [1000 * v for v in stats([d[2] for d in dets])],
        "side_px": stats([d[3] for d in dets]),
        "view_deg": stats([d[4] for d in dets]),
        "exposure_us": stats([m.get("exposure_us") for m in metas]),
        "gain": stats([m.get("gain") for m in metas]),
        "speed_mps": stats(speed),
        "image_speed_pxps": stats(img_speed),
        "shot": tag,
        **info,
    }
    if args.dist_cm is not None and pnp is not None:
        result["pnp_minus_tape_mm"] = 1000 * pnp[1] - 10 * args.dist_cm

    out = pathlib.Path(args.out)
    (out / info["serial"]).mkdir(parents=True, exist_ok=True)
    with open(out / f"{info['serial']}.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    with open(out / info["serial"] / f"{tag}_{args.part}_frames.json", "w") as f:
        json.dump(rows, f)
    keep = {0: "first", args.frames // 2: "mid", args.frames - 1: "last"}
    for i in [i for i, ok in enumerate(found) if not ok][:3]:
        keep.setdefault(i, f"miss{i}")
    for i, name in keep.items():
        bgr = cv2.cvtColor(rgbs[i], cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out / info["serial"] / f"{tag}_{args.part}_{name}.png"), bgr)

    geo = {"range": f"{args.dist_cm} cm, {args.angle_deg} deg", "fingers": f"TCP {args.tcp_cm} cm, {args.opening}"}
    d = "-" if pnp is None else f"{pnp[1] * 100:.1f} cm"
    if result["view_deg"] is not None:
        d += f", tilt {result['view_deg'][1]:.0f} deg"
    print(f"{args.part} ({geo.get(args.part, args.label)}): detected {100 * rate:.0f} % of {args.frames}, PnP {d}")
    if result["speed_mps"] is not None:
        sp = result["speed_mps"]
        print(f"speed between detected frames [m/s]: median {sp[1]:.2f}, p90 {sp[2]:.2f} (missed frames not counted)")
    print(f"saved {out / (info['serial'] + '.jsonl')} and {len(keep)} images in {out / info['serial']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
