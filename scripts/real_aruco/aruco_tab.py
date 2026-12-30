"""Table of the real D456 ArUco shots: detection, PnP distance and jitter, and the actual view angle of the sticker
(re-detected in the saved first / mid / last frames: angle between the marker normal and the line of sight, and its
direction in marker coordinates). Reads ``outputs/real_aruco/<serial>.jsonl`` and the PNGs of
``scripts/measure_aruco_real.py``; summary in ``docs/d456_real_measurement.md``.

    uv run --no-project --with opencv-python-headless --with numpy python scripts/real_aruco/aruco_tab.py [labels]

Columns: label, nominal distance [cm], detected share, PnP distance median [mm] and its p10-p90 width [mm], black
square side [px], view angle [deg], direction [deg] (+-90 = along the marker y = body front-back, 0 / 180 = along the
marker x = body left-right)."""

import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "real_aruco"
SERIAL = "252122301126"  # wrist D456 (assets/cameras.py)
H = 0.015
OBJ = np.array([[-H, H, 0], [H, H, 0], [H, -H, 0], [-H, -H, 0]], dtype=np.float64)
p = cv2.aruco.DetectorParameters()
p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
p.perspectiveRemoveIgnoredMarginPerCell = 0.25
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
labels = sys.argv[1:] or None

with open(ROOT / f"{SERIAL}.jsonl") as fh:
    shots = [json.loads(line) for line in fh]

for d in shots:
    if labels and d["label"] not in labels:
        continue
    fx, fy, cx, cy = d["intrinsics"]
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    view = axis = "-"
    angs = []
    for f in sorted(glob.glob(f"{ROOT}/{SERIAL}/{d['shot']}_{d['part']}_*.png")):
        if "miss" in f:
            continue
        g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        c, ids, _ = det.detectMarkers(g)
        if ids is None or 0 not in ids.ravel():
            continue
        cc = c[list(ids.ravel()).index(0)].reshape(4, 2).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(OBJ, cc, k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        r, _ = cv2.Rodrigues(rv)
        n = r[:, 2]  # marker normal (out of the printed face) in the camera frame
        los = -tv.ravel() / np.linalg.norm(tv)  # marker -> camera
        a = np.degrees(np.arccos(np.clip(n @ los, -1, 1)))
        # tilt axis in marker coordinates: which marker axis the face turned about (x = marker right, y = marker up)
        lm = r.T @ los
        angs.append((a, np.degrees(np.arctan2(lm[1], lm[0]))))
    if angs:
        view = f"{np.median([a for a, _ in angs]):4.0f}"
        axis = f"{np.median([b for _, b in angs]):5.0f}"
    pnp = d["pnp_dist_mm"]
    s = "      -" if pnp is None else f"{pnp[1]:7.1f} {pnp[2] - pnp[0]:5.1f}"
    side = "  -" if d["side_px"] is None else f"{d['side_px'][1]:4.0f}"
    dist = "    -" if d["dist_cm"] is None else f"{d['dist_cm']:5.1f}"
    print(f"{d['label']:15s} {dist} det {100 * d['detected']:5.1f}%  pnp {s}  side {side}  view {view}  dir {axis}")
