"""Convert a recorded ship motion to a Stewart replay file (roll, pitch, yaw only) for ``StewartMotionCfg.replay_file``.

Source: a processed sequence of the moving_base_prediction repo (``data/pohang/processed/pohangXX.npz``: uniform 100 Hz,
Z-Y-X Euler angles of the body FRD frame in NED, yaw unwrapped). Steps:

1. FRD/NED -> the platform's FLU/ENU-like frame (x forward, z up): R_flu = T R_frd T with T = diag(1, -1, -1), i.e.
   (roll, pitch, yaw) -> (roll, -pitch, -yaw).
2. Remove what a Stewart platform does not reproduce and a grasp would not see: the slow trim of roll / pitch
   (centered moving average, ``--rp_window``, default 30 s: the ship's static heel / trim, which shifts with speed) and
   the heading changes of yaw (``--yaw_window``, default 10 s: steering, turns of 50 deg in 10 s; a capture keeps the
   course). The filter is zero-phase: it defines the platform's trajectory offline, the policy and the predictor only
   see the resulting plate motion causally. Heave / surge / sway are not used (low accuracy in the recording).
3. Check the inverse kinematics (leg lengths and speeds within the platform's limits) and save float32 ``rpy`` (T, 3)
   [rad], ``fs_hz`` and the recording's ``zone`` labels.

The Pohang Canal Dataset was recorded by the user's lab (use permitted); the output is a repo asset
(``assets/data/base_motion/``, git LFS) so other PCs need no copy of the source data.

Usage (from the repository root, no simulator needed):

    uv run --no-sync python scripts/build_replay_motion.py \\
        --src ~/moving_base_prediction/data/pohang/processed/pohang00.npz \\
        --out src/drone_grasp_rl/assets/data/base_motion/pohang00_rpy.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from drone_grasp_rl.assets import stewart as st  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rp_window", type=float, default=30.0, help="[s] trim removal window of roll / pitch.")
ap.add_argument("--yaw_window", type=float, default=10.0, help="[s] heading removal window of yaw.")
args = ap.parse_args()


def centered_mean(x: np.ndarray, n: int) -> np.ndarray:
    pad = n // 2
    xp = np.pad(x, (pad, n - 1 - pad), mode="edge")
    c = np.cumsum(np.insert(xp, 0, 0.0))
    return (c[n:] - c[:-n]) / n


def main():
    d = np.load(Path(args.src).expanduser())
    fs = 1.0 / float(np.median(np.diff(d["t"])))
    roll, pitch, yaw = d["roll"], -d["pitch"], -d["yaw"]  # FRD -> FLU
    rpy = np.stack(
        [
            roll - centered_mean(roll, int(args.rp_window * fs)),
            pitch - centered_mean(pitch, int(args.rp_window * fs)),
            yaw - centered_mean(yaw, int(args.yaw_window * fs)),
        ],
        axis=-1,
    )
    assert np.isfinite(rpy).all()
    deg = np.degrees(rpy)
    print(f"[replay] {len(rpy)} samples at {fs:.1f} Hz ({len(rpy) / fs / 60:.1f} min)")
    for k, name in enumerate(("roll", "pitch", "yaw")):
        print(
            f"[replay]   {name}: std {deg[:, k].std():.2f} deg, p99 |.| {np.percentile(np.abs(deg[:, k]), 99):.2f}, "
            f"max {np.abs(deg[:, k]).max():.2f}; "
            f"rate p99 {np.percentile(np.abs(np.diff(deg[:, k]) * fs), 99):.2f} deg/s"
        )
    b, p = st.anchors()
    pose = torch.zeros(len(rpy), 6)
    pose[:, 3:] = torch.tensor(rpy, dtype=torch.float32)
    legs = st.leg_lengths(pose, b, p)
    speed = (legs[1:] - legs[:-1]).abs().max() * fs
    print(
        f"[replay] legs {legs.min():.3f}-{legs.max():.3f} m (limits {st.LEG_MIN}-{st.LEG_MAX}), "
        f"max speed {speed:.3f} m/s (limit {st.LEG_SPEED_LIMIT})"
    )
    assert legs.min() >= st.LEG_MIN and legs.max() <= st.LEG_MAX and speed <= st.LEG_SPEED_LIMIT
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        rpy=rpy.astype(np.float32),
        fs_hz=np.float64(fs),
        zone=d["zone"] if "zone" in d.files else np.zeros(len(rpy), np.int8),
        source=str(Path(args.src).name),
        rp_window=args.rp_window,
        yaw_window=args.yaw_window,
    )
    print(f"[replay] wrote {out}")


if __name__ == "__main__":
    main()
