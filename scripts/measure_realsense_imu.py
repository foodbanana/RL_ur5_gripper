# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the stationary noise of the IMU inside a connected RealSense (D455 / D456 / D435i: BMI085 or BMI055), e.g.
before using it to measure the wrist vibration on the arm.

Put the camera on a solid surface, do not touch it (walking next to the table shows up) and run::

    uv run --no-project --with pyrealsense2 --with numpy \\
        python scripts/measure_realsense_imu.py --seconds 60 --label desk

Raw streams (accel 200 Hz, gyro 400 Hz by default; nothing is changed on the camera). Per axis and per sensor:

- mean (gyro: bias; accel: gravity + bias, and |mean| against 9.81 m/s^2) and std
- white-noise density std / sqrt(rate / 2) [unit/sqrt(Hz)], the figure of IMU datasheets
- Allan deviation at tau = 2 samples .. T/10 s: random walk (value at 1 s) and bias instability (minimum), for the IMU
  noise model of ``assets/base_imu.py`` (Gazebo: stddev = density x sqrt(rate))
- sample interval statistics (dropped samples show up as gaps)

Results go to ``outputs/realsense_imu/<serial>.jsonl`` (one line per run), raw samples to ``<serial>_<label>.npz``.
"""

import argparse
import datetime
import json
import pathlib
import time

import numpy as np


def allan(x, rate, taus):
    """Overlapping Allan deviation of samples x (N, 3) at averaging times taus [s] -> (len(taus), 3)."""
    c = np.vstack([np.zeros((1, 3)), np.cumsum(x, axis=0)]) / rate  # integral
    out = []
    for tau in taus:
        m = int(round(tau * rate))
        if m < 1 or 2 * m >= len(x):
            out.append([np.nan] * 3)
            continue
        d = c[2 * m :] - 2 * c[m:-m] + c[: -2 * m]
        out.append(np.sqrt(np.mean(d**2, axis=0) / (2 * tau**2)).tolist())
    return np.array(out)


def summarize(name, t_ms, x, unit):
    t = np.asarray(t_ms) / 1000.0
    x = np.asarray(x, dtype=np.float64)
    dt = np.diff(t)
    rate = 1.0 / np.median(dt)
    mean, std = x.mean(0), x.std(0, ddof=1)
    taus = np.logspace(np.log10(2.0 / rate), np.log10(max((t[-1] - t[0]) / 10, 3.0 / rate)), 30)
    adev = allan(x, rate, taus)
    i1 = int(np.argmin(np.abs(taus - 1.0)))
    out = {
        "samples": len(x),
        "rate_hz": float(rate),
        "interval_ms": [float(1e3 * np.min(dt)), float(1e3 * np.median(dt)), float(1e3 * np.max(dt))],
        "gaps": int(np.sum(dt > 1.5 / rate)),
        "unit": unit,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "density_per_sqrt_hz": (std / np.sqrt(rate / 2)).tolist(),
        "allan_tau_s": taus.tolist(),
        "allan_dev": adev.tolist(),
        "random_walk_at_1s": adev[i1].tolist() if abs(taus[i1] - 1.0) < 0.2 else None,
        "bias_instability": np.nanmin(adev, axis=0).tolist(),
    }
    if name == "accel":
        out["gravity_norm"] = float(np.linalg.norm(mean))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--accel-hz", type=int, default=200)
    parser.add_argument("--gyro-hz", type=int, default=400)
    parser.add_argument("--warmup", type=float, default=2.0, help="[s] dropped first")
    parser.add_argument("--serial", default=None)
    parser.add_argument("--out", default="outputs/realsense_imu")
    args = parser.parse_args()

    import pyrealsense2 as rs

    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, args.accel_hz)
    cfg.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, args.gyro_hz)
    data = {"accel": ([], []), "gyro": ([], [])}
    last = {"accel": None, "gyro": None}  # the pipeline repeats the latest frame of the slower stream in each set
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        dev = profile.get_device()
        t_end = time.monotonic() + args.warmup + args.seconds
        t_start = time.monotonic() + args.warmup
        while time.monotonic() < t_end:
            fs = pipe.wait_for_frames()
            if time.monotonic() < t_start:
                continue
            for f in fs:
                if not f.is_motion_frame():
                    continue
                name = "accel" if f.get_profile().stream_type() == rs.stream.accel else "gyro"
                if f.get_frame_number() == last[name]:
                    continue
                last[name] = f.get_frame_number()
                v = f.as_motion_frame().get_motion_data()
                data[name][0].append(f.get_timestamp())
                data[name][1].append((v.x, v.y, v.z))
    finally:
        pipe.stop()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    serial = dev.get_info(rs.camera_info.serial_number)
    raw = {f"{k}_{n}": np.asarray(v[i]) for k, v in data.items() for i, n in enumerate(("t_ms", "xyz"))}
    np.savez_compressed(out / f"{serial}_{args.label}.npz", **raw)  # raw samples first, for re-analysis

    result = {
        "label": args.label,
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "serial": dev.get_info(rs.camera_info.serial_number),
        "name": dev.get_info(rs.camera_info.name),
        "firmware": dev.get_info(rs.camera_info.firmware_version),
        "seconds": args.seconds,
        "frame": "RealSense IMU axes as reported (camera optical-like: +x right, +y down, +z forward)",
        "accel": summarize("accel", *data["accel"], "m/s^2"),
        "gyro": summarize("gyro", *data["gyro"], "rad/s"),
    }
    with open(out / f"{result['serial']}.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"{result['name']} {result['serial']} fw {result['firmware']}, {args.seconds:g} s, label {args.label}")
    for name in ("accel", "gyro"):
        r = result[name]
        fmt = lambda v: "[" + ", ".join(f"{x:.3g}" for x in v) + "]"  # noqa: E731
        print(f"{name}: {r['samples']} samples, {r['rate_hz']:.1f} Hz, interval {fmt(r['interval_ms'])} ms, "
              f"gaps {r['gaps']} [{r['unit']}]")  # fmt: skip
        print(f"  mean {fmt(r['mean'])}" + (f", |mean| {r['gravity_norm']:.4f}" if name == "accel" else ""))
        print(f"  std {fmt(r['std'])}, density {fmt(r['density_per_sqrt_hz'])} /sqrt(Hz)")
        rw = r["random_walk_at_1s"]
        print(f"  Allan: at 1 s {fmt(rw) if rw else 'n/a'}, minimum (bias instability) {fmt(r['bias_instability'])}")


if __name__ == "__main__":
    main()
