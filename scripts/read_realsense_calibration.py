# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read the factory calibration of the connected RealSense cameras and print the values of
``drone_grasp_rl.assets.cameras.RealSenseSpec`` (serial, color intrinsics, depth baseline and focal).

Runs without ROS, the librealsense SDK or the project environment (pyrealsense2 wheels bundle librealsense)::

    uv run --no-project --with pyrealsense2 python scripts/read_realsense_calibration.py [--width 640 --height 480]

Only reads: no option of the camera is changed. Needs read access to ``/dev/video*`` (desktop session ACL or the
``video`` group); a USB 2 connection lists fewer modes.
"""

import argparse
import datetime

import pyrealsense2 as rs


def video_profile(sensor, stream, width, height, fps):
    for p in sensor.get_stream_profiles():
        if p.stream_type() != stream or not p.is_video_stream_profile() or p.fps() != fps:
            continue
        v = p.as_video_stream_profile()
        if (v.width(), v.height()) == (width, height) and (stream != rs.stream.infrared or p.stream_index() in (1, 2)):
            return v
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    size = (args.width, args.height, args.fps)

    devices = rs.context().query_devices()
    if len(devices) == 0:
        raise SystemExit("no RealSense camera found")
    for dev in devices:
        info = {k: dev.get_info(getattr(rs.camera_info, k)) for k in ("name", "serial_number", "firmware_version")}
        usb_info = rs.camera_info.usb_type_descriptor
        usb = dev.get_info(usb_info) if dev.supports(usb_info) else "?"
        print(f"\n{info['name']}  serial {info['serial_number']}  fw {info['firmware_version']}  USB {usb}")

        color = depth = ir1 = ir2 = None
        for s in dev.query_sensors():
            color = color or video_profile(s, rs.stream.color, *size)
            depth = depth or video_profile(s, rs.stream.depth, *size)
            for p in s.get_stream_profiles():
                if p.stream_type() == rs.stream.infrared and p.stream_index() == 1:
                    ir1 = ir1 or p
                if p.stream_type() == rs.stream.infrared and p.stream_index() == 2:
                    ir2 = ir2 or p
        if color is None or depth is None:
            print(f"  no color / depth stream at {args.width}x{args.height}@{args.fps}")
            continue

        c = color.get_intrinsics()
        d = depth.get_intrinsics()
        baseline = abs(ir1.get_extrinsics_to(ir2).translation[0]) if ir1 and ir2 else float("nan")
        to_color = depth.get_extrinsics_to(color).translation
        print(f"  color {c.width}x{c.height}: model {c.model}, coeffs {[round(x, 6) for x in c.coeffs]}")
        print(f"  depth {d.width}x{d.height}: fx {d.fx:.4f} fy {d.fy:.4f} cx {d.ppx:.4f} cy {d.ppy:.4f}")
        print(f"  depth -> color translation [m]: {[round(x, 6) for x in to_color]}")
        print("  values for assets/cameras.py:")
        print(f"    fx={c.fx:.4f},\n    fy={c.fy:.4f},\n    cx={c.ppx:.4f},\n    cy={c.ppy:.4f},")
        print(f'    serial="{info["serial_number"]}",')
        print(
            f'    calibration="factory calibration, scripts/read_realsense_calibration.py '
            f'(pyrealsense2 {rs.__version__}), {datetime.date.today().isoformat()}",'
        )
        print(f"    depth=DepthModel(baseline={baseline:.5f}, focal_px={d.fx:.3f}, min_z=...),")


if __name__ == "__main__":
    main()
