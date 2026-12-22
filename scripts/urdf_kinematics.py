"""Small URDF forward kinematics for the asset checks (``check_arm.py``, ``check_arm_assembly.py``): numpy only.

Not a script; imported by the check scripts from this folder.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF roll-pitch-yaw rotation (R = Rz(y) Ry(p) Rx(r))."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def axis_angle(axis, q: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * k @ k


def quat_xyzw_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def urdf_fk(urdf: Path | str, q: dict[str, float], tip: str) -> np.ndarray:
    """4x4 pose of link ``tip`` in the root link; ``q`` by joint name (revolute joints missing from it are at 0)."""
    root = ET.parse(urdf).getroot()
    joints = {j.find("child").get("link"): j for j in root.iter("joint")}
    chain, link = [], tip
    while link in joints:
        chain.append(joints[link])
        link = joints[link].find("parent").get("link")
    t = np.eye(4)
    for j in reversed(chain):
        o = j.find("origin")
        a = np.eye(4)
        a[:3, :3] = rpy_matrix(*map(float, o.get("rpy", "0 0 0").split()))
        a[:3, 3] = list(map(float, o.get("xyz", "0 0 0").split()))
        if j.get("type") == "revolute":
            b = np.eye(4)
            b[:3, :3] = axis_angle(list(map(float, j.find("axis").get("xyz").split())), q.get(j.get("name"), 0.0))
            a = a @ b
        t = t @ a
    return t


def urdf_total_mass(urdf: Path | str) -> float:
    return sum(float(m.get("value")) for m in ET.parse(urdf).getroot().iter("mass"))
