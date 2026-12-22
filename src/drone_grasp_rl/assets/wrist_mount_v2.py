# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wrist camera mount v2: between the arm's tool flange and the RH-P12-RN(A) bracket, holding a D456 or a D435i
by their rear screws (4 holes: 2 x M4 for the D456, 2 x M3 for the D435i). Pure Python (no Isaac Lab, no CadQuery):
the CAD (``tools/cad/wrist_mount_v2.py``) and the simulation assets read the same numbers.

Frame ``wrist_mount`` [mm here, m in the helpers]: origin at the tool flange face center, +z toward the gripper (tool
axis), +y toward the camera tab. Flange side: ISO 9409-1-50-4-M6 (UR5 and RB10 alike; RB10 manual Appendix C:
Ø63 spigot 6.5 mm high, PCD 50, 4 x M6 at 45 deg, Ø6 pin on the PCD between two bolts), the mating geometry measured
on the v1 mount (data_collection_ur5_gripper ``cad/wrist_mount_cad.py``).

Camera tab: both cameras rest their back face on the same tilted face; their color lenses sit on the gripper
center line (x = 0). Camera ``rear_mount`` frame (``assets/cameras.py``) in ``wrist_mount``: origin at the camera's
hole center on the face, camera +x (lenses) = face normal (toward the gripper side, tilted toward the tool axis),
camera +y (left) = mount +x, camera +z (up) = away from the tool axis.
"""

import math

# --- flange side (v1 mount, measured) ---
PLATE_T = 5.0
"""[mm] plate between the flange face (z 0) and the gripper bracket (z 5)."""
RIM_H = 6.45
"""[mm] rim around the flange spigot (z -6.45 .. 0); below the RB10 spigot height 6.5, so the plate bears on the
spigot face."""
POCKET_D = 63.5
DISK_R = 37.5
BORE_D = 34.0
BOLT_PCD, BOLT_D = 50.0, 6.5
PIN_POS, PIN_D = (0.0, -25.0), 6.5
"""Pin hole on the PCD opposite the camera tab (clearance for a Ø6 dowel)."""

# --- camera tab ---
TILT_DEG = 10.0
"""Face tilted about x toward the tool axis (v1 final mount t10)."""
CAM_D = 57.5
"""[mm] tool axis -> the hole line on the face (at z = PLATE_T)."""
TAB_Y = (49.5, 65.5)
"""[mm] tab width across the hole line (v1: 50.4 .. 63.4; wider for the M4 counterbores)."""
TAB_MARGIN_X = 9.0
"""[mm] tab beyond the outermost holes."""
BODY_CLEARANCE = 2.0
"""[mm] gap around each camera body in the cut above the face."""

PRINT_MASS = 0.04269
"""[kg] printed part as sliced for the print, 20 % infill (slicer estimate for ``wrist_mount_v2_t10``; replace by the
scale value of the printed part). Without the camera and screws."""
PRINT_COM = (0.00160, 0.02995, -0.00041)
"""[m] center of mass in ``wrist_mount`` (uniform density over the CAD solid; from ``tools/cad/wrist_mount_v2.py``)."""
PRINT_INERTIA = (
    (3.066e-05, -7.261e-07, 4.128e-08),
    (-7.261e-07, 5.042e-05, 5.376e-07),
    (4.128e-08, 5.376e-07, 8.016e-05),
)
"""[kg m^2] inertia about the CoM, ``wrist_mount`` axes, at :data:`PRINT_MASS` with uniform density (the print is
denser at the walls than in the infill, so the real values are a little larger). Rerun the CAD script after changing
:data:`PRINT_MASS` or the geometry and copy its output here."""

CAMERA_HOLES = {
    # lens on x = 0: hole center = -(color lens offset along camera +y), D400 datasheet / realsense2_description
    "d435i": {"center_x": -32.5, "pitch": 45.0, "clear_d": 3.4, "cbore_d": 5.8, "seat": 6.0, "chamfer": 1.0,
              "screw": "M3 x 8 (2 mm into the camera; max 3 mm)", "body": (90.0, 25.0, 25.05)},
    "d456": {"center_x": 11.5, "pitch": 95.0, "clear_d": 4.5, "cbore_d": 8.0, "seat": 7.0, "chamfer": 1.0,
             "screw": "M4 x 10 (3 mm into the camera; max 4 mm)", "body": (124.0, 29.0, 26.0)},
}  # fmt: skip
"""Per camera: hole center x [mm], pitch, clearance hole, counterbore, seat (material under the camera face before
the counterbore), entry chamfer, recommended socket head screw, body (width, height, depth) [mm]."""


def face_axes(tilt_deg: float = TILT_DEG):
    """Face frame axes in ``wrist_mount``: x' (along the hole line), y' (away from the tool axis), z' (face normal)."""
    t = math.radians(tilt_deg)
    return (1.0, 0.0, 0.0), (0.0, math.cos(t), math.sin(t)), (0.0, -math.sin(t), math.cos(t))


def camera_rear_mount_pose(name: str, tilt_deg: float = TILT_DEG):
    """Pose of a camera's ``rear_mount`` frame in ``wrist_mount``: position [m] and rotation matrix (rows)."""
    xp, yp, zp = face_axes(tilt_deg)
    pos = (CAMERA_HOLES[name]["center_x"] / 1000.0, CAM_D / 1000.0, PLATE_T / 1000.0)
    # camera x = z' (lenses), camera y = x' (= mount +x), camera z = y' (away from the axis); columns of R
    rot = tuple(tuple(axis[i] for axis in (zp, xp, yp)) for i in range(3))
    return pos, rot
