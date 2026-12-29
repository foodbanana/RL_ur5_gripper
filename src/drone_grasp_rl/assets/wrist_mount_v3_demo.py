# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wrist camera mount v3_demo: between the arm's tool flange and the RH-P12-RN(A) bracket, holding the D456 by its rear
screws (2 x M4), with room for its straight USB-C cable. Pure Python (no Isaac Lab, no CadQuery): the CAD
(``tools/cad/wrist_mount_v3_demo.py``) and the simulation assets read the same numbers.

Why v3_demo: the D456 has its USB-C receptacle on the bottom face (datasheet 337029-017 Fig. 10-15). Mount v2 holds the
camera upright, so the bottom face looks at the tool axis and a straight plug runs into the gripper bracket (~17 mm)
and the arm's wrist (``link6``, ~26 mm); no cut in the mount can make room for it. v3_demo holds the D456 upside down
(rotated 180 deg about its optical axis): the bottom face, with the receptacle, looks away from the tool axis and the
plug leaves outward, clear of everything. The color lens keeps the v2 position and optical axis (on the gripper
center line, 57.5 mm from the tool axis, 10 deg tilt), so the camera sees the same scene, rotated 180 deg in the raw
image. A cradle under the plug carries it and holds its strain relief with a cable tie (the receptacle alone should
not take the cable's pull). D456 only (v2 also took a D435i).

Frame ``wrist_mount`` [mm here, m in the helpers]: origin at the tool flange face center, +z toward the gripper (tool
axis), +y toward the camera tab. Flange side: identical to v2 (ISO 9409-1-50-4-M6, see ``wrist_mount_v2``).

Camera ``rear_mount`` frame (``assets/cameras.py``) in ``wrist_mount``: origin at the camera's hole center on the
face, camera +x (lenses) = face normal (toward the gripper side, tilted toward the tool axis), camera +y (left) =
mount -x, camera +z (up) = toward the tool axis (v2: +x and away from the axis).
"""

import math

# --- flange side (as v2) ---
PLATE_T = 5.0
"""[mm] plate between the flange face (z 0) and the gripper bracket (z 5)."""
RIM_H = 6.45
"""[mm] rim around the flange spigot (z -6.45 .. 0); below the RB10 spigot height 6.5."""
POCKET_D = 63.5
DISK_R = 37.5
BORE_D = 34.0
BOLT_PCD, BOLT_D = 50.0, 6.5
PIN_POS, PIN_D = (0.0, -25.0), 6.5
"""Pin hole on the PCD opposite the camera tab (clearance for a Ø6 dowel)."""

# --- camera tab (lens pose as v2) ---
TILT_DEG = 10.0
"""Face tilted about x toward the tool axis (as v2 / v1 final mount t10)."""
CAM_D = 57.5
"""[mm] tool axis -> the hole line on the face (at z = PLATE_T)."""
TAB_Y = (49.5, 65.5)
"""[mm] tab width across the hole line (room for the M4 counterbores)."""
TAB_MARGIN_X = 9.0
"""[mm] tab beyond the outer holes."""
BODY_CLEARANCE = 2.0
"""[mm] gap around the camera body in the cut above the face."""

CAMERA = {
    "name": "d456", "center_x": -11.5, "pitch": 95.0, "clear_d": 4.5, "cbore_d": 8.0, "seat": 7.0, "chamfer": 1.0,
    "screw": "M4 x 10 (3 mm into the camera; max 4 mm)", "body": (124.0, 29.0, 26.0),
}  # fmt: skip
"""Hole center x [mm] (= body center; upside down the color lens, 11.5 mm right of center seen from behind, lands on
x = 0), pitch, clearance hole, counterbore, seat (material under the camera face before the counterbore), entry
chamfer, recommended socket head screw, body (width, height, depth) [mm]."""

# --- USB-C (D456 datasheet Fig. 10-15, bottom view) and the plug ---
USB_FROM_BACK = 6.14
"""[mm] receptacle center from the back face: 26 depth - 15.8 (front -> 1/4-20 line) - 4.06 (1/4-20 -> USB line)."""
USB_FROM_CENTER = 37.01
"""[mm] receptacle center from the 1/4-20 hole (body center) toward camera -y (right seen from behind)."""
USB_LOCK_PITCH = 15.0
"""[mm] the two M2 cable screws beside the receptacle (USB Type-C Locking Connector Specification)."""
PLUG = (24.0, 11.0, 38.0)
"""[mm] rigid plug envelope: width along camera y (a dual thumbscrew head, 15 mm pitch + screw heads), thickness
along camera x (centered on the receptacle), length from the bottom face (overmold + strain relief). Generic until
the cable in use is measured; a plain straight plug is smaller (about 12.5 x 6.5 x 30)."""
PLUG_MASS = 0.012
"""[kg] plug and the first centimeters of cable (generic; the rest of the cable hangs on the arm)."""
USB_KEEP_OUT = (PLUG[0] + 4.0, PLUG[1] + 4.0, 60.0)
"""[mm] box below the bottom face (around the receptacle) that no part may enter: the plug with 2 mm all round and
60 mm for the plug and the start of the cable bend (as the v1 third-view mount, data_collection_ur5_gripper)."""

# --- plug cradle with a cable tie ---
CRADLE_W = 20.0
"""[mm] cradle width (face x), centered under the plug."""
CRADLE_T = 5.0
"""[mm] cradle thickness below the face plane (the plug lies 0.6 mm above it)."""
CRADLE_END = 50.0
"""[mm] cradle end along face y' from the hole line (the plug envelope ends at 14.5 + 38 = 52.5)."""
TIE_SLOT = (2.6, 4.6)
"""[mm] cable tie slots (face x, face y'), for ties up to 2.5 mm x 4.5 mm (e.g. 2.5 mm or 3.6 mm wide ties)."""
TIE_SLOT_X = 7.0
"""[mm] tie slots at the plug center +- this (around the strain relief, about 8-10 mm wide)."""
TIE_SLOT_Y = 44.0
"""[mm] tie slots along face y' from the hole line (over the strain relief)."""

PRINT_MASS = 0.03997
"""[kg] printed part, estimated: v2's slicer mass (42.69 g, 20 % infill) x the volume ratio (76.6 / 81.9 cm^3) from
``tools/cad/wrist_mount_v3_demo.py``; replace by the slicer estimate or the scale value of the printed part. Without the
camera, screws and plug."""
PRINT_COM = (-0.00659, 0.03196, 0.00006)
"""[m] center of mass in ``wrist_mount`` (uniform density over the CAD solid; ``tools/cad/wrist_mount_v3_demo.py``)."""
PRINT_INERTIA = (
    (3.568e-05, -3.263e-07, -6.942e-07),
    (-3.263e-07, 3.751e-05, -4.296e-07),
    (-6.942e-07, -4.296e-07, 7.21e-05),
)
"""[kg m^2] inertia about the CoM, ``wrist_mount`` axes, at :data:`PRINT_MASS` with uniform density. Rerun the CAD
script after changing :data:`PRINT_MASS` or the geometry and copy its output here."""


def face_axes(tilt_deg: float = TILT_DEG):
    """Face frame axes in ``wrist_mount``: x' (along the hole line), y' (away from the tool axis), z' (face normal)."""
    t = math.radians(tilt_deg)
    return (1.0, 0.0, 0.0), (0.0, math.cos(t), math.sin(t)), (0.0, -math.sin(t), math.cos(t))


def camera_rear_mount_pose(tilt_deg: float = TILT_DEG):
    """Pose of the D456 ``rear_mount`` frame in ``wrist_mount``: position [m] and rotation matrix (rows)."""
    xp, yp, zp = face_axes(tilt_deg)
    pos = (CAMERA["center_x"] / 1000.0, CAM_D / 1000.0, PLATE_T / 1000.0)
    # upside down: camera x = z' (lenses), camera y = -x', camera z = -y' (toward the axis); columns of R
    cy, cz = tuple(-v for v in xp), tuple(-v for v in yp)
    rot = tuple(tuple(axis[i] for axis in (zp, cy, cz)) for i in range(3))
    return pos, rot


def usb_receptacle_face():
    """Receptacle center in face coordinates (x', y', z') [mm]: on the bottom face (y' = +body height / 2)."""
    return (CAMERA["center_x"] + USB_FROM_CENTER, CAMERA["body"][1] / 2, USB_FROM_BACK)


def plug_box_camera():
    """Plug envelope in the ``rear_mount`` frame: center [m] and size (x, y, z) [m] (camera axes)."""
    w, t, length = PLUG
    h = CAMERA["body"][1] / 2
    center = (USB_FROM_BACK / 1000.0, -USB_FROM_CENTER / 1000.0, -(h + length / 2) / 1000.0)
    return center, (t / 1000.0, w / 1000.0, length / 1000.0)
