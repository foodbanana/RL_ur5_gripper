# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wrist camera mount v2-RA: wrist mount v2 with a relief for a right-angle USB-C plug on the D456. Pure Python (no
Isaac Lab, no CadQuery): the CAD (``tools/cad/wrist_mount_v2_ra.py``) and the simulation assets read the same numbers.

The D456's USB-C receptacle is on its bottom face (datasheet 337029-017 Fig. 10-15), which on mount v2 looks at the
tool axis, 3.5 mm above the plate. A straight plug does not fit there (gripper bracket ~17 mm, ``link6`` ~26 mm;
see ``wrist_mount_v3_demo``, which turns the camera instead). A right-angle plug whose cable leaves sideways (along
the camera's long side, toward its outer end) does fit: v2-RA is v2 unchanged (both cameras' holes, same tab, same
camera pose) with a channel cut for the plug head and the cable, so the camera, its view and its images stay v2's.

Everything of v2 (flange side, tab, camera holes, ``camera_rear_mount_pose``) is re-exported from ``wrist_mount_v2``;
this module adds the plug envelope and the print mass of the cut part.
"""

import importlib.util
from pathlib import Path

try:
    from . import wrist_mount_v2 as _v2
except ImportError:  # loaded by file path (the CAD environment has no package)
    _spec = importlib.util.spec_from_file_location("_wrist_mount_v2", Path(__file__).with_name("wrist_mount_v2.py"))
    _v2 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_v2)

PLATE_T, RIM_H, POCKET_D, DISK_R, BORE_D = _v2.PLATE_T, _v2.RIM_H, _v2.POCKET_D, _v2.DISK_R, _v2.BORE_D
BOLT_PCD, BOLT_D, PIN_POS, PIN_D = _v2.BOLT_PCD, _v2.BOLT_D, _v2.PIN_POS, _v2.PIN_D
TILT_DEG, CAM_D, TAB_Y, TAB_MARGIN_X, BODY_CLEARANCE = (
    _v2.TILT_DEG,
    _v2.CAM_D,
    _v2.TAB_Y,
    _v2.TAB_MARGIN_X,
    _v2.BODY_CLEARANCE,
)
CAMERA_HOLES = _v2.CAMERA_HOLES
face_axes = _v2.face_axes
camera_rear_mount_pose = _v2.camera_rear_mount_pose

# --- USB-C (D456 datasheet Fig. 10-15, bottom view) and the right-angle plug ---
USB_FROM_BACK = 6.14
"""[mm] receptacle center from the back face: 26 depth - 15.8 (front -> 1/4-20 line) - 4.06 (1/4-20 -> USB line)."""
USB_FROM_CENTER = 37.01
"""[mm] receptacle center from the 1/4-20 hole (body center) toward camera -y (right seen from behind; on v2 that is
mount -x, the camera's outer end is 25 mm further)."""
RA_PLUG = {"height": 12.0, "thickness": 9.0, "behind": 7.0, "exit": 27.0}
"""[mm] right-angle plug head (left / right angled: the cable leaves along camera -y), generic and a little generous
until the cable in use is measured: height from the bottom face (toward the tool axis), thickness along camera x
(centered on the receptacle), head beyond the plug axis away from the exit (camera +y) and toward the exit (camera -y;
overmold + strain relief, to 2 mm past the camera's end). Common right-angle USB-C heads are about 7-11 mm high and
6.5-8 mm thick."""
PLUG_MASS = 0.010
"""[kg] plug head and the first centimeters of cable (generic)."""
RELIEF_CLEARANCE = 1.0
"""[mm] gap around the plug head in the cut (sides and toward the tool axis); the cut runs on past the head's exit
end to the part's edge, so the cable leaves through the same channel."""

PRINT_MASS = 0.04193
"""[kg] printed part, estimated: v2's slicer mass (42.69 g, 20 % infill) x the volume ratio (80.4 / 81.9 cm^3) from
``tools/cad/wrist_mount_v2_ra.py``; replace by the slicer estimate or the scale value of the print."""
PRINT_COM = (0.00231, 0.02985, -0.00048)
"""[m] center of mass in ``wrist_mount`` (uniform density over the CAD solid)."""
PRINT_INERTIA = (
    (3.062e-05, -8.887e-07, -7.422e-08),
    (-8.887e-07, 4.91e-05, 5.535e-07),
    (-7.422e-08, 5.535e-07, 7.882e-05),
)
"""[kg m^2] inertia about the CoM, ``wrist_mount`` axes, at :data:`PRINT_MASS` with uniform density."""


def plug_box_camera():
    """Right-angle plug head in the D456 ``rear_mount`` frame (camera upright as on v2): center [m] and size (x, y, z)
    [m] (camera axes)."""
    p = RA_PLUG
    h = CAMERA_HOLES["d456"]["body"][1] / 2
    y0, y1 = -USB_FROM_CENTER - p["exit"], -USB_FROM_CENTER + p["behind"]
    center = (USB_FROM_BACK / 1000.0, (y0 + y1) / 2000.0, -(h + p["height"] / 2) / 1000.0)
    return center, (p["thickness"] / 1000.0, (y1 - y0) / 1000.0, p["height"] / 1000.0)
