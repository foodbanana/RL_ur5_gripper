# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SwellPro SPRY+ (waterproof, no landing legs), measured shape for the assets.

Pure Python (no Isaac Lab). ``scripts/build_drone_usd.py`` builds ``assets/data/drones/spry_plus/spry_plus.usda`` from
the pieces below: convex colliders + an orange / black visual of the same shapes. No reference mesh: everything comes
from the SwellPro spec (233.5 x 249 x 90 mm, motor diagonal 270 mm, 538 g + ~222 g battery), the user's tape /
caliper measurements and the marker photos (2026-12-22):

- caliper / tape: length 230, waist width 58 (grasp), top cap 45, arm body side -> motor 90, waist underside 22
  and top 75 above the ground (ruler, 2026-12-23; 25 before), shaft stub 15 below the pods, ground -> motor top 85 mm
- photos (scaled by the measured 85 mm height and 212 mm left-right motor spacing): motors at x +-82, y +-106 (diagonal
  268, spec 270), pods z 24..56, rear ball 50 mm, camera housing ~44 mm wide, bottom pad ~40 mm
- top photo (IMG_6052) mapped to mm by the four motor centers and averaged with its mirror image: the outline of the
  arms with their large fillets into the body and the pods (``ARM_ROWS``), pods 40 mm wide (33..45 between photos)

Not measured yet (photo estimates, +-3 mm): the waist section shape (``WAIST_EXP``), the arm heights (side view), the
pods, the camera housing, the pad.
The propellers were off in the photos; the visual uses 2-blade 152 mm props on top of the motors (to be checked).

Frame ``body`` (FLU) [mm here]: origin midway between the motors (x, y), 49 mm above the ground the drone stands on
(z), the middle height of the waist. The pieces below are written with z measured from that ground (``SHIFT`` moves
them). Resting, the drone stands on the four shaft stubs (and the bottom pad, 1 mm above the ground).

Grasp: the straight part of the waist between the arm fillets (x -20..12, centered 4 mm behind the motor center)
is 58 mm wide at its widest (z ~48.5 from the ground). The sides have no flat face: a superellipse section
(``WAIST_EXP``), within 1 mm of the full width for z 39..58 and curving into the top and the underside. Outside it
the sides curve out into the arms (top view: 2 mm wider at x -25 / +15, 8 mm at -35 / +25).
"""

from .drone_geometry import Piece, prop_pieces

POD_RADIUS = 20.0
"""[mm] the orange motor pods (top photo 20.5..23 incl. the arm flare, side photo ~19)."""

GROUND_TO_ORIGIN = 49.0
"""[mm] origin above the ground when resting on the stubs."""
SHIFT = (0.0, 0.0, -GROUND_TO_ORIGIN)
"""Moves the pieces (z from the ground) into ``body``."""

MASS = 0.758
"""Total mass [kg] (spec 538 g + ~222 g battery; replace by the scale value)."""
ROTOR_MASS = 0.004
"""Each rotor link (propeller + hub) [kg]; the body gets ``MASS - 4 * ROTOR_MASS``."""
COM = (0.0, 0.0, -0.004)
"""Center of mass in ``body`` [m] (None = uniform density over the colliders). Estimate until measured by
balancing: the motor centroid in x, y (a hovering quadrotor keeps its CoM close to it; uniform density gives
(-1.4, 0, -4.5) mm) and the uniform-density height in z."""

MOTORS = {0: (82.0, -106.0), 1: (-82.0, 106.0), 2: (82.0, 106.0), 3: (-82.0, -106.0)}
"""Motor axes (x, y) [mm], PX4 quad-x order: 0 front right, 1 rear left, 2 front left, 3 rear right."""
PROP_HUBS = {i: (x, y, 80.0 - GROUND_TO_ORIGIN) for i, (x, y) in MOTORS.items()}
"""Propeller hub centers in ``body`` [mm] (on the black motor caps; estimate)."""
PROP_RADIUS = 76.2
"""DALPROP 6045 / 6045R (read off the blades by the user): 6 inch (152.4 mm) diameter, 4.5 inch pitch; R turns the
other way. Smoky translucent black. Front and rear disks are 164 mm apart, 11 mm clear."""
PROP_PROFILE = [(0.08, 7.0), (0.2, 8.0), (0.35, 12.0), (0.55, 15.0), (0.75, 14.5), (0.9, 10.0), (1.0, 3.0)]
"""Blade outline ``(r / PROP_RADIUS, chord mm)``: narrow neck at the 13 mm hub, widest ~15 mm at 55-75 % of the
radius, pointed tip (photo of the four props, ``outputs/drone_photos/spry+_drone_propeller``; flat, no twist)."""
PROP_DISK_HEIGHT = 10.0
"""[mm] thickness of the swept-disk collider (``PROP_RADIUS``, centered on the hub; estimate until the side photo)."""

GRASP_X = (-20.0, 12.0)
"""Straight part of the waist along x [mm] (within 1 mm of the 58 mm width; the arm fillets start outside)."""
GRASP_Z = (39.0 - GROUND_TO_ORIGIN, 58.0 - GROUND_TO_ORIGIN)
"""Where the waist is within 1 mm of its full width along z [mm] (the sides are curved, widest at z ~48.5 from the
ground, i.e. -0.5 in ``body``)."""
GRASP_WIDTH_MID = 58.0
"""Waist width (caliper) [mm]."""

COLORS = {"paint": (0.39, 0.042, 0.018), "dark": (0.02, 0.02, 0.022), "metal": (0.30, 0.30, 0.31),
          "glass": (0.01, 0.01, 0.012), "prop": (0.02, 0.02, 0.022, 0.8)}  # fmt: skip
"""Linear base colors: the orange body (``paint``: not ``body``, which is the link name) from the photos
(IMG_6038/6039/6052/6070, medians against the white desk taken as albedo 0.8), the rest by eye. A 4th value is
the opacity (the props are smoky translucent)."""

WAIST_Z = (22.0, 75.0)
"""[mm from the ground] underside and top of the waist at its middle (ruler, the user, 2026-12-23; +-1..2 mm)."""
WAIST_EXP = 3.0
"""Exponent of the waist cross-section, a superellipse |y/29|^n + |(z - zc)/26.5|^n = 1: the side photo (IMG_6041;
camera at body height) shows no flat face, only a near-vertical band of ~15 mm in the middle that curves gradually
into the top and the underside. n = 3 gives that band (slope < 0.1 for z 40.5..56.5; 1.1 mm narrower 1 cm above /
below the middle, 5 mm narrower 1 cm from the underside). To be checked with caliper widths at a few heights."""


def _waist_profile(n: float = WAIST_EXP) -> list:
    """(z, half width) [mm] of the superellipse section, the top and the underside closed by a narrower flat."""
    z0, z1 = WAIST_Z
    zc, b, a = (z0 + z1) / 2, (z1 - z0) / 2, GRASP_WIDTH_MID / 2
    prof = [(zc + t * b, round(a * (1 - abs(t) ** n) ** (1 / n), 2))
            for t in (-0.96, -0.9, -0.8, -0.65, -0.45, 0.0, 0.45, 0.65, 0.8, 0.9, 0.96)]  # fmt: skip
    cap = round(0.8 * prof[0][1], 2)
    return [(z0, cap)] + prof + [(z1, cap)]


_WAIST = _waist_profile()

# fmt: off
BODY = [
    Piece("waist", "stations", {"stations": [(-45.0, _WAIST), (45.0, _WAIST)]}, "paint", tags=("grasp",)),
    Piece("rear_junction", "stations", {"stations": [
        (-45.0, _WAIST),
        (-62.0, [(22, 18.0), (30, 27.0), (65, 27.0), (72, 18.0)]),
        (-75.0, [(25, 14.0), (37, 22.0), (60, 22.0), (70, 14.0)]),
    ]}, "paint"),
    Piece("rear_ball", "sphere", {"center": (-88.0, 0.0, 46.0), "radius": 26.0}, "paint"),
    Piece("antenna", "cylinder", {"center": (-88.0, 0.0), "radius": 3.5, "z": (68.0, 86.0)}, "dark"),
    Piece("pad_stem", "cylinder", {"center": (-88.0, 0.0), "radius": 4.5, "z": (12.0, 24.0)}, "paint"),
    Piece("bottom_pad", "cylinder", {"center": (-88.0, 0.0), "radius": 20.0, "z": (1.0, 14.0)}, "paint"),
    Piece("front_junction", "stations", {"stations": [
        (45.0, _WAIST),
        (62.0, [(22, 21.0), (27, 24.0), (67, 24.0), (75, 20.0)]),
    ]}, "paint"),
    Piece("camera_housing", "stations", {"stations": [
        (62.0, [(22, 16.0), (28, 22.0), (64, 22.0), (70, 16.0)]),
        (112.0, [(22, 16.0), (28, 22.0), (64, 22.0), (70, 16.0)]),
        (118.0, [(26, 14.0), (32, 18.0), (60, 18.0), (66, 14.0)]),
    ]}, "paint"),
    # the orange shell covers the housing; only the front from x 105 is black (top photo IMG_6070): a visual skin 0.4 mm
    # over the collider
    Piece("camera_front", "stations", {"stations": [
        (105.0, [(21.6, 16.4), (27.6, 22.4), (64.4, 22.4), (70.4, 16.4)]),
        (112.0, [(21.6, 16.4), (27.6, 22.4), (64.4, 22.4), (70.4, 16.4)]),
        (118.4, [(25.6, 14.4), (31.6, 18.4), (60.4, 18.4), (66.4, 14.4)]),
    ]}, "dark", collide=False),
    Piece("camera_window", "box", {"center": (118.7, 0.0, 47.0), "size": (0.6, 24.0, 24.0)}, "glass", collide=False),
    Piece("front_pod", "cylinder", {"center": (82.0, 106.0), "radius": POD_RADIUS, "z": (24.0, 56.0)}, "paint",
          mirror_y=True),
    Piece("rear_pod", "cylinder", {"center": (-82.0, 106.0), "radius": POD_RADIUS, "z": (24.0, 56.0)}, "paint",
          mirror_y=True),
]
# fmt: on
"""Body link pieces (colliders + visual), z from the ground."""

ARM_ROWS = {
    "front": [(25, 12.0, 71.5), (30, 12.0, 63.5), (35, 23.5, 60.5), (49, 37.0, 62.5), (83, 54.0, 77.5),
              (92, 53.5, 82.0), (100, 51.5, 82.0), (108, 53.0, 82.0), (116, 61.5, 82.0)],
    "rear": [(25, -89.5, -20.0), (29, -86.5, -20.0), (33, -84.0, -33.5), (42, -82.0, -46.5), (63, -84.5, -60.0),
             (84, -92.0, -67.5), (92, -96.5, -68.0)],
}  # fmt: skip
"""Top-view outline of the left arms, ``(y, x_min, x_max)`` [mm] rows from the top photo (simplified to 1.5 mm):
the fillets into the waist (x_min 12 / x_max -20 below y 30 is the end of the waist's straight part), into the front
junction / rear ball, and the flare into the pods (the front arms wrap the inner side of the pods)."""


def _arm_z(y: float) -> tuple[float, float]:
    """(bottom, top) of an arm row [mm from the ground]: from the waist (y 30: 22..72) to the pods (y 92: 24..56).

    The side photos show a nearly flat underside from pod to pod and the top rising from the pods into the body."""
    t = min(max((y - 30.0) / 62.0, 0.0), 1.0)
    return 22.0 + 2.0 * t, 72.0 - 16.0 * t


def _arm_row(y: float, x0: float, x1: float, c: float = 6.0) -> list:
    """Section of an arm row: the rectangle from ``_arm_z`` with ``c`` mm chamfers on the four long edges."""
    zb, zt = _arm_z(y)
    return [(x0 + c, y, zt), (x1 - c, y, zt), (x0, y, zt - c), (x1, y, zt - c),
            (x0, y, zb + c), (x1, y, zb + c), (x0 + c, y, zb), (x1 - c, y, zb)]  # fmt: skip


BODY += [
    Piece(f"{side}_arm{i}", "points", {"points": _arm_row(*a) + _arm_row(*b)}, "paint", mirror_y=True)
    for side, rows in ARM_ROWS.items()
    for i, (a, b) in enumerate(zip(rows[:-1], rows[1:], strict=True))
]

for _name, (_x, _y) in (("front", (82.0, 106.0)), ("rear", (-82.0, 106.0))):
    BODY += [
        Piece(
            f"{_name}_motor_cap",
            "cylinder",
            {"center": (_x, _y), "radius": 11.0, "radius_top": 5.0, "z": (56.0, 85.0)},
            "dark",
            mirror_y=True,
        ),
        Piece(
            f"{_name}_motor_ring",
            "cylinder",
            {"center": (_x, _y), "radius": 14.0, "z": (13.0, 24.0)},
            "dark",
            mirror_y=True,
        ),
        Piece(
            f"{_name}_stub", "cylinder", {"center": (_x, _y), "radius": 4.5, "z": (0.0, 13.0)}, "metal", mirror_y=True
        ),
    ]

PROPS = prop_pieces(
    {i: (x, y, z + GROUND_TO_ORIGIN) for i, (x, y, z) in PROP_HUBS.items()},
    PROP_RADIUS,
    chord=15.0,
    hub_r=6.5,
    hub_h=6.5,
    yaw_deg={0: 20.0, 1: 20.0, 2: -20.0, 3: -20.0},
    profile=PROP_PROFILE,
)
"""Rotor link pieces (visual only), z from the ground like ``BODY``."""
