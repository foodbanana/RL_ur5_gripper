# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DJI Mavic 3 (standard: Hasselblad main camera + telephoto, RC Pro v1.0 of 2021-10), measured shape for the assets.

Pure Python (no Isaac Lab). ``scripts/build_drone_usd.py`` builds ``assets/data/drones/mavic3/mavic3.usda`` from the
pieces below: convex colliders + a plain dark-gray visual of the same shapes.

Sources: DJI spec (unfolded 347.5 x 283 x 107.7 mm, diagonal 380.1 mm, 895 g), the user's tape / caliper measurements
and marker photos (2026-12-22), and a purchased reference mesh used to check dimensions (kept out of git; see
``assets/data/drones/mavic3/README.md``; a modified copy may serve as a local-only visual, physics stays these
pieces). Checked against each other: height 107.4 / 107.7, motor diagonal 377.7 / 380.1, body length ~200, front arm
125 / 120-130, grasp faces 52-56 / 55 mm.

Frame ``body`` (FLU) [mm here]: origin midway between the front and rear motors (x), on the center plane (y), 60 mm
above the ground plane of the front feet when the body is level (z), which is the middle height of the grasp faces.
The center of mass is set separately (``COM``).

Grasp faces: the two side faces of the lower body (battery bay) between the front arm cover and the rear arm hinge.
They are not parallel: about 1 mm wider per 10 mm up (2.5-3 deg per side) and about 1.6 deg per side wider toward the
front; 52.6 / 54.2 / 55.0 mm apart at z -18 / -2 / +10 (x = 15). A ~2 mm deep groove (panel line) runs at z -14..-8
near the rear end (x ~ -5); it is not modelled.

Resting on the ground the drone stands on its two front feet and the bottoms of the two rear motors (19 mm above the
feet plane when level), so it sits about 4.4 deg nose-up (to be checked on the real drone).
"""

from .drone_geometry import Piece, prop_pieces

SHIFT = (0.0, 0.0, 0.0)
"""The pieces are written in ``body`` already."""

MASS = 0.895
"""Total mass [kg] (DJI spec; replace by the scale value)."""
ROTOR_MASS = 0.005
"""Each rotor link (propeller + hub) [kg]; the body gets ``MASS - 4 * ROTOR_MASS``."""
COM = (0.0, 0.0, 0.005)
"""Center of mass in ``body`` [m] (None = uniform density over the colliders). Estimate until measured by
balancing: the motor centroid in x, y (a hovering quadrotor keeps its CoM close to it; uniform density would put it
38 mm ahead, but the front shell and the gimbal are large and light) and the uniform-density height in z."""

MOTORS = {0: (121.2, -161.5), 1: (-121.2, 128.2), 2: (121.2, 161.5), 3: (-121.2, -128.2)}
"""Motor axes (x, y) [mm], PX4 quad-x order: 0 front right, 1 rear left, 2 front left, 3 rear right."""
PROP_HUBS = {0: (121.2, -161.5, 9.0), 1: (-121.2, 128.2, 3.0), 2: (121.2, 161.5, 9.0), 3: (-121.2, -128.2, 3.0)}
"""Propeller hub centers [mm]: the front motors sit 6 mm higher than the rear ones."""
PROP_RADIUS = 119.5
"""DJI 9453F, 239 mm diameter."""
PROP_DISK_HEIGHT = 10.0
"""[mm] thickness of the swept-disk collider (``PROP_RADIUS``, centered on the hub): the spinning blades of the
reference mesh span hub z -4.5..+5.5."""

GRASP_X = (-30.0, 60.0)
"""Grasp faces along x [mm] (rear arm hinge .. front arm cover)."""
GRASP_Z = (-18.0, 16.0)
"""Grasp faces along z [mm] (above the bottom rounding .. below the upper shell overhang)."""
GRASP_WIDTH_MID = 54.2
"""Distance between the grasp faces at x 15, z -2 [mm]."""

FRONT_FEET = {"l": (115.7, 145.0, -60.0), "r": (115.7, -145.0, -60.0)}
"""Front foot pads (centers of the 9 mm pads, bottom) [mm]."""
REAR_SUPPORT_Z = -41.0
"""Bottom of the rear motors [mm]."""

COLORS = {"paint": (0.054, 0.060, 0.070), "arm": (0.042, 0.046, 0.046), "dark": (0.018, 0.018, 0.02),
          "prop": (0.035, 0.037, 0.046), "prop_tip": (0.49, 0.21, 0.09), "metal": (0.30, 0.30, 0.31)}  # fmt: skip
"""Linear base colors from the photos (IMG_6021/6025/6054, medians against the white desk taken as albedo 0.8): a
slightly blue dark gray body (``paint``: not ``body``, which is the link name), darker arms / motors / legs, dark
props with orange tips. Gimbal and metal by eye."""

_GRASP_REAR = (-30.0, [(-29, 15.0), (-26, 20.5), (-22, 24.5), (-18, 25.8), (16, 26.9)])
_GRASP_FRONT = (60.0, [(-29, 15.0), (-26, 22.0), (-22, 25.5), (-18, 27.1), (16, 29.8)])
_UPPER_MID = (45.0, [(16, 30.8), (22, 33.7), (26, 36.7), (30, 37.0), (34, 34.1), (38, 30.6), (42, 26.7), (45, 22.3),
                     (46.5, 10.0)])  # fmt: skip

# fmt: off
BODY = [
    Piece("grasp_body", "stations", {"stations": [_GRASP_REAR, _GRASP_FRONT]}, "paint", tags=("grasp",)),
    Piece("rear_body", "stations", {"stations": [
        _GRASP_REAR,
        (-45.0, [(-25, 21.1), (-18, 25.1), (-10, 32.0), (-2, 33.0), (6, 32.0), (14, 28.5), (18, 27.9)]),
        (-49.0, [(-21, 21.8), (-10, 26.9), (-2, 30.0), (6, 28.4), (14, 25.3), (18, 23.0)]),
        (-53.0, [(-10, 15.7), (-2, 23.3), (6, 23.4), (14, 19.5), (18, 6.0)]),
        (-55.5, [(-4, 10.0), (8, 10.0)]),
    ]}, "paint"),
    Piece("upper_rear", "stations", {"stations": [
        (-49.0, [(16, 23.0), (26, 21.2), (30, 11.0)]),
        (-45.0, [(16, 27.9), (22, 24.6), (30, 25.6), (34, 26.2), (38, 23.5), (39.5, 12.0)]),
        (-15.0, [(16, 27.2), (26, 29.2), (30, 30.2), (34, 28.3), (38, 24.9), (41, 14.0)]),
        (15.0, [(16, 28.6), (22, 30.3), (26, 32.5), (30, 34.0), (34, 31.3), (38, 27.7), (42, 24.1), (44, 10.0)]),
        _UPPER_MID,
    ]}, "paint"),
    Piece("upper_front", "stations", {"stations": [
        _UPPER_MID,
        (70.0, [(22, 39.1), (26, 39.5), (30, 39.8), (34, 39.2), (38, 38.0), (42, 35.4), (45, 28.5), (47, 15.8)]),
        (90.0, [(18, 40.7), (22, 41.1), (26, 39.9), (30, 39.9), (38, 39.0), (42, 38.0), (45, 25.7), (47, 11.0)]),
        (110.0, [(18, 33.4), (22, 36.3), (26, 39.1), (30, 39.7), (38, 38.7), (42, 37.3), (45, 18.0)]),
        (130.0, [(22, 33.9), (26, 36.6), (30, 37.4), (38, 37.4), (42, 35.5), (43, 20.0)]),
        (137.0, [(26, 31.6), (30, 33.8), (34, 33.8), (38, 31.6), (40, 15.0)]),
        (144.0, [(28, 20.0), (30, 23.0), (34, 24.2), (38, 22.7)]),
    ]}, "paint"),
    Piece("front_lower", "stations", {"stations": [
        _GRASP_FRONT,
        (80.0, [(-28, 20.8), (-22, 24.1), (-18, 25.7), (-10, 26.7), (18, 26.0)]),
        (100.0, [(-18, 11.0), (-10, 20.0), (14, 31.6), (18, 34.7)]),
    ]}, "paint"),
    Piece("gimbal_camera", "box", {"center": (129.5, 0.0, -9.5), "size": (39.0, 44.0, 39.0)}, "dark"),
    Piece("gimbal_yoke", "box", {"center": (129.0, 0.0, -10.0), "size": (20.0, 63.6, 16.0)}, "paint"),
    Piece("gimbal_mount", "box", {"center": (128.0, 0.0, 14.0), "size": (16.0, 30.0, 10.0)}, "paint"),
    Piece("front_hinge", "box", {"center": (80.0, 35.0, 9.0), "size": (19.0, 18.0, 24.0)}, "paint", mirror_y=True),
    Piece("rear_hinge", "box", {"center": (-38.5, 34.0, -9.6), "size": (30.0, 17.0, 20.8)}, "paint", mirror_y=True),
    Piece("front_arm", "beam", {"p0": (79.0, 40.0, 12.4), "p1": (114.0, 140.0, -15.0), "width": 12.0, "height": 13.4},
          "arm", mirror_y=True),
    Piece("rear_arm", "beam", {"p0": (-45.5, 46.6, -11.8), "p1": (-112.0, 118.0, -24.5), "width": 12.0,
                               "height": (16.7, 12.0)}, "arm", mirror_y=True),
    Piece("front_motor", "cylinder", {"center": (121.2, 161.5), "radius": 13.0, "z": (-20.0, 7.0)}, "arm",
          mirror_y=True),
    Piece("front_motor_cap", "cylinder",
          {"center": (121.2, 161.5), "radius": 12.0, "radius_top": 9.0, "z": (7.0, 11.7)}, "metal", mirror_y=True),
    Piece("front_motor_base", "cylinder", {"center": (121.2, 161.5), "radius": 17.0, "z": (-25.0, -12.0)}, "arm",
          mirror_y=True),
    Piece("front_leg", "points", {"points": [
        (110.5, 140.3, -20.0), (131.5, 140.3, -20.0), (110.5, 170.0, -20.0), (131.5, 170.0, -20.0),
        (120.0, 150.0, -28.0),
        (111.1, 145.0, -60.0), (120.3, 145.0, -60.0), (115.7, 140.4, -60.0), (115.7, 149.6, -60.0),
    ]}, "arm", mirror_y=True),
    Piece("rear_motor", "cylinder", {"center": (-121.2, 128.2), "radius": 13.0, "z": (-41.0, 0.0)}, "arm",
          mirror_y=True),
    Piece("rear_motor_cap", "cylinder", {"center": (-121.2, 128.2), "radius": 12.0, "radius_top": 9.0, "z": (0.0, 5.7)},
          "metal", mirror_y=True),
    Piece("rear_motor_base", "cylinder", {"center": (-121.2, 128.2), "radius": 17.0, "z": (-31.0, -20.0)}, "arm",
          mirror_y=True),
]
# fmt: on
"""Body link pieces (colliders + visual)."""

PROPS = prop_pieces(
    PROP_HUBS, PROP_RADIUS, chord=22.0, hub_r=9.0, hub_h=7.0, yaw_deg={0: 30.0, 1: -60.0, 2: -30.0, 3: 60.0}, tip=12.0
)
"""Rotor link pieces (visual only: the stopped blades of a folding propeller swing away when touched)."""
