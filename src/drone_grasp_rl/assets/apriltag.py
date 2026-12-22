# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AprilTag plate on the robot base, for a later option: a drone camera that follows the base by the tag (besides
hovering). Only the plate for now (no drone camera, no detector).

Same plate and place as the Gazebo ocean sim2sim boat (vrx_ws ``ocean_sim2sim_description``, ``urdf/apriltag.xacro``,
``docs/apriltag.md``; argument names kept): tag36h11 id 0, black square 0.20 m, plate 0.25 m with one white
quiet-zone cell, 3 mm thick, collision on, on the deck behind the robot base and the IMU. On the boat the plate bottom
center is at ``wamv/base_link`` (-0.45, 0, 1.30) with the arm base at (0, 0, 1.30), so here it is given from the arm
base: (-0.45, 0, 0). On the Stewart platform it sits on the top plate (radius 0.7 m), in every version.

Grid: 10 x 10 cells = 1 white quiet zone + 1 black border + 6 x 6 data + 1 black border + 1 white quiet zone; the tag
size of AprilTag detectors (``apriltag_ros`` ``size``) is the black square, 8 of the 10 cells. Texture: OpenCV
``DICT_APRILTAG_36h11`` (the AprilTag 3 tag36h11 family), image top = parent +x (bow), image right = parent -y.
Pure Python (no Isaac Lab); :func:`write_texture` needs OpenCV.
"""

from pathlib import Path

from . import DRONE_GRASP_RL_ASSETS_DIR

APRILTAG = True
"""Author the plate on the platform (False: none; rebuild with ``scripts/build_stewart_v2_usd.py``)."""
APRILTAG_FAMILY = "tag36h11"
APRILTAG_ID = 0
APRILTAG_SIZE = 0.20
"""[m] black square edge (detector tag size); plate edge = size x 10 / 8."""
APRILTAG_THICKNESS = 0.003
"""[m] plate thickness."""
APRILTAG_XYZ_ARM_BASE = (-0.45, 0.0, 0.0)
"""[m] plate bottom center from the arm base (on the surface the arm base stands on)."""
APRILTAG_YAW = 0.0
"""[rad] about z; 0: image top = +x."""
APRILTAG_MASS = 1.0e-5
"""[kg] unknown (Gazebo needs a link mass); here the collider adds no mass, the top plate keeps its own."""

CELLS_TAG, CELLS_ALL = 8, 10
MARKERS_DIR = DRONE_GRASP_RL_ASSETS_DIR / "markers" / "apriltag"


def plate_edge(tag_size: float = APRILTAG_SIZE) -> float:
    """[m] plate edge including the white quiet zone."""
    return tag_size * CELLS_ALL / CELLS_TAG


def texture_path(tag_id: int = APRILTAG_ID) -> Path:
    return MARKERS_DIR / f"{APRILTAG_FAMILY}_{tag_id:05d}.png"


def write_texture(tag_id: int = APRILTAG_ID, px_per_cell: int = 64) -> Path:
    """Write the plate texture (tag with its white quiet zone, ``CELLS_ALL`` x ``px_per_cell`` px square) and check
    that OpenCV detects the id in it again."""
    import cv2
    import numpy as np

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if not 0 <= tag_id < len(d.bytesList):
        raise ValueError(f"tag36h11 ids are 0 .. {len(d.bytesList) - 1}")
    c = px_per_cell
    img = np.full((CELLS_ALL * c, CELLS_ALL * c), 255, np.uint8)
    img[c : c + CELLS_TAG * c, c : c + CELLS_TAG * c] = cv2.aruco.generateImageMarker(
        d, tag_id, CELLS_TAG * c, borderBits=1
    )
    _, ids, _ = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters()).detectMarkers(img)
    if ids is None or list(ids.flatten()) != [tag_id]:
        raise RuntimeError(f"self check failed: detected {ids}")
    path = texture_path(tag_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path
