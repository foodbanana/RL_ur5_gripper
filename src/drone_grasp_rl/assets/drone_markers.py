# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ArUco markers under the drones, as separate drone variants: the plain drone assets stay untouched.

``scripts/build_drone_marker_usd.py`` writes ``<drone>_aruco.usda`` next to ``<drone>.usda``: it references the plain
USD and adds, on the ``body`` link, the marker as a **sticker** stuck straight on the underside (visual only: no
collider, no mass), and a frame ``aruco_<id>_frame`` in the OpenCV marker convention. ``scripts/build_drone_sdf.py``
turns it into the Gazebo model ``<drone>_aruco``. Changing the plain drone (shape, mass, CoM) carries over, as the
variant only references it.

Marker: OpenCV ``DICT_4X4_50``, 8 x 8 cells = 1 white quiet-zone cell + 1 black border + 4 x 4 data + 1 black border +
1 white quiet-zone cell. ``paper`` is the printed square with its quiet zone; the black square is 6 of the 8 cells.

The underside is rounded across y (straight along x), so the sticker bends over it like paper does, without
stretching: :attr:`DroneMarker.section` is the underside cross-section and the sticker follows it by arc length. The
four black corners then still lie in one plane (symmetric about y = 0), a little above the sticker center. The marker
frame sits on that plane, at the center of the corners, and the detector must use the true corner rectangle:
:meth:`DroneMarker.corner_lengths` (along x the full black edge, across y its chord, a bit shorter), e.g. ``solvePnP``
with object points (-w/2, h/2, 0), (w/2, h/2, 0), (w/2, -h/2, 0), (-w/2, -h/2, 0) and ``SOLVEPNP_IPPE``.

Orientation, seen from below (the camera's view): image top = drone front (+x), image right = drone +y. The marker
frame (OpenCV: x = image right, y = image up, z out of the face toward the camera) is then x = body +y, y = body +x,
z = body -z; so w (marker x) is the chord across the body y and h (marker y) the edge along the body x.

Mavic 3: not yet. Its underside carries the downward vision cameras, the infrared sensor and the auxiliary light
(DJI manual, photos of the real drone): covering them made the real drone climb abruptly, and the metal fins between
the cameras look like a heat sink. Only a small spot in front of the light is free; the place waits for the user.
Pure Python (no Isaac Lab); :func:`write_texture` needs OpenCV.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from . import DRONE_GRASP_RL_ASSETS_DIR, spry_plus

DICTIONARY = "DICT_4X4_50"
CELLS_MARKER, CELLS_ALL = 6, 8
MARKERS_DIR = DRONE_GRASP_RL_ASSETS_DIR / "markers" / "aruco"


@dataclass(frozen=True)
class DroneMarker:
    marker_id: int
    paper: float
    """[m] printed square edge including the white quiet zone."""
    center_xy: tuple[float, float]
    """[mm] sticker center in ``body`` (x forward, y left)."""
    section: tuple[tuple[float, float], ...]
    """[mm] underside cross-section across y at the sticker, from the center outward: (|y|, ``body`` z) polyline,
    the same both sides, straight along x over the sticker. One point = a flat underside at that z."""
    thickness: float = 0.0002
    """[m] sticker (paper + adhesive); the printed face is this far below the underside."""

    @property
    def size(self) -> float:
        """[m] black square edge (flat, as printed)."""
        return self.paper * CELLS_MARKER / CELLS_ALL

    def wrap(self, s: float) -> tuple[float, float]:
        """[m] (|y|, z) of the printed face at arc length ``s`` [m] from the sticker center (across y)."""
        pts = [(y / 1000.0, z / 1000.0) for y, z in self.section]
        if len(pts) == 1:
            return s, pts[0][1] - self.thickness
        for (y0, z0), (y1, z1) in zip(pts, pts[1:], strict=False):
            seg = math.hypot(y1 - y0, z1 - z0)
            if s <= seg or (y1, z1) == pts[-1]:
                f = s / seg
                # offset along the outward (downward) normal of this segment
                ny, nz = (z1 - z0) / seg, -(y1 - y0) / seg
                return y0 + f * (y1 - y0) + self.thickness * ny, z0 + f * (z1 - z0) + self.thickness * nz
            s -= seg
        raise AssertionError

    def corner_lengths(self) -> tuple[float, float]:
        """[m] (w, h) of the black corner rectangle: w across the body y (chord over the curve), h along the body x."""
        return 2 * self.wrap(self.size / 2)[0], self.size

    def frame_xyz(self) -> tuple[float, float, float]:
        """[m] ``body`` position of the marker frame (center of the four black corners)."""
        return self.center_xy[0] / 1000.0, self.center_xy[1] / 1000.0, self.wrap(self.size / 2)[1]


def _spry_underside() -> tuple[tuple[float, float], ...]:
    """SPRY+ waist section (the model's polygon, ``spry_plus._waist_profile``) below its middle, in ``body`` z."""
    prof = spry_plus._waist_profile()
    zc = sum(spry_plus.WAIST_Z) / 2
    half = [(hw, z - spry_plus.GROUND_TO_ORIGIN) for z, hw in prof if z <= zc]
    return ((0.0, half[0][1]), *half)


MARKERS: dict[str, list[DroneMarker]] = {
    # waist underside, center (x 0 is inside the straight waist x -45..45, between the arm fillets); 22 mm above the
    # ground; flat only +-11.3 mm across, so a 4 cm sticker bends up ~3.6 mm at its edges (5 cm: ~7 mm)
    "spry_plus": [DroneMarker(marker_id=0, paper=0.04, center_xy=(0.0, 0.0), section=_spry_underside())],
}
"""Markers per drone (``assets/data/drones/<drone>/<drone>_aruco.usda``)."""


def variant_usd_path(drone: str) -> Path:
    return DRONE_GRASP_RL_ASSETS_DIR / "drones" / drone / f"{drone}_aruco.usda"


def texture_path(marker_id: int) -> Path:
    return MARKERS_DIR / f"{DICTIONARY.lower()}_{marker_id:02d}.png"


def write_texture(marker_id: int, px_per_cell: int = 64) -> Path:
    """Write the printed square (marker with its white quiet zone, ``CELLS_ALL`` x ``px_per_cell`` px) and check that
    OpenCV detects the id in it again. The same image is what to print (at ``PAPER`` edge, matte)."""
    import cv2
    import numpy as np

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    if not 0 <= marker_id < len(d.bytesList):
        raise ValueError(f"{DICTIONARY} ids are 0 .. {len(d.bytesList) - 1}")
    c = px_per_cell
    img = np.full((CELLS_ALL * c, CELLS_ALL * c), 255, np.uint8)
    img[c : c + CELLS_MARKER * c, c : c + CELLS_MARKER * c] = cv2.aruco.generateImageMarker(
        d, marker_id, CELLS_MARKER * c, borderBits=1
    )
    _, ids, _ = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters()).detectMarkers(img)
    if ids is None or list(ids.flatten()) != [marker_id]:
        raise RuntimeError(f"self check failed: detected {ids}")
    path = texture_path(marker_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path
