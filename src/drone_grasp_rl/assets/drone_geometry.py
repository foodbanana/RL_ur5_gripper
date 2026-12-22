# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convex pieces for the drone assets built from measurements (``assets/mavic3.py``, ``assets/spry_plus.py``).

Pure Python + NumPy (no Isaac Lab): ``scripts/build_drone_usd.py`` turns every piece into the convex hull of its
points. Each piece is a visual mesh and, unless ``collide`` is False, a convex collider of the same shape, so the
simulated shape is exactly the drawn one (no decomposition at load time, the same on PhysX and Newton).

All lengths here are millimetres in the drone body frame (FLU: x forward, y left, z up). Piece kinds:

- ``stations``: cross-sections across the body, ``[(x, [(z, half_width), ...]), ...]``, mirrored in y.
- ``box``: ``center``, ``size``.
- ``cylinder``: ``center`` (x, y), ``radius``, ``z`` (bottom, top); ``radius_top`` makes a frustum.
- ``sphere``: ``center``, ``radius``.
- ``beam``: straight bar from ``p0`` to ``p1`` (x, y, z), ``width`` across in the xy plane, ``height`` at p0 / p1.
- ``disk_beam``: like ``beam`` but round (``radius`` at p0 / p1), for tubes.

``mirror_y=True`` adds the copy at -y (named ``<name>_r``; the given piece is the left one, ``<name>_l``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Piece:
    name: str
    kind: str
    params: dict
    material: str
    collide: bool = True
    mirror_y: bool = False
    link: str = "body"
    tags: tuple = field(default=())


def _circle(cx, cy, r, z, n=24):
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a), np.full(n, z)]


def _section(center, axis, side, half_w, half_h, n=0, radius=None):
    """Rectangle (or circle if ``radius``) across ``axis`` at ``center``; ``side`` = horizontal normal to the axis."""
    up = np.cross(side, axis)
    if radius is not None:
        a = np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
        return np.array([center + radius * (math.cos(t) * side + math.sin(t) * up) for t in a])
    return np.array([center + sx * half_w * side + sz * half_h * up for sx in (-1, 1) for sz in (-1, 1)])


def piece_points(p: Piece, mirror: bool = False) -> np.ndarray:
    """Points [mm] whose convex hull is the piece (the -y copy if ``mirror``)."""
    k, q = p.kind, p.params
    if k == "stations":
        pts = [(x, s * hw, z) for x, prof in q["stations"] for z, hw in prof for s in (-1, 1)]
        pts = np.array(pts, float)
    elif k == "box":
        c, s = np.array(q["center"], float), np.array(q["size"], float) / 2
        pts = np.array([c + s * np.array([i, j, k_]) for i in (-1, 1) for j in (-1, 1) for k_ in (-1, 1)])
    elif k == "cylinder":
        (cx, cy), r, (z0, z1) = q["center"], q["radius"], q["z"]
        pts = np.vstack([_circle(cx, cy, r, z0), _circle(cx, cy, q.get("radius_top", r), z1)])
    elif k == "points":
        pts = np.array(q["points"], float)
    elif k == "sphere":
        c, r = np.array(q["center"], float), q["radius"]
        u = np.linspace(0, math.pi, 9)[1:-1]
        v = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        pts = [
            c + r * np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)]) for a in u for b in v
        ]
        pts = np.vstack([pts, c + [0, 0, r], c - [0, 0, r]])
    elif k in ("beam", "disk_beam"):
        p0, p1 = np.array(q["p0"], float), np.array(q["p1"], float)
        axis = (p1 - p0) / np.linalg.norm(p1 - p0)
        horiz = np.array([axis[0], axis[1], 0.0])
        side = np.cross([0.0, 0.0, 1.0], horiz / np.linalg.norm(horiz))
        side /= np.linalg.norm(side)
        if k == "beam":
            h0, h1 = q["height"] if isinstance(q["height"], (tuple, list)) else (q["height"],) * 2
            pts = np.vstack(
                [_section(p0, axis, side, q["width"] / 2, h0 / 2), _section(p1, axis, side, q["width"] / 2, h1 / 2)]
            )
        else:
            r0, r1 = q["radius"] if isinstance(q["radius"], (tuple, list)) else (q["radius"],) * 2
            pts = np.vstack([_section(p0, axis, side, 0, 0, radius=r0), _section(p1, axis, side, 0, 0, radius=r1)])
    else:
        raise ValueError(f"unknown piece kind {k!r}")
    if mirror:
        pts = pts * np.array([1.0, -1.0, 1.0])
    return pts


def expand(pieces: list[Piece], shift=(0.0, 0.0, 0.0)) -> list[tuple[str, Piece, np.ndarray]]:
    """(name, piece, points [mm]) for every piece, the mirrored copies included, moved by ``shift`` [mm]."""
    out = []
    for p in pieces:
        if p.mirror_y:
            out.append((f"{p.name}_l", p, piece_points(p) + shift))
            out.append((f"{p.name}_r", p, piece_points(p, mirror=True) + shift))
        else:
            out.append((p.name, p, piece_points(p) + shift))
    return out


def prop_pieces(
    hubs: dict,
    radius: float,
    chord: float,
    hub_r: float,
    hub_h: float,
    yaw_deg: dict | None = None,
    tip: float = 0.0,
    profile: list | None = None,
) -> list[Piece]:
    """Two-blade propeller per motor (visual only, on the rotor link ``rotorN``): a hub and two flat blades.

    ``hubs``: {index: (x, y, z)} hub centers [mm]; ``yaw_deg``: blade direction per motor (default 0 = along x);
    ``tip`` > 0 makes a separate piece over the outer ``tip`` mm of each blade (material ``prop_tip``);
    ``profile`` [(r / radius, chord mm), ...] from the hub out shapes each blade as one piece per interval (else a
    straight ``chord`` wide bar)."""
    out = []
    for i, (mx, my, z) in hubs.items():
        a = math.radians((yaw_deg or {}).get(i, 0.0))
        d = np.array([math.cos(a), math.sin(a), 0.0])
        c = np.array([mx, my, z])
        link = f"rotor{i}"
        out.append(
            Piece(
                f"hub{i}",
                "cylinder",
                {"center": (mx, my), "radius": hub_r, "z": (z - hub_h / 2, z + hub_h / 2)},
                "prop",
                collide=False,
                link=link,
            )
        )
        side = np.array([-d[1], d[0], 0.0])
        for s, tag in ((1, "a"), (-1, "b")):
            if profile:
                for k, ((f0, w0), (f1, w1)) in enumerate(zip(profile[:-1], profile[1:], strict=True)):
                    pts = [
                        c + s * f * radius * d + e * w / 2 * side + np.array([0.0, 0.0, h])
                        for f, w in ((f0, w0), (f1, w1))
                        for e in (-1, 1)
                        for h in (-0.8, 0.8)
                    ]
                    out.append(
                        Piece(
                            f"blade{i}{tag}{k}",
                            "points",
                            {"points": [tuple(q) for q in pts]},
                            "prop",
                            collide=False,
                            link=link,
                        )  # fmt: skip
                    )
                continue
            r_in, r_out = hub_r * 0.8, radius - tip
            out.append(
                Piece(
                    f"blade{i}{tag}",
                    "beam",
                    {"p0": tuple(c + s * r_in * d), "p1": tuple(c + s * r_out * d), "width": chord, "height": 1.6},
                    "prop",
                    collide=False,
                    link=link,
                )
            )
            if tip > 0:
                out.append(
                    Piece(
                        f"tip{i}{tag}",
                        "beam",
                        {
                            "p0": tuple(c + s * r_out * d),
                            "p1": tuple(c + s * radius * d),
                            "width": chord * 0.7,
                            "height": 1.6,
                        },
                        "prop_tip",
                        collide=False,
                        link=link,
                    )
                )
    return out
