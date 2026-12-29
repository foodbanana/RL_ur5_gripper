"""Wrist camera mount v2-RA (CadQuery): wrist mount v2 with a channel for a right-angle USB-C plug on the D456.

The part is v2's (``tools/cad/wrist_mount_v2.py`` ``build``: flange side, tab, D456 and D435i holes, same camera pose)
minus one cut: the right-angle plug head under the D456's bottom-face receptacle (``RA_PLUG`` + ``RELIEF_CLEARANCE``)
and its continuation toward the camera's outer end (mount -x) to the part's edge, where the cable leaves. Numbers in
``src/drone_grasp_rl/assets/wrist_mount_v2_ra.py``. Coordinates = ``wrist_mount`` frame [mm], as v2.

Outputs (``src/drone_grasp_rl/assets/data/source/wrist_mount_v2_ra/``):

- ``wrist_mount_v2_ra_t<tilt>.step`` (for printing / editing), ``.stl`` (printing, simulation visual)
- ``wrist_mount_v2_ra_collision_plate.stl``: the convex plate collider (same as v2's)
- ``preview_t<tilt>.png``: part with the D456 body and the plug head

Usage (from the repository root; a separate uv environment, not the Isaac Lab one):

    uv run --project tools/cad --locked python tools/cad/wrist_mount_v2_ra.py
"""

import argparse
import importlib.util
from pathlib import Path

import cadquery as cq
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "src/drone_grasp_rl/assets/data/source/wrist_mount_v2_ra"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cad2 = _load("cad_wrist_mount_v2", REPO / "tools/cad/wrist_mount_v2.py")  # v2's part and checks
wm = _load("wrist_mount_v2_ra", REPO / "src/drone_grasp_rl/assets/wrist_mount_v2_ra.py")
wm2 = cad2.wm

EDGE = 130.0
"""[mm] the cut runs to this x' (past the part's edge)."""


def to_face(cx, cy, cz):
    """D456 ``rear_mount`` coordinates [mm] (camera upright, v2) -> face coordinates (x', y', z')."""
    return wm2.CAMERA_HOLES["d456"]["center_x"] + cy, cz, cx


def plug_head(tilt_deg, grow=0.0, to_edge=False):
    """Plug head (``grow`` mm larger in x', z' and toward the tool axis; ``to_edge``: on to x' = -EDGE) as a solid."""
    (cx, cy, cz), (sx, sy, sz) = wm.plug_box_camera()
    cx, cy, cz, sx, sy, sz = (v * 1000.0 for v in (cx, cy, cz, sx, sy, sz))
    x0, x1 = to_face(0, cy - sy / 2, 0)[0] - grow, to_face(0, cy + sy / 2, 0)[0] + grow
    if to_edge:
        x0 = -EDGE
    y_top = cz + sz / 2 + (1.0 if grow else 0.0)  # into the camera's room, so the cut meets the body cut
    y0, y1 = cz - sz / 2 - grow, y_top
    z0, z1 = cx - sx / 2 - grow, cx + sx / 2 + grow
    plane = cad2.face_plane(tilt_deg)
    return (cq.Workplane(plane).workplane(offset=z0).center((x0 + x1) / 2, (y0 + y1) / 2)
            .rect(x1 - x0, y1 - y0).extrude(z1 - z0))  # fmt: skip


def build(tilt_deg):
    return cad2.build(tilt_deg).cut(plug_head(tilt_deg, grow=wm.RELIEF_CLEARANCE, to_edge=True))


def preview(part, tilt_deg, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    views = ((25, -60, "iso"), (0, 0, "side: from +x (tilt)"), (90, -90, "from the gripper (+z)"))
    fig = plt.figure(figsize=(15, 5))
    objs = [(part, "#4a6fa5", 0.9), (cad2.camera_box("d456", tilt_deg), "#d9822b", 0.25),
            (plug_head(tilt_deg), "#c0392b", 0.6)]  # fmt: skip
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        for obj, col, alpha in objs:
            v, f = obj.val().tessellate(0.2)
            tri = np.array([[(p.x, p.y, p.z) for p in (v[a], v[b], v[c])] for a, b, c in f])
            ax.add_collection3d(Poly3DCollection(tri, facecolor=col, edgecolor="none", alpha=alpha))
        ax.set_xlim(-80, 80)
        ax.set_ylim(-60, 100)
        ax.set_zlim(-30, 130)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev, azim)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z (gripper)")
        ax.set_title(f"v2-RA tilt {tilt_deg:g} deg - {title}\norange D456, red right-angle USB-C plug")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tilt", type=float, default=wm2.TILT_DEG)
    t = ap.parse_args().tilt
    OUT.mkdir(parents=True, exist_ok=True)
    tol = {"tolerance": 0.05, "angularTolerance": 0.1}
    cq.exporters.export(cad2.collision_plate(), str(OUT / "wrist_mount_v2_ra_collision_plate.stl"), **tol)
    v2 = cad2.build(t)
    part = build(t)
    name = f"wrist_mount_v2_ra_t{t:g}"
    cq.exporters.export(part, str(OUT / f"{name}.step"))
    cq.exporters.export(part, str(OUT / f"{name}.stl"), **tol)
    preview(part, t, OUT / f"preview_t{t:g}.png")
    ok, lines = cad2.check_holes(part, t)
    for cam in wm2.CAMERA_HOLES:
        overlap = part.intersect(cad2.camera_box(cam, t)).val().Volume()
        ok &= overlap < 1e-6
        lines.append(f"{cam} body overlap {overlap:.3f} mm3")
    p_overlap = part.intersect(plug_head(t)).val().Volume()
    ok &= p_overlap < 1e-6
    removed = (v2.val().Volume() - part.val().Volume()) / 1000.0
    cut = plug_head(t, grow=wm.RELIEF_CLEARANCE, to_edge=True).val()
    bb_cut = v2.intersect(cq.Workplane().add(cut)).val().BoundingBox()
    lines.append(f"plug head overlap {p_overlap:.3f} mm3; cut removes {removed:.2f} cm3 at z {bb_cut.zmin:.2f}.."
                 f"{bb_cut.zmax:.2f} mm (part bottom z {-wm2.RIM_H}: {bb_cut.zmin + wm2.RIM_H:.2f} mm left under it), "
                 f"x {bb_cut.xmin:.1f}..{bb_cut.xmax:.1f}, y {bb_cut.ymin:.1f}..{bb_cut.ymax:.1f}")  # fmt: skip
    ok &= part.val().isValid() and len(part.val().Solids()) == 1
    vol, v2_vol = part.val().Volume() / 1000.0, v2.val().Volume() / 1000.0
    mass = wm2.PRINT_MASS * vol / v2_vol
    bb = part.val().BoundingBox()
    print(f"{name}: volume {vol:.1f} cm3 (v2 {v2_vol:.1f}), box x {bb.xmin:.1f}..{bb.xmax:.1f}, y {bb.ymin:.1f}.."
          f"{bb.ymax:.1f}, z {bb.zmin:.1f}..{bb.zmax:.1f} mm, valid {part.val().isValid()}, solids "
          f"{len(part.val().Solids())}")  # fmt: skip
    for line in lines:
        print("  " + line)
    com, inertia = cad2.mass_properties(part, mass)
    print(f"  print mass estimate {mass * 1000:.2f} g (v2 slicer {wm2.PRINT_MASS * 1000:.2f} g x volume ratio): CoM "
          f"{tuple(round(v * 1000, 2) for v in com)} mm, inertia about the CoM [kg m^2] "
          f"{[[float(f'{v:.4g}') for v in row] for row in inertia]}")  # fmt: skip
    print("all checks passed" if ok else "CHECK FAILED")


if __name__ == "__main__":
    main()
