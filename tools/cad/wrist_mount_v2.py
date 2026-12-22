"""Wrist camera mount v2 (CadQuery): between the arm's tool flange and the RH-P12-RN(A) bracket; holds a D456
(2 x M4) or a D435i (2 x M3) by their rear screws, color lens on the gripper center line for either camera.

All dimensions come from ``src/drone_grasp_rl/assets/wrist_mount_v2.py`` (shared with the simulation). Coordinates =
``wrist_mount`` frame [mm]: origin at the flange face center, +z toward the gripper, +y toward the camera tab, so the
STL is used in the simulation without a transform. Built from the v1 mount script (data_collection_ur5_gripper
``cad/wrist_mount_cad.py``): same flange side and screw-hole style (clearance hole through the seat, counterbore
behind it, 1 mm x 45 deg chamfer at the robot-side entry, hole axes normal to the camera face).

Outputs (``src/drone_grasp_rl/assets/data/source/wrist_mount_v2/``):

- ``wrist_mount_v2_t<tilt>.step`` (for printing / editing), ``.stl`` (printing, simulation visual)
- ``wrist_mount_v2_collision_plate.stl``: convex plate (outline, z 0 .. 5) for the simulation collider (a convex
  hull of the full part would fill the flange pocket and bore)
- ``preview_t<tilt>.png``: part with both camera bodies

Usage (from the repository root; a separate uv environment, not the Isaac Lab one):

    uv run --project tools/cad --locked python tools/cad/wrist_mount_v2.py [--tilts 10]
"""

import argparse
import importlib.util
import math
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "src/drone_grasp_rl/assets/data/source/wrist_mount_v2"
_spec = importlib.util.spec_from_file_location("wm", REPO / "src/drone_grasp_rl/assets/wrist_mount_v2.py")
wm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wm)  # the shared numbers, without importing the package (Isaac Lab)

PLA_DENSITY = 1.24
"""[g/cm^3] solid PLA: the volume x density is an upper bound (the print has infill)."""
CAM_COLORS = {"d456": "#d9822b", "d435i": "#3aa655"}


def hull2d(pts):
    """2D convex hull (monotone chain), counter-clockwise."""
    pts = sorted(set(map(tuple, np.round(pts, 6))))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def holes():
    """(camera, x' of each hole) on the face."""
    return [(name, h["center_x"] + s * h["pitch"] / 2) for name, h in wm.CAMERA_HOLES.items() for s in (-1, 1)]


def tab_x():
    xs = [x for _, x in holes()]
    return min(xs) - wm.TAB_MARGIN_X, max(xs) + wm.TAB_MARGIN_X


def face_plane(tilt_deg):
    """Camera face (cq.Plane): origin (0, CAM_D, PLATE_T), x' = x, normal z' tilted toward the tool axis."""
    _, _, zp = wm.face_axes(tilt_deg)
    return cq.Plane(origin=(0.0, wm.CAM_D, wm.PLATE_T), xDir=(1, 0, 0), normal=zp)


def outline_pts():
    angles = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    circ = [(wm.DISK_R * math.cos(a), wm.DISK_R * math.sin(a)) for a in angles]
    (x0, x1), (y0, y1) = tab_x(), wm.TAB_Y
    return hull2d(circ + [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def collision_plate():
    return cq.Workplane("XY").polyline(outline_pts()).close().extrude(wm.PLATE_T)


def build(tilt_deg):
    (x0, x1), (y0, y1) = tab_x(), wm.TAB_Y
    top = wm.PLATE_T + 20.0  # above the tilted face everywhere on the tab
    part = cq.Workplane("XY").workplane(offset=-wm.RIM_H).polyline(outline_pts()).close().extrude(wm.RIM_H + wm.PLATE_T)
    tab = (cq.Workplane("XY").workplane(offset=-wm.RIM_H).center((x0 + x1) / 2, (y0 + y1) / 2)
           .rect(x1 - x0, y1 - y0).extrude(wm.RIM_H + top))  # fmt: skip
    part = part.union(tab)
    plane = face_plane(tilt_deg)
    # everything above the face on the tab goes, and each camera body's room (with clearance) anywhere
    above = cq.Workplane(plane).rect(400, 200).extrude(80)
    tab_column = (cq.Workplane("XY").workplane(offset=-wm.RIM_H).center((x0 + x1) / 2, (y0 + y1) / 2)
                  .rect(x1 - x0 + 0.02, y1 - y0 + 0.02).extrude(wm.RIM_H + top + 1))  # fmt: skip
    part = part.cut(above.intersect(tab_column))
    c = 2 * wm.BODY_CLEARANCE
    for h in wm.CAMERA_HOLES.values():
        w, ht, d = h["body"]
        part = part.cut(cq.Workplane(plane).center(h["center_x"], 0).rect(w + c, ht + c).extrude(d + 10))
    # flange side: pocket around the spigot, bore, bolt and pin holes
    part = part.cut(cq.Workplane("XY").workplane(offset=-wm.RIM_H).circle(wm.POCKET_D / 2).extrude(wm.RIM_H))
    part = part.cut(cq.Workplane("XY").workplane(offset=-wm.RIM_H - 1).circle(wm.BORE_D / 2)
                    .extrude(wm.RIM_H + wm.PLATE_T + 2))  # fmt: skip
    r = wm.BOLT_PCD / 2
    bolts = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in (45, 135, 225, 315)]
    for pts, dia in ((bolts, wm.BOLT_D), ([wm.PIN_POS], wm.PIN_D)):
        part = part.cut(cq.Workplane("XY").workplane(offset=-wm.RIM_H - 1).pushPoints(pts).circle(dia / 2)
                        .extrude(wm.RIM_H + wm.PLATE_T + 2))  # fmt: skip
    # camera screws: clearance hole from the face through, counterbore from `seat` behind the face, entry chamfer
    d = -plane.zDir  # face -> robot side
    for name, x in holes():
        h = wm.CAMERA_HOLES[name]
        part = part.cut(cq.Workplane(plane).workplane(offset=1).center(x, 0).circle(h["clear_d"] / 2).extrude(-60))
        part = part.cut(cq.Workplane(plane).workplane(offset=-h["seat"]).center(x, 0).circle(h["cbore_d"] / 2)
                        .extrude(-60))  # fmt: skip
        c0 = plane.toWorldCoords((x, 0.0))
        k = (-wm.RIM_H - c0.z) / d.z  # where the axis leaves the robot-side face
        p_in = c0 + d * (k - h["chamfer"])
        cone = cq.Solid.makeCone(h["cbore_d"] / 2, h["cbore_d"] / 2 + h["chamfer"] + 3.0, h["chamfer"] + 3.0, p_in, d)
        part = part.cut(cq.Workplane().add(cone))
    return part


def mass_properties(part, mass):
    """CoM [m] in ``wrist_mount`` and inertia about the CoM [kg m^2] of the part at ``mass`` with uniform density (the
    print is denser at the walls than in the infill, so the real inertia is a little larger)."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(part.val().wrapped, props)
    vol = props.Mass()  # [mm^3] at density 1
    c = props.CentreOfMass()
    m = props.MatrixOfInertia()  # about the CoM [mm^5] at density 1
    inertia = [[m.Value(i, j) * mass / vol * 1e-6 for j in (1, 2, 3)] for i in (1, 2, 3)]
    return (c.X() / 1000.0, c.Y() / 1000.0, c.Z() / 1000.0), inertia


def check_holes(part, tilt_deg):
    """Along each hole axis (0.05 mm steps): seat = material between the clearance and counterbore radii; the
    counterbore must be open from the seat to the robot side (room for the screw head)."""
    plane = face_plane(tilt_deg)
    d, side = -plane.zDir, plane.xDir
    sol = part.val()
    lines, ok = [], True
    for name, x in holes():
        h = wm.CAMERA_HOLES[name]
        c0 = plane.toWorldCoords((x, 0.0))
        r_seat = (h["clear_d"] + h["cbore_d"]) / 4
        seat = [s for s in np.arange(0.025, 30, 0.05) if sol.isInside(c0 + d * s + side * r_seat)]
        axis_open = not any(sol.isInside(c0 + d * s) for s in np.arange(0.025, 30, 0.05))
        seat_len = max(seat) + 0.025 if seat else 0.0
        head_room = (-wm.RIM_H - c0.z) / d.z - seat_len  # counterbore depth to the robot-side face
        good = abs(seat_len - h["seat"]) < 0.1 and axis_open
        ok &= good
        lines.append(f"{name} x {x:+.1f}: seat {seat_len:.2f} mm (want {h['seat']}), head room {head_room:.2f} mm, "
                     f"axis open {axis_open}")  # fmt: skip
    return ok, lines


def camera_box(name, tilt_deg):
    h = wm.CAMERA_HOLES[name]
    w, ht, d = h["body"]
    return cq.Workplane(face_plane(tilt_deg)).center(h["center_x"], 0).rect(w, ht).extrude(d)


def preview(part, tilt_deg, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    views = ((25, -60, "iso"), (0, 0, "side: from +x (tilt)"), (90, -90, "from the gripper (+z)"))
    fig = plt.figure(figsize=(15, 5))
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        objs = [(part, "#4a6fa5", 0.9)] + [(camera_box(n, tilt_deg), CAM_COLORS[n], 0.25) for n in wm.CAMERA_HOLES]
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
        ax.set_title(f"v2 tilt {tilt_deg:g} deg - {title}\norange D456, green D435i")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tilts", type=float, nargs="+", default=[wm.TILT_DEG])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tol = {"tolerance": 0.05, "angularTolerance": 0.1}
    cq.exporters.export(collision_plate(), str(OUT / "wrist_mount_v2_collision_plate.stl"), **tol)
    all_ok = True
    for t in args.tilts:
        part = build(t)
        name = f"wrist_mount_v2_t{t:g}"
        cq.exporters.export(part, str(OUT / f"{name}.step"))
        cq.exporters.export(part, str(OUT / f"{name}.stl"), **tol)
        preview(part, t, OUT / f"preview_t{t:g}.png")
        ok, lines = check_holes(part, t)
        for cam in wm.CAMERA_HOLES:  # the camera bodies must not intersect the part
            overlap = part.intersect(camera_box(cam, t)).val().Volume()
            ok &= overlap < 1e-6
            lines.append(f"{cam} body overlap {overlap:.3f} mm3")
        all_ok &= ok and part.val().isValid()
        bb = part.val().BoundingBox()
        vol = part.val().Volume() / 1000.0
        print(f"{name}: volume {vol:.1f} cm3 (solid PLA {vol * PLA_DENSITY:.0f} g, upper bound), box x {bb.xmin:.1f}"
              f"..{bb.xmax:.1f}, y {bb.ymin:.1f}..{bb.ymax:.1f}, z {bb.zmin:.1f}..{bb.zmax:.1f} mm, "
              f"valid {part.val().isValid()}")  # fmt: skip
        for line in lines:
            print("  " + line)
        com, inertia = mass_properties(part, wm.PRINT_MASS)
        print(f"  mass {wm.PRINT_MASS * 1000:.2f} g (slicer): CoM {tuple(round(v * 1000, 2) for v in com)} mm, inertia "
              f"about the CoM [kg m^2] {[[float(f'{v:.4g}') for v in row] for row in inertia]}")  # fmt: skip
        for cam in wm.CAMERA_HOLES:
            pos, _ = wm.camera_rear_mount_pose(cam, t)
            print(f"  {cam}: rear_mount at {tuple(round(v * 1000, 2) for v in pos)} mm, screws "
                  f"{wm.CAMERA_HOLES[cam]['screw']}")  # fmt: skip
    print("all checks passed" if all_ok else "CHECK FAILED")


if __name__ == "__main__":
    main()
