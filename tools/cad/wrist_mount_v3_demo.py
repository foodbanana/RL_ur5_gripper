"""Wrist camera mount v3_demo (CadQuery): between the arm's tool flange and the RH-P12-RN(A) bracket; holds the D456
upside down by its rear screws (2 x M4) so its bottom-face USB-C receptacle looks away from the tool axis, with a
cradle and a cable tie for the straight plug.

All dimensions come from ``src/drone_grasp_rl/assets/wrist_mount_v3_demo.py`` (shared with the simulation).
Coordinates = ``wrist_mount`` frame [mm]: origin at the flange face center, +z toward the gripper, +y toward the
camera tab, so the STL is used in the simulation without a transform. Flange side, tab and hole style as v2
(``tools/cad/wrist_mount_v2.py``); new: one camera (D456), its body room mirrored (upside down), the plug cradle with
two tie slots, and the USB keep-out check.

Outputs (``src/drone_grasp_rl/assets/data/source/wrist_mount_v3_demo/``):

- ``wrist_mount_v3_demo_t<tilt>.step`` (for printing / editing), ``.stl`` (printing, simulation visual)
- ``wrist_mount_v3_demo_collision_plate.stl``: convex plate (outline, z 0 .. 5) and
  ``wrist_mount_v3_demo_collision_cradle.stl`` (the cradle block without its slots) for the simulation colliders
- ``preview_t<tilt>.png``: part with the camera body and the plug envelope

Usage (from the repository root; a separate uv environment, not the Isaac Lab one):

    uv run --project tools/cad --locked python tools/cad/wrist_mount_v3_demo.py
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
OUT = REPO / "src/drone_grasp_rl/assets/data/source/wrist_mount_v3_demo"
V2_STEP = REPO / "src/drone_grasp_rl/assets/data/source/wrist_mount_v2/wrist_mount_v2_t10.step"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / f"src/drone_grasp_rl/assets/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # the shared numbers, without importing the package (Isaac Lab)
    return mod


wm = _load("wrist_mount_v3_demo")
wm2 = _load("wrist_mount_v2")  # only for the print mass estimate (same printer settings, scaled by volume)

PLA_DENSITY = 1.24
"""[g/cm^3] solid PLA: the volume x density is an upper bound (the print has infill)."""
KEEP_OUT_ABOVE = 0.3
"""[mm] the keep-out box starts this far above the face plane: the cradle under the plug is the one part meant to be
close to it (the plug envelope's underside is 0.64 mm above the face plane)."""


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
    """x' of the two camera holes on the face."""
    c = wm.CAMERA
    return [c["center_x"] + s * c["pitch"] / 2 for s in (-1, 1)]


def tab_x():
    xs = holes()
    return min(xs) - wm.TAB_MARGIN_X, max(xs) + wm.TAB_MARGIN_X


def face_plane(tilt_deg):
    """Camera face (cq.Plane): origin (0, CAM_D, PLATE_T), x' = x, normal z' tilted toward the tool axis; its local
    y is y' (away from the tool axis)."""
    _, _, zp = wm.face_axes(tilt_deg)
    return cq.Plane(origin=(0.0, wm.CAM_D, wm.PLATE_T), xDir=(1, 0, 0), normal=zp)


def outline_pts():
    angles = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    circ = [(wm.DISK_R * math.cos(a), wm.DISK_R * math.sin(a)) for a in angles]
    (x0, x1), (y0, y1) = tab_x(), wm.TAB_Y
    return hull2d(circ + [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def collision_plate():
    return cq.Workplane("XY").polyline(outline_pts()).close().extrude(wm.PLATE_T)


def cradle_block(tilt_deg):
    """Cradle under the plug: from inside the tab (y' 4) to ``CRADLE_END``, ``CRADLE_T`` below the face plane."""
    ux, _, _ = wm.usb_receptacle_face()
    y0 = 4.0
    return (cq.Workplane(face_plane(tilt_deg)).center(ux, (y0 + wm.CRADLE_END) / 2)
            .rect(wm.CRADLE_W, wm.CRADLE_END - y0).extrude(-wm.CRADLE_T))  # fmt: skip


def build(tilt_deg):
    (x0, x1), (y0, y1) = tab_x(), wm.TAB_Y
    top = wm.PLATE_T + 20.0  # above the tilted face everywhere on the tab
    part = cq.Workplane("XY").workplane(offset=-wm.RIM_H).polyline(outline_pts()).close().extrude(wm.RIM_H + wm.PLATE_T)
    tab = (cq.Workplane("XY").workplane(offset=-wm.RIM_H).center((x0 + x1) / 2, (y0 + y1) / 2)
           .rect(x1 - x0, y1 - y0).extrude(wm.RIM_H + top))  # fmt: skip
    part = part.union(tab)
    plane = face_plane(tilt_deg)
    # everything above the face on the tab goes, and the camera body's room (with clearance) anywhere
    above = cq.Workplane(plane).rect(400, 200).extrude(80)
    tab_column = (cq.Workplane("XY").workplane(offset=-wm.RIM_H).center((x0 + x1) / 2, (y0 + y1) / 2)
                  .rect(x1 - x0 + 0.02, y1 - y0 + 0.02).extrude(wm.RIM_H + top + 1))  # fmt: skip
    part = part.cut(above.intersect(tab_column))
    c = 2 * wm.BODY_CLEARANCE
    w, ht, d = wm.CAMERA["body"]
    part = part.cut(cq.Workplane(plane).center(wm.CAMERA["center_x"], 0).rect(w + c, ht + c).extrude(d + 10))
    # plug cradle (below the face plane, so the cuts above leave it) with two tie slots
    ux, _, _ = wm.usb_receptacle_face()
    part = part.union(cradle_block(tilt_deg))
    sx, sy = wm.TIE_SLOT
    slots = [(ux + s * wm.TIE_SLOT_X, wm.TIE_SLOT_Y) for s in (-1, 1)]
    part = part.cut(cq.Workplane(plane).workplane(offset=1).pushPoints(slots).rect(sx, sy).extrude(-(wm.CRADLE_T + 2)))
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
    h = wm.CAMERA
    dvec = -plane.zDir  # face -> robot side
    for x in holes():
        part = part.cut(cq.Workplane(plane).workplane(offset=1).center(x, 0).circle(h["clear_d"] / 2).extrude(-60))
        part = part.cut(cq.Workplane(plane).workplane(offset=-h["seat"]).center(x, 0).circle(h["cbore_d"] / 2)
                        .extrude(-60))  # fmt: skip
        c0 = plane.toWorldCoords((x, 0.0))
        k = (-wm.RIM_H - c0.z) / dvec.z  # where the axis leaves the robot-side face
        p_in = c0 + dvec * (k - h["chamfer"])
        cone = cq.Solid.makeCone(h["cbore_d"] / 2, h["cbore_d"] / 2 + h["chamfer"] + 3.0, h["chamfer"] + 3.0, p_in,
                                 dvec)  # fmt: skip
        part = part.cut(cq.Workplane().add(cone))
    return part


def volume_props(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props)
    return props


def mass_properties(part, mass):
    """CoM [m] in ``wrist_mount`` and inertia about the CoM [kg m^2] of the part at ``mass`` with uniform density (the
    print is denser at the walls than in the infill, so the real inertia is a little larger)."""
    props = volume_props(part.val())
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
    h = wm.CAMERA
    lines, ok = [], True
    for x in holes():
        c0 = plane.toWorldCoords((x, 0.0))
        r_seat = (h["clear_d"] + h["cbore_d"]) / 4
        seat = [s for s in np.arange(0.025, 30, 0.05) if sol.isInside(c0 + d * s + side * r_seat)]
        axis_open = not any(sol.isInside(c0 + d * s) for s in np.arange(0.025, 30, 0.05))
        seat_len = max(seat) + 0.025 if seat else 0.0
        head_room = (-wm.RIM_H - c0.z) / d.z - seat_len  # counterbore depth to the robot-side face
        good = abs(seat_len - h["seat"]) < 0.1 and axis_open
        ok &= good
        lines.append(f"hole x {x:+.1f}: seat {seat_len:.2f} mm (want {h['seat']}), head room {head_room:.2f} mm, "
                     f"axis open {axis_open}")  # fmt: skip
    return ok, lines


def camera_box(tilt_deg):
    w, ht, d = wm.CAMERA["body"]
    return cq.Workplane(face_plane(tilt_deg)).center(wm.CAMERA["center_x"], 0).rect(w, ht).extrude(d)


def plug_box(tilt_deg, grow=0.0, length=None, z_min=None):
    """Plug envelope (or the keep-out: grown by ``grow`` in x' and z', ``length`` from the bottom face, cut at
    ``z_min`` above the face plane) as a solid in ``wrist_mount``."""
    ux, uy, uz = wm.usb_receptacle_face()
    w, t, plug_len = wm.PLUG
    length = plug_len if length is None else length
    z0, z1 = uz - t / 2 - grow, uz + t / 2 + grow
    if z_min is not None:
        z0 = max(z0, z_min)
    return (cq.Workplane(face_plane(tilt_deg)).workplane(offset=z0).center(ux, uy + length / 2)
            .rect(w + 2 * grow, length).extrude(z1 - z0))  # fmt: skip


def preview(part, tilt_deg, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    views = ((25, -60, "iso"), (0, 0, "side: from +x (tilt)"), (90, -90, "from the gripper (+z)"))
    fig = plt.figure(figsize=(15, 5))
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        objs = [(part, "#4a6fa5", 0.9), (camera_box(tilt_deg), "#d9822b", 0.25), (plug_box(tilt_deg), "#c0392b", 0.5)]
        for obj, col, alpha in objs:
            v, f = obj.val().tessellate(0.2)
            tri = np.array([[(p.x, p.y, p.z) for p in (v[a], v[b], v[c])] for a, b, c in f])
            ax.add_collection3d(Poly3DCollection(tri, facecolor=col, edgecolor="none", alpha=alpha))
        ax.set_xlim(-90, 90)
        ax.set_ylim(-60, 120)
        ax.set_zlim(-40, 140)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev, azim)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z (gripper)")
        ax.set_title(f"v3_demo tilt {tilt_deg:g} deg - {title}\norange D456 (upside down), red USB-C plug")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tilt", type=float, default=wm.TILT_DEG)
    args = ap.parse_args()
    t = args.tilt
    OUT.mkdir(parents=True, exist_ok=True)
    tol = {"tolerance": 0.05, "angularTolerance": 0.1}
    cq.exporters.export(collision_plate(), str(OUT / "wrist_mount_v3_demo_collision_plate.stl"), **tol)
    cq.exporters.export(cradle_block(t), str(OUT / "wrist_mount_v3_demo_collision_cradle.stl"), **tol)
    part = build(t)
    name = f"wrist_mount_v3_demo_t{t:g}"
    cq.exporters.export(part, str(OUT / f"{name}.step"))
    cq.exporters.export(part, str(OUT / f"{name}.stl"), **tol)
    preview(part, t, OUT / f"preview_t{t:g}.png")
    ok, lines = check_holes(part, t)
    overlap = part.intersect(camera_box(t)).val().Volume()
    ok &= overlap < 1e-6
    lines.append(f"camera body overlap {overlap:.3f} mm3")
    keep = plug_box(t, grow=2.0, length=wm.USB_KEEP_OUT[2], z_min=KEEP_OUT_ABOVE)
    k_overlap = part.intersect(keep).val().Volume()
    ok &= k_overlap < 1e-6
    lines.append(f"USB keep-out ({wm.USB_KEEP_OUT[0]:g} x {wm.USB_KEEP_OUT[2]:g} mm, from {KEEP_OUT_ABOVE} mm above "
                 f"the face) overlap {k_overlap:.3f} mm3")  # fmt: skip
    p_overlap = part.intersect(plug_box(t)).val().Volume()
    ok &= p_overlap < 1e-6
    ux, uy, uz = wm.usb_receptacle_face()
    gap = uz - wm.PLUG[1] / 2
    lines.append(f"plug envelope overlap {p_overlap:.3f} mm3; plug underside {gap:.2f} mm above the cradle; cradle "
                 f"{wm.CRADLE_W:g} x {wm.CRADLE_END - 4:g} x {wm.CRADLE_T:g} mm under y' {uy:.1f} .. "
                 f"{uy + wm.PLUG[2]:.1f} of the plug")  # fmt: skip
    ok &= part.val().isValid() and len(part.val().Solids()) == 1
    bb = part.val().BoundingBox()
    vol = part.val().Volume() / 1000.0
    v2_vol = cq.importers.importStep(str(V2_STEP)).val().Volume() / 1000.0
    mass = wm2.PRINT_MASS * vol / v2_vol
    print(f"{name}: volume {vol:.1f} cm3 (v2 {v2_vol:.1f}; solid PLA {vol * PLA_DENSITY:.0f} g, upper bound), box x "
          f"{bb.xmin:.1f}..{bb.xmax:.1f}, y {bb.ymin:.1f}..{bb.ymax:.1f}, z {bb.zmin:.1f}..{bb.zmax:.1f} mm, valid "
          f"{part.val().isValid()}, solids {len(part.val().Solids())}")  # fmt: skip
    for line in lines:
        print("  " + line)
    com, inertia = mass_properties(part, mass)
    print(f"  print mass estimate {mass * 1000:.2f} g (v2 slicer {wm2.PRINT_MASS * 1000:.2f} g x volume ratio): CoM "
          f"{tuple(round(v * 1000, 2) for v in com)} mm, inertia about the CoM [kg m^2] "
          f"{[[float(f'{v:.4g}') for v in row] for row in inertia]}")  # fmt: skip
    pos, _ = wm.camera_rear_mount_pose(t)
    print(
        f"  d456: rear_mount at {tuple(round(v * 1000, 2) for v in pos)} mm, holes x' {holes()}, receptacle (face "
        f"x', y', z') {tuple(round(v, 2) for v in wm.usb_receptacle_face())} mm, screws {wm.CAMERA['screw']}"
    )
    print("all checks passed" if ok else "CHECK FAILED")


if __name__ == "__main__":
    main()
