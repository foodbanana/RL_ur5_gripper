"""Write an arm assembly URDF: RB10-1300 (E model) + wrist mount + gripper bracket + RH-P12-RN(A) + D456.

Mounts (``--mount``): ``v2`` (default) -> ``rb10_1300e_rh_p12_d456``, the D456 upright on wrist mount v2;
``v3_demo`` -> ``rb10_1300e_rh_p12_d456_v3_demo``, the D456 upside down on wrist mount v3_demo (its bottom-face USB-C
receptacle looks away from the tool axis) with the straight USB-C plug as a rigid box on the camera body; ``v2_ra`` ->
``rb10_1300e_rh_p12_d456_v2_ra``, the D456 upright as on v2 on wrist mount v2_ra (v2 with a channel for a right-angle
plug) with the right-angle plug head as a rigid box. Same links and joints otherwise.

Output ``assets/data/source/<name>/urdf/<name>.urdf``, converted to USD by ``scripts/convert_assets.py --assets
<name>``. The parts are read from their own sources, so the assembly follows them (no copied numbers, no copied
meshes; mesh paths point into the sibling source folders):

- arm: ``source/rb10_1300e`` (links, joints, meshes as is)
- ``tool_flange`` (new, massless): the Control Box default TCP (URDF ``tcp``, drawing 115.3 mm from the wrist 2
  axis), ISO-style tool frame: +z = tool axis (link6 -y), dowel pin hole at -y.
- ``wrist_mount``: on the physical flange face, :func:`flange_face` (1.0 mm beyond ``tool_flange`` along +z: the
  official mesh and the official STEP both put the face at 272.55 mm from the base axis at zero, the URDF ``tcp`` at
  271.55). The mount's Ø63.5 pocket and 6.45 mm rim go over the Ø63 x 6.5 mm spigot, so the plate bears on the
  spigot face (checked). The holes are read from the mesh (section 2 mm into the face): 4 x Ø4.9 (M6 tapped) at
  45 deg on PCD 50 and the Ø6 pin hole on the PCD at link6 -z (RB10 manual Appendix C: ISO 9409-1-50-4-M6, pin
  between two bolts); :func:`check_holes` compares them with the mount. The mount's pin hole (0, -25) mm sits on
  the pin, its 4 bolt holes on the flange threads, and its camera tab (+y) points to link6 +z. Visual / collider /
  mass from ``assets/wrist_mount_v<n>.py`` and ``source/wrist_mount_v<n>`` (v3_demo: plate and plug cradle colliders).
- ``gripper_bracket``: the v1 bracket (``source/ur5_rh_p12_d435i``: link, joint at z 5 mm turned 90 deg about the tool
  axis, gripper at z 10 mm on it), unchanged.
- gripper: ``source/rh_p12_rn_a`` (links, joints, mimic, ``rh_p12_rn_tcp``) under the bracket.
- ``wrist_camera`` (D456 ``rear_mount`` frame, ROS camera_link axes) at the mount's ``camera_rear_mount_pose``,
  body mesh / mass from ``assets/cameras.py``; ``wrist_camera_color_optical_frame`` and
  ``wrist_camera_depth_optical_frame`` as in the camera USD (``scripts/build_camera_usd.py``). v3_demo: plus the USB-C
  plug envelope (``wrist_mount_v3_demo.plug_box_camera``, mass ``PLUG_MASS``) as a second visual / collider of the body.

Usage (from the repository root; no simulator):

    uv run python scripts/build_arm_assembly_urdf.py
    uv run python scripts/build_arm_assembly_urdf.py --mount v3_demo
    uv run python scripts/build_arm_assembly_urdf.py --mount v2_ra
"""

import argparse
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom

from drone_grasp_rl.assets import DRONE_GRASP_RL_ASSETS_DIR, wrist_mount_v2, wrist_mount_v2_ra, wrist_mount_v3_demo
from drone_grasp_rl.assets.cameras import D456

SRC = DRONE_GRASP_RL_ASSETS_DIR / "source"
MOUNTS = {
    "v2": {
        "name": "rb10_1300e_rh_p12_d456",
        "module": wrist_mount_v2,
        "folder": "wrist_mount_v2",
        "visual": "wrist_mount_v2_t10.stl",
        "colliders": ["wrist_mount_v2_collision_plate.stl"],
        "camera_pose": lambda: wrist_mount_v2.camera_rear_mount_pose("d456"),
        "plug": False,
    },
    "v3_demo": {
        "name": "rb10_1300e_rh_p12_d456_v3_demo",
        "module": wrist_mount_v3_demo,
        "folder": "wrist_mount_v3_demo",
        "visual": "wrist_mount_v3_demo_t10.stl",
        "colliders": ["wrist_mount_v3_demo_collision_plate.stl", "wrist_mount_v3_demo_collision_cradle.stl"],
        "camera_pose": wrist_mount_v3_demo.camera_rear_mount_pose,
        "plug": True,
    },
    "v2_ra": {
        "name": "rb10_1300e_rh_p12_d456_v2_ra",
        "module": wrist_mount_v2_ra,
        "folder": "wrist_mount_v2_ra",
        "visual": "wrist_mount_v2_ra_t10.stl",
        "colliders": ["wrist_mount_v2_ra_collision_plate.stl"],
        "camera_pose": lambda: wrist_mount_v2_ra.camera_rear_mount_pose("d456"),
        "plug": True,
    },
}
"""Mount -> assembly name, numbers module, source folder, visual STL, collider STLs, D456 pose, USB plug body."""
wm = wrist_mount_v2  # flange side numbers (identical in all mounts)

R_FLANGE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]).T
"""Columns: ``tool_flange`` x, y, z in ``link6`` (x = x6, y = z6, z = -y6 tool axis); the pin hole is at -y = -z6."""
HOLE_TOL = 0.2e-3
"""[m] allowed offset between a flange hole (mesh) and the matching mount hole."""
FACE_TOL = 2e-3
"""[m] largest accepted distance between the URDF ``tcp`` and the mesh flange face."""


def rpy_of(R: np.ndarray) -> tuple[float, float, float]:
    """URDF roll-pitch-yaw (R = Rz(y) Ry(p) Rx(r))."""
    p = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        r = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything into yaw
        r, y = 0.0, math.atan2(-R[0, 1], R[1, 1])
    return r, p, y


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in v)


def origin(xyz=(0, 0, 0), R=None) -> ET.Element:
    rpy = (0.0, 0.0, 0.0) if R is None else rpy_of(np.asarray(R))
    if R is not None:
        assert np.allclose(rpy_matrix(*rpy), R, atol=1e-9), "rpy round trip"
    return ET.Element("origin", rpy=fmt(rpy), xyz=fmt(xyz))


def fixed(name, parent, child, xyz=(0, 0, 0), R=None) -> ET.Element:
    j = ET.Element("joint", name=name, type="fixed")
    j.append(origin(xyz, R))
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)
    return j


def inertial(mass, com, inertia) -> ET.Element:
    i = ET.Element("inertial")
    i.append(origin(com))
    ET.SubElement(i, "mass", value=f"{mass:.9g}")
    (xx, xy, xz), (_, yy, yz), (_, _, zz) = inertia
    ET.SubElement(i, "inertia", ixx=f"{xx:.9g}", ixy=f"{xy:.9g}", ixz=f"{xz:.9g}", iyy=f"{yy:.9g}", iyz=f"{yz:.9g}",
                  izz=f"{zz:.9g}")  # fmt: skip
    return i


def geom(tag, xyz, R, shape: ET.Element, material=None) -> ET.Element:
    e = ET.Element(tag)
    e.append(origin(xyz, R))
    g = ET.SubElement(e, "geometry")
    g.append(shape)
    if material is not None:
        e.append(material)
    return e


def remap_meshes(elem: ET.Element, new_prefix: str) -> None:
    for m in elem.iter("mesh"):
        f = m.get("filename")
        assert f.startswith("../meshes/"), f
        m.set("filename", new_prefix + f[len("../") :])


def link6_mesh() -> trimesh.Trimesh:
    m = trimesh.load(SRC / "rb10_1300e" / "meshes" / "collision" / "link6.stl", force="mesh")
    if m.extents.max() > 5:
        m.apply_scale(0.001)
    return m


def flange_face(flange_pos) -> tuple[float, str]:
    """Spigot face of the official ``link6`` mesh along the tool axis (link6 -y) beyond ``tool_flange`` [m]; checks
    that the mount's pocket and rim clear the spigot (so the plate, not the rim, bears on the flange)."""
    m = link6_mesh()
    v = np.asarray(m.vertices)
    y_face = float(v[:, 1].min())
    offset = flange_pos[1] - y_face
    if abs(offset) > FACE_TOL:
        raise RuntimeError(f"mesh flange face {offset * 1000:.2f} mm from the URDF tcp")
    # shoulder: the first tool-facing plane outside the pocket radius; spigot: the material between
    c, n = m.triangles_center, m.face_normals
    r_pocket = wm.POCKET_D / 2000
    out = (n[:, 1] < -0.999) & (np.hypot(c[:, 0], c[:, 2]) > r_pocket) & (c[:, 1] > y_face + 1e-4)
    y_shoulder = float(c[out, 1].min())
    band = (v[:, 1] > y_face + 1e-4) & (v[:, 1] < y_shoulder - 1e-4)
    r_spigot = float(np.hypot(v[band, 0], v[band, 2]).max())
    height = y_shoulder - y_face
    if r_spigot >= r_pocket or height <= wm.RIM_H / 1000:
        raise RuntimeError(
            f"mount pocket Ø{wm.POCKET_D} x {wm.RIM_H} mm does not clear the spigot Ø{r_spigot * 2000:.2f} x "
            f"{height * 1000:.2f} mm"
        )
    return offset, (
        f"flange face {offset * 1000:.2f} mm beyond the URDF tcp; spigot Ø{r_spigot * 2000:.2f} x "
        f"{height * 1000:.2f} mm in the pocket Ø{wm.POCKET_D} x {wm.RIM_H} mm (radial gap "
        f"{(r_pocket - r_spigot) * 1000:.2f} mm, rim to shoulder {height * 1000 - wm.RIM_H:.2f} mm)"
    )


def check_holes(face_pos) -> str:
    """Flange holes of the official ``link6`` mesh vs the mount's bolt and pin holes, in the face frame [m]."""
    m = link6_mesh()
    o = np.asarray(face_pos)
    sec = m.section(plane_origin=o + np.array([0.0, 0.002, 0.0]), plane_normal=[0.0, 1.0, 0.0])
    holes = []  # (x, y, diameter) of the small closed loops in the flange face
    for loop in sec.discrete:
        p = np.asarray(loop)
        c = p.mean(0)
        r = float(np.linalg.norm(p - c, axis=1).mean())
        if r < 0.006:
            f = R_FLANGE.T @ (c - o)
            holes.append((f[0], f[1], 2 * r))
    pcd = wm.BOLT_PCD / 2000
    want = [(pcd * math.cos(math.radians(a)), pcd * math.sin(math.radians(a)), "bolt") for a in (45, 135, 225, 315)]
    want.append((wm.PIN_POS[0] / 1000, wm.PIN_POS[1] / 1000, "pin"))
    lines = []
    for x, y, kind in want:
        d = [math.hypot(hx - x, hy - y) for hx, hy, _ in holes]
        k = int(np.argmin(d))
        if d[k] > HOLE_TOL:
            found = [(round(h[0] * 1000, 2), round(h[1] * 1000, 2)) for h in holes]
            raise RuntimeError(
                f"mount {kind} hole ({x * 1000:.2f}, {y * 1000:.2f}) mm has no flange hole within "
                f"{HOLE_TOL * 1000} mm (nearest {d[k] * 1000:.2f} mm); flange holes {found} mm"
            )
        lines.append(
            f"{kind} ({x * 1000:.1f}, {y * 1000:.1f}) -> flange Ø{holes[k][2] * 1000:.1f} off {d[k] * 1000:.2f} mm"
        )
    if len(holes) != len(want):
        raise RuntimeError(f"flange has {len(holes)} small holes, mount {len(want)}")
    return "; ".join(lines)


def camera_parts():
    """D456 body: mesh origin (back face center at ``rear_mount``), box, optical frames from the camera USD."""
    mesh = trimesh.load(SRC / "realsense" / "meshes" / D456.mesh, force="mesh")
    r_vis = rpy_matrix(math.pi / 2, 0.0, math.pi / 2)  # realsense2_description visual rotation
    v = np.asarray(mesh.vertices) * 0.001 @ r_vis.T
    lo, hi = v.min(0), v.max(0)
    shift = -np.array([lo[0], (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
    size = hi - lo
    stage = Usd.Stage.Open(str(D456.usd_path))
    xc = UsdGeom.XformCache()
    frames = {}
    for f in ("color_optical_frame", "depth_optical_frame"):
        m = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"/rear_mount/{f}"))
        frames[f] = (np.array(m.ExtractTranslation()), np.array(m.ExtractRotationMatrix()).T)  # USD rows -> columns
    return r_vis, shift, size, frames


def combined_inertial(parts):
    """Mass, CoM and inertia about the CoM of rigid boxes ``(mass, center, size)`` in one link frame."""
    m = sum(p[0] for p in parts)
    com = sum(p[0] * np.asarray(p[1]) for p in parts) / m
    inertia = np.zeros((3, 3))
    for mi, c, (a, b, h) in parts:
        box = mi / 12 * np.diag([b**2 + h**2, a**2 + h**2, a**2 + b**2])
        d = np.asarray(c) - com
        inertia += box + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return m, com, inertia


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mount", choices=tuple(MOUNTS), default="v2")
    mount = MOUNTS[ap.parse_args().mount]
    mod, name = mount["module"], mount["name"]
    out = SRC / name / "urdf" / f"{name}.urdf"
    flange = ("PLATE_T", "RIM_H", "POCKET_D", "DISK_R", "BORE_D", "BOLT_PCD", "BOLT_D", "PIN_POS", "PIN_D")
    if any(getattr(mod, k) != getattr(wm, k) for k in flange):
        raise RuntimeError(f"{mount['folder']}: flange side differs from wrist_mount_v2 (the checks below use v2's)")
    arm = ET.parse(SRC / "rb10_1300e" / "urdf" / "rb10_1300e.urdf").getroot()
    grip = ET.parse(SRC / "rh_p12_rn_a" / "urdf" / "rh_p12_rn_a.urdf").getroot()
    v1 = ET.parse(SRC / "ur5_rh_p12_d435i" / "urdf" / "ur5_rh_p12_d435i.urdf").getroot()

    robot = ET.Element("robot", name=name)
    robot.append(ET.Comment(" Generated by scripts/build_arm_assembly_urdf.py; do not edit. See ../README.md. "))
    for e in arm:
        if e.tag in ("link", "joint"):
            e = copy.deepcopy(e)
            remap_meshes(e, "../../rb10_1300e/")
            robot.append(e)
    tcp = next(j for j in arm.iter("joint") if j.get("name") == "tcp_joint")
    flange_pos = [float(x) for x in tcp.find("origin").get("xyz").split()]
    face, spigot = flange_face(flange_pos)
    holes = check_holes([flange_pos[0], flange_pos[1] - face, flange_pos[2]])
    robot.append(fixed("tool_flange_joint", "link6", "tool_flange", flange_pos, R_FLANGE))
    ET.SubElement(robot, "link", name="tool_flange")

    # wrist mount on the flange face
    robot.append(fixed("wrist_mount_joint", "tool_flange", "wrist_mount", (0.0, 0.0, face)))
    link = ET.SubElement(robot, "link", name="wrist_mount")
    stl = f"../../{mount['folder']}/"
    black = ET.Element("material", name="mount_black")
    ET.SubElement(black, "color", rgba="0.12 0.12 0.12 1")
    mm = "0.001 0.001 0.001"
    link.append(geom("visual", (0, 0, 0), None, ET.Element("mesh", filename=stl + mount["visual"], scale=mm), black))
    for collider in mount["colliders"]:
        link.append(geom("collision", (0, 0, 0), None, ET.Element("mesh", filename=stl + collider, scale=mm)))
    link.append(inertial(mod.PRINT_MASS, mod.PRINT_COM, mod.PRINT_INERTIA))

    # v1 gripper bracket and its joints, unchanged
    for e in v1:
        if (e.tag == "link" and e.get("name") == "gripper_bracket") or (
            e.tag == "joint" and e.get("name") in ("gripper_bracket_joint", "rh_p12_rn_mount_joint")
        ):
            robot.append(copy.deepcopy(e))

    # gripper
    for e in grip:
        if e.tag in ("link", "joint"):
            e = copy.deepcopy(e)
            remap_meshes(e, "../../rh_p12_rn_a/")
            robot.append(e)

    # D456 on the mount
    pos, rot_rows = mount["camera_pose"]()
    R_cam = np.array(rot_rows)  # rows of R: camera axes are its columns
    robot.append(fixed("wrist_camera_joint", "wrist_mount", "wrist_camera", pos, R_cam))
    r_vis, shift, size, frames = camera_parts()
    link = ET.SubElement(robot, "link", name="wrist_camera")
    alu = ET.Element("material", name="camera_grey")
    ET.SubElement(alu, "color", rgba="0.55 0.56 0.58 1")
    link.append(geom("visual", shift, r_vis, ET.Element("mesh", filename="../../realsense/meshes/" + D456.mesh,
                                                         scale="0.001 0.001 0.001"), alu))  # fmt: skip
    center = (size[0] / 2, 0.0, 0.0)
    link.append(geom("collision", center, None, ET.Element("box", size=fmt(size))))
    boxes = [(D456.mass, center, size)]
    if mount["plug"]:  # straight USB-C plug on the bottom face, rigid with the camera
        p_center, p_size = mod.plug_box_camera()
        rubber = ET.Element("material", name="plug_black")
        ET.SubElement(rubber, "color", rgba="0.05 0.05 0.05 1")
        link.append(geom("visual", p_center, None, ET.Element("box", size=fmt(p_size)), rubber))
        link.append(geom("collision", p_center, None, ET.Element("box", size=fmt(p_size))))
        boxes.append((mod.PLUG_MASS, p_center, p_size))
    m, com, inertia = combined_inertial(boxes)
    link.append(inertial(m, com, inertia.tolist()))
    for f, (p, R) in frames.items():
        robot.append(fixed(f"wrist_camera_{f}_joint", "wrist_camera", f"wrist_camera_{f}", p, R))
        ET.SubElement(robot, "link", name=f"wrist_camera_{f}")

    ET.indent(robot, space="  ")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n")

    # summary
    masses = {lk.get("name"): float(lk.find("inertial/mass").get("value")) for lk in robot.iter("link")
              if lk.find("inertial") is not None}  # fmt: skip
    tool = {k: v for k, v in masses.items() if not k.startswith("link")}
    print(f"[assembly] {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    print(f"  links {len(masses)} with mass, total {sum(masses.values()):.4f} kg; on the flange "
          f"{sum(tool.values()):.4f} kg: " + ", ".join(f"{k} {v:.4f}" for k, v in tool.items()))  # fmt: skip
    print(f"  {spigot}")
    print(f"  flange holes vs mount: {holes}")
    print(f"  camera rear_mount in wrist_mount {np.round(np.array(pos) * 1000, 2).tolist()} mm")


if __name__ == "__main__":
    main()
