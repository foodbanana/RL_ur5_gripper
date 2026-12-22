"""Build the wrist camera body USDs (``assets/cameras.py``: D456, D435i) from the in-repo RealSense sources
(``assets/data/source/realsense``: realsense2_description 4.58.4 xacro properties and meshes; no simulator, no ROS).

Each ``assets/data/cameras/<name>/<name>.usdc``:

- default prim ``rear_mount``: middle of the two rear screw holes on the back face, ROS ``camera_link`` axes
  (+x out of the lenses, +y left, +z up). The holes sit at the housing's mid-height, symmetric about its center
  (D400 datasheet Fig. 10-9 / 10-15), so the frame is the back face center of the mesh's bounding box.
- ``visual`` (mesh), ``collision`` (housing box, ``guide`` purpose, with the camera mass)
- ``color_optical_frame``, ``depth_optical_frame`` (left imager), ROS optical axes (+z forward, +y down)
- ``bottom_screw_frame`` (1/4-20 tripod hole), ``rear_hole_left`` / ``rear_hole_right``

Frame offsets come from the xacro properties (read, not copied by hand), the same transforms as the xacro.
Prints the color lens and the screw positions relative to ``rear_mount`` (the wrist mount CAD uses them).

Usage (from the repository root):

    uv run python scripts/build_camera_usd.py            # all cameras
    uv run python scripts/build_camera_usd.py --name d456
"""

import argparse
import contextlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from drone_grasp_rl.assets.cameras import CAMERAS, REALSENSE_SOURCE_DIR, RealSenseSpec  # noqa: E402

SIZE_TOL = 0.003
"""[m] mesh bounding box vs the xacro housing size."""
BODY_COLOR = (0.18, 0.18, 0.19)


def rpy(r, p, y):
    """URDF rpy (fixed axes X, Y, Z) rotation matrix."""
    cx, sx, cy, sy, cz, sz = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def read_props(path: Path, prefix: str) -> dict[str, float]:
    """Numeric xacro properties ``<prefix>_*`` (expressions of other such properties evaluated)."""
    txt = path.read_text(encoding="utf-8")
    raw = dict(re.findall(rf'<xacro:property name="({prefix}_[a-z_0-9]+)" value="([^"]+)"', txt))
    val: dict[str, float] = {}

    def ev(k):
        if k not in val:
            expr = raw[k].strip()
            m = re.fullmatch(r"\$\{(.+)\}", expr)
            expr = m.group(1) if m else expr
            for name in sorted(set(re.findall(rf"{prefix}_[a-z_0-9]+", expr)), key=len, reverse=True):
                expr = expr.replace(name, repr(ev(name)))
            val[k] = float(eval(expr, {"__builtins__": {}}))  # numbers and + - * / only
        return val[k]

    for k in raw:
        with contextlib.suppress(ValueError, SyntaxError, NameError, KeyError):  # non-numeric properties
            ev(k)
    return val


def xform(stage, path, rot: np.ndarray, pos: np.ndarray):
    x = UsdGeom.Xform.Define(stage, path)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, pos
    x.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
    return x


def build(spec: RealSenseSpec) -> Path:
    p = spec.xacro_prefix
    v = read_props(REALSENSE_SOURCE_DIR / "urdf" / f"_{p}.urdf.xacro", p)
    # frames as in the xacro: bottom_screw_frame -> camera_link -> visual mesh / color / depth frames
    t_link = np.array([v[f"{p}_mesh_x_offset"], v[f"{p}_cam_depth_py"], v[f"{p}_cam_depth_pz"]])
    t_vis = np.array([v[f"{p}_zero_depth_to_glass"] + v[f"{p}_glass_to_front"], -v[f"{p}_cam_depth_py"], 0.0])
    r_vis = rpy(math.pi / 2, 0.0, math.pi / 2)
    r_opt = rpy(-math.pi / 2, 0.0, -math.pi / 2)
    assert np.allclose(r_opt[:, 2], [1, 0, 0]) and np.allclose(r_opt[:, 1], [0, 0, -1]), "optical axes"

    mesh = trimesh.load(REALSENSE_SOURCE_DIR / "meshes" / spec.mesh, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if spec.mesh.endswith(".stl"):
        verts = verts * 0.001  # xacro scale 0.001 (the .dae carries meters)
    verts = verts @ r_vis.T + t_vis + t_link  # in bottom_screw_frame
    faces = np.asarray(mesh.faces)
    lo, hi = verts.min(0), verts.max(0)
    size = hi - lo
    want = np.array([v[f"{p}_cam_depth"], v[f"{p}_cam_width"], v[f"{p}_cam_height"]])
    if np.any(np.abs(size - want) > SIZE_TOL) or abs(lo[2]) > SIZE_TOL:
        raise RuntimeError(
            f"{spec.name}: mesh box {np.round(size * 1000, 1)} mm (bottom z {lo[2] * 1000:.1f}) vs xacro "
            f"{np.round(want * 1000, 1)} mm"
        )
    # rear_mount: back face, housing center (y, z) -> everything relative to it
    rear = np.array([lo[0], (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
    verts -= rear
    lo, hi = lo - rear, hi - rear
    color = t_link + np.array([0.0, v[f"{p}_cam_depth_to_color_offset"], 0.0]) - rear
    depth = t_link - rear
    screw = -rear

    out = spec.usd_path
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root_path = "/rear_mount"
    root = UsdGeom.Xform.Define(stage, root_path)
    stage.SetDefaultPrim(root.GetPrim())
    g = UsdGeom.Mesh.Define(stage, f"{root_path}/visual")
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
    g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    g.CreateSubdivisionSchemeAttr("none")
    g.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    g.CreateDisplayColorAttr([Gf.Vec3f(*BODY_COLOR)])
    c = UsdGeom.Cube.Define(stage, f"{root_path}/collision")
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, (lo + hi) / 2)))
    c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(float(spec.mass))  # adds to the body it is attached to
    xform(stage, f"{root_path}/color_optical_frame", r_opt, color)
    xform(stage, f"{root_path}/depth_optical_frame", r_opt, depth)
    xform(stage, f"{root_path}/bottom_screw_frame", np.eye(3), screw)
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        xform(stage, f"{root_path}/rear_hole_{side}", np.eye(3), np.array([0.0, sgn * spec.rear_pitch / 2, 0.0]))
    stage.GetRootLayer().customLayerData = {
        "generated_by": "scripts/build_camera_usd.py",
        "source": f"assets/data/source/realsense (realsense2_description 4.58.4, Apache-2.0): meshes/{spec.mesh}, "
        f"urdf/_{p}.urdf.xacro",
        "root_frame": "rear_mount: middle of the rear screw holes on the back face, camera_link axes",
    }
    stage.GetRootLayer().Save()
    mm = lambda a: [round(float(x) * 1000, 2) for x in a]  # noqa: E731
    print(f"[camera] wrote {out.relative_to(REPO)} ({out.stat().st_size / 1e6:.2f} MB, {len(faces)} triangles)")
    print(f"  body {mm(size)} mm (x depth, y width, z height); front face x = {hi[0] * 1000:.2f} mm")
    print(f"  color lens {mm(color)} mm, depth (left imager) {mm(depth)} mm, 1/4-20 {mm(screw)} mm (from rear_mount)")
    print(f"  rear holes {spec.rear_thread} at y = +-{spec.rear_pitch * 500:.1f} mm, max insertion "
          f"{spec.rear_max_insertion * 1000:.0f} mm")  # fmt: skip
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", choices=sorted(CAMERAS), default=None)
    args = ap.parse_args()
    for name, spec in CAMERAS.items():
        if args.name in (None, name):
            build(spec)


if __name__ == "__main__":
    main()
