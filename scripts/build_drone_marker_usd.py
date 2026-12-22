"""Build the ArUco-marker variants of the drones (``assets/drone_markers.py``); no simulator needed.

Writes ``assets/data/drones/<drone>/<drone>_aruco.usda`` per drone in ``drone_markers.MARKERS``: a layer that
references the plain ``<drone>.usda`` (left untouched) and adds under ``/drone/body``:

    aruco_<id>/marker         the sticker: printed face 0.2 mm below the underside, bent over its cross-section
                              without stretching, UV-mapped marker texture (visual only: no collider, no mass)
    aruco_<id>_frame          OpenCV marker frame at the center of the four black corners (x = image right, y = image
                              up, z toward the camera below); customData holds the corner rectangle for solvePnP

It checks the sticker against the body (rays up through it): no part of the body may come below the sticker.
The texture (``assets/data/markers/aruco/dict_4x4_50_<id>.png``) is regenerated and self-checked with OpenCV.

Usage (from the repository root), after ``scripts/build_drone_usd.py``; then ``scripts/build_drone_sdf.py`` for Gazebo:

    uv run python scripts/build_drone_marker_usd.py
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from drone_grasp_rl.assets import drone_markers as dm  # noqa: E402

ROOT = "/drone"


def mesh(stage, path: str, pts, tris, normals=None) -> UsdGeom.Mesh:
    m = UsdGeom.Mesh.Define(stage, path)
    p = Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in pts])
    m.CreatePointsAttr(p)
    m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(p))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tris)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for t in tris for i in t]))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if normals is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in normals]))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    return m


def preview(stage, path: str, rgb=None, texture: str | None = None) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)  # matte print
    if texture is None:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    else:
        reader = UsdShade.Shader.Define(stage, f"{path}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        image = UsdShade.Shader.Define(stage, f"{path}/image")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        image.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        image.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def sticker(mk: dm.DroneMarker, nx: int = 9, n_side: int = 48):
    """Grid over the sticker in ``body`` [m]: points, triangles (normals down), st (image top = +x, right = +y)."""
    h, cx, cy = mk.paper / 2, mk.center_xy[0] / 1000.0, mk.center_xy[1] / 1000.0
    knots = [0.0]
    for (y0, z0), (y1, z1) in zip(mk.section, mk.section[1:], strict=False):  # keep the polyline corners
        knots.append(knots[-1] + math.hypot(y1 - y0, z1 - z0) / 1000.0)
    s = np.unique(np.r_[np.linspace(0.0, h, n_side), [k for k in knots if k < h]])
    s = np.r_[-s[:0:-1], s]
    yz = np.array([mk.wrap(abs(v)) for v in s])
    ys, zs = np.sign(s) * yz[:, 0] + cy, yz[:, 1]
    xs = np.linspace(cx - h, cx + h, nx)
    pts = [(x, y, z) for x in xs for y, z in zip(ys, zs, strict=True)]
    st = [((v + h) / mk.paper, (x - cx + h) / mk.paper) for x in xs for v in s]
    m = len(s)
    tris = []
    for i in range(nx - 1):
        for j in range(m - 1):
            a, b, c, d = i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j
            tris += [(a, b, c), (a, c, d)]
    return np.array(pts), np.array(tris), st


def check_clearance(stage, pts) -> tuple[float, float]:
    """Vertical gap [mm] between the sticker points and the body above them (min, max); < 0 = body pokes through."""
    cache = UsdGeom.XformCache()
    body = stage.GetPrimAtPath(f"{ROOT}/body")
    to_body = np.array(cache.GetLocalToWorldTransform(body).GetInverse(), float)
    meshes = []
    for p in Usd.PrimRange(body):
        if "aruco" in str(p.GetPath()):
            continue
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputePurpose() != UsdGeom.Tokens.default_:
            continue
        g = UsdGeom.Mesh(p)
        T = np.array(cache.GetLocalToWorldTransform(p), float) @ to_body
        v = np.c_[np.array(g.GetPointsAttr().Get(), float), np.ones(len(g.GetPointsAttr().Get()))] @ T
        f = np.array(g.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
        meshes.append(trimesh.Trimesh(v[:, :3], f, process=False))
    m = trimesh.util.concatenate(meshes)
    origins = pts - [0.0, 0.0, 0.05]
    loc, idx, _ = m.ray.intersects_location(origins, np.tile([0.0, 0.0, 1.0], (len(pts), 1)), multiple_hits=True)
    first = np.full(len(pts), np.inf)
    np.minimum.at(first, idx, loc[:, 2])
    gap = (first - pts[:, 2]) * 1000.0
    if not np.isfinite(gap).all():
        raise SystemExit("sticker point with no body above it")
    return float(gap.min()), float(gap.max())


def build(drone: str, markers: list[dm.DroneMarker], out: Path | None = None) -> Path:
    plain = dm.variant_usd_path(drone).with_name(f"{drone}.usda")
    out = out or dm.variant_usd_path(drone)
    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetMetadata(
        "comment",
        f"Generated by scripts/build_drone_marker_usd.py: {plain.name} (referenced, unchanged) + ArUco sticker(s) "
        f"({dm.DICTIONARY}) under the body. Do not edit.",
    )
    d = stage.DefinePrim(ROOT, "Xform")
    d.GetReferences().AddReference(os.path.relpath(plain, out.parent))
    stage.SetDefaultPrim(d)
    for mk in markers:
        tex = dm.write_texture(mk.marker_id)
        base = f"{ROOT}/body/aruco_{mk.marker_id}"
        UsdGeom.Xform.Define(stage, base)
        pts, tris, st = sticker(mk)
        normals = trimesh.Trimesh(pts, tris, process=False).vertex_normals
        face = mesh(stage, f"{base}/marker", pts, tris, normals=normals.tolist())
        pv = UsdGeom.PrimvarsAPI(face).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(st)
        mat = preview(stage, f"{ROOT}/Looks/aruco_{mk.marker_id}", texture=os.path.relpath(tex, out.parent))
        UsdShade.MaterialBindingAPI.Apply(face.GetPrim()).Bind(mat)
        # OpenCV marker frame: x = body +y, y = body +x, z = body -z (Gf rows are the images of the axes)
        T = Gf.Matrix4d(1.0)
        T.SetRotateOnly(Gf.Matrix3d(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0))
        T.SetTranslateOnly(Gf.Vec3d(*mk.frame_xyz()))
        frame = UsdGeom.Xform.Define(stage, f"{ROOT}/body/aruco_{mk.marker_id}_frame")
        frame.AddTransformOp().Set(T)
        w, hh = mk.corner_lengths()
        info = {"dictionary": dm.DICTIONARY, "id": mk.marker_id, "corner_w_m": w, "corner_h_m": hh}
        frame.GetPrim().SetCustomData(info)
        gmin, gmax = check_clearance(stage, pts)
        if gmin < 0.05:
            raise SystemExit(f"[{drone}] the body pokes through the sticker by {-gmin:.2f} mm")
        print(
            f"[{drone}_aruco] id {mk.marker_id}: sticker {mk.paper * 100:g} cm at body ({mk.center_xy[0]:g}, "
            f"{mk.center_xy[1]:g}) mm, bent over the underside (frame z {mk.frame_xyz()[2] * 1000:.2f} mm, corner "
            f"rectangle {w * 1000:.2f} x {hh * 1000:.2f} mm); sticker-to-body gap {gmin:.2f}..{gmax:.2f} mm"
        )
    stage.GetRootLayer().Save()
    print(f"[{drone}_aruco] wrote {out} (references {plain.name})")
    return out


def main():
    for drone, markers in dm.MARKERS.items():
        build(drone, markers)


if __name__ == "__main__":
    main()
