"""Build the v2 Stewart platform USDs (``assets/stewart_v2.py``) from the v1 geometry (no simulator needed).

- ``bases/stewart_v2/stewart_sim.usda`` (versions ``stable`` and ``sim``): one articulation rooted at the base plate,

      base_plate --P x--> link_x --P y--> link_y --P z--> link_z --R yaw--> link_yaw --R pitch--> link_pitch
                 --R roll--> top_plate

  all six joints position-driven, joint frames at the top plate's rotation center. Joint positions equal the pose
  command (x, y, z offsets from the center pose, yaw, pitch, roll), so the top plate follows it without legs.
- ``bases/stewart_v2/stewart_real.usda`` (version ``real``): references the v1 closed-loop platform
  (``bases/stewart/stewart.usda``, built by ``scripts/build_stewart_usd.py``) and adds only the frames.

Both add two plain Xforms below ``top_plate``: ``arm_mount`` (arm base) and ``imu_link`` (base IMU). Only with
``apriltag.APRILTAG`` True (default False) they also get the AprilTag plate ``apriltag`` (``assets/apriltag.py``: white
box collider + textured top face, frame ``apriltag/apriltag_frame`` at the top face center, x = image top) on its post
``apriltag/stand``, with the crossbar ``apriltag_bar`` from inside the top plate edge to the post's foot; its texture
is written to ``assets/data/markers/apriltag``.

Usage (from the repository root):

    uv run python scripts/build_stewart_v2_usd.py
"""

import math
import os
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from drone_grasp_rl.assets import apriltag as at  # noqa: E402
from drone_grasp_rl.assets import stewart as st  # noqa: E402
from drone_grasp_rl.assets import stewart_v2 as sv  # noqa: E402

ROOT = "/stewart"
COLORS = {"base": (0.35, 0.35, 0.37), "top": (0.25, 0.42, 0.62), "frame": (0.85, 0.65, 0.10), "white": (0.95,) * 3}


def new_stage(path: Path, comment: str) -> Usd.Stage:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetMetadata("comment", comment)
    return stage


def material(stage, name, rgb):
    mat = UsdShade.Material.Define(stage, f"{ROOT}/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"{ROOT}/Looks/{name}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def body(stage, path, pos, mass, inertia):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
    xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    prim = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(float(mass))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in inertia]))
    m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    return prim


def plate(stage, path, radius, thickness, z_center, mat):
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(thickness))
    cyl.CreateAxisAttr("Z")
    cyl.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(z_center)))
    UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(mat)
    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())


def cyl_inertia(mass, radius, length):
    side = mass * (3 * radius**2 + length**2) / 12
    return (side, side, mass * radius**2 / 2)


def frames(stage, top_path: str, marker_mat=None):
    """``arm_mount`` and ``imu_link`` Xforms below the top plate (a small visual box on the IMU if a material)."""
    mount = UsdGeom.Xform.Define(stage, f"{top_path}/arm_mount")
    mount.AddTranslateOp().Set(Gf.Vec3d(*sv.ARM_MOUNT_POS))
    imu = UsdGeom.Xform.Define(stage, f"{top_path}/imu_link")
    imu.AddTranslateOp().Set(Gf.Vec3d(*sv.IMU_POS_TOP))
    if marker_mat is not None:
        box = UsdGeom.Cube.Define(stage, f"{top_path}/imu_link/visual")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.006))
        box.AddScaleOp().Set(Gf.Vec3f(0.04, 0.03, 0.012))  # roughly an IMU module, sitting on the plate
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(marker_mat)


def apriltag_plate(stage, top_path: str, usd_dir: Path, white_mat):
    """AprilTag plate below the top plate: white box (collider, no mass of its own) with the tag texture on a quad
    just above its top face (image top = +x, as the Gazebo plate), and the detector frame ``apriltag_frame``."""
    if not at.APRILTAG:
        return
    tex = at.write_texture(at.APRILTAG_ID)
    edge, t = at.plate_edge(), at.APRILTAG_THICKNESS
    root = UsdGeom.Xform.Define(stage, f"{top_path}/apriltag")
    pos = [a + b for a, b in zip(sv.ARM_MOUNT_POS, at.APRILTAG_XYZ_ARM_BASE, strict=True)]
    root.AddTranslateOp().Set(Gf.Vec3d(*pos))
    root.AddRotateZOp().Set(math.degrees(at.APRILTAG_YAW))

    box = UsdGeom.Cube.Define(stage, f"{top_path}/apriltag/plate")
    box.CreateSizeAttr(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, t / 2))
    box.AddScaleOp().Set(Gf.Vec3f(edge, edge, t))
    UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(white_mat)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())

    h, z = edge / 2, t + 1e-4  # 0.1 mm above the box top: no z-fighting
    face = UsdGeom.Mesh.Define(stage, f"{top_path}/apriltag/tag")
    face.CreatePointsAttr([(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)])  # counter-clockwise seen from above
    face.CreateFaceVertexCountsAttr([4])
    face.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    face.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    face.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    face.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st_var = UsdGeom.PrimvarsAPI(face).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    # texture st (0, 0) = image bottom-left: image top = +x, image right = -y
    st_var.Set([(1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)])

    mpath = f"{ROOT}/Looks/apriltag"
    mat = UsdShade.Material.Define(stage, mpath)
    reader = UsdShade.Shader.Define(stage, f"{mpath}/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    image = UsdShade.Shader.Define(stage, f"{mpath}/image")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(tex, usd_dir))
    image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    image.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    image.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader.Define(stage, f"{mpath}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)  # matte print
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(face.GetPrim()).Bind(mat)

    frame = UsdGeom.Xform.Define(stage, f"{top_path}/apriltag/apriltag_frame")
    frame.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, t))

    # post below the plate center, from the arm base surface (z = plate bottom - stand) up to the plate
    w, stand = at.APRILTAG_STAND_WIDTH, at.APRILTAG_STAND
    if stand > 0:
        box_prim(stage, f"{top_path}/apriltag/stand", (0.0, 0.0, -stand / 2), 0.0, (w, w, stand), white_mat)
        # crossbar on the top surface from inside the plate edge to the post's foot (when the foot is off the plate)
        foot = (pos[0], pos[1], pos[2] - stand)
        r_foot, r_edge = math.hypot(foot[0], foot[1]), st.TOP_PLATE["radius"]
        if r_foot + w / 2 > r_edge:
            r0, r1 = r_edge - at.APRILTAG_BAR_OVERLAP, r_foot + w / 2
            ux, uy = foot[0] / r_foot, foot[1] / r_foot
            mid = (r0 + r1) / 2
            center = (ux * mid, uy * mid, foot[2] + w / 2)
            box_prim(stage, f"{top_path}/apriltag_bar", center, math.atan2(uy, ux), (r1 - r0, w, w), white_mat)


def box_prim(stage, path, center, yaw, size, mat):
    """White box collider (no mass of its own: the body's mass is authored explicitly)."""
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d(*center))
    box.AddRotateZOp().Set(math.degrees(yaw))
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(mat)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())


def build_sim() -> Path:
    out = sv.STEWART_SIM_USD_PATH
    stage = new_stage(out, "Generated by scripts/build_stewart_v2_usd.py (sim version). Do not edit.")
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(root)
    mats = {k: material(stage, k, v) for k, v in COLORS.items()}
    ident = Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    bt, tt = st.BASE_PLATE["thickness"], st.TOP_PLATE["thickness"]
    center = (0.0, 0.0, st.HEIGHT)

    base = body(
        stage, f"{ROOT}/base_plate", (0, 0, 0), st.BASE_PLATE_MASS,
        cyl_inertia(st.BASE_PLATE_MASS, st.BASE_PLATE["radius"], bt),
    )  # fmt: skip
    UsdPhysics.ArticulationRootAPI.Apply(base)  # rigid root: Isaac Lab fixes it to the world (fix_root_link)
    plate(stage, f"{ROOT}/base_plate/geom", st.BASE_PLATE["radius"], bt, bt / 2, mats["base"])

    links = ["link_x", "link_y", "link_z", "link_yaw", "link_pitch"]
    small = (1e-3, 1e-3, 1e-3)
    prims = [base] + [body(stage, f"{ROOT}/{n}", center, sv.SIM_LINK_MASS, small) for n in links]
    top = body(
        stage, f"{ROOT}/{sv.TOP_BODY}", center, st.TOP_PLATE_MASS,
        cyl_inertia(st.TOP_PLATE_MASS, st.TOP_PLATE["radius"], tt),
    )  # fmt: skip
    plate(stage, f"{ROOT}/{sv.TOP_BODY}/geom", st.TOP_PLATE["radius"], tt, -tt / 2, mats["top"])
    frames(stage, f"{ROOT}/{sv.TOP_BODY}", mats["frame"])
    apriltag_plate(stage, f"{ROOT}/{sv.TOP_BODY}", out.parent, mats["white"])
    prims.append(top)

    axes = ["X", "Y", "Z", "Z", "Y", "X"]
    for i, name in enumerate(sv.SIM_JOINTS):
        linear = i < 3
        kind = UsdPhysics.PrismaticJoint if linear else UsdPhysics.RevoluteJoint
        j = kind.Define(stage, f"{ROOT}/joints/{name}")
        j.CreateBody0Rel().SetTargets([prims[i].GetPath()])
        j.CreateBody1Rel().SetTargets([prims[i + 1].GetPath()])
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(*center) if i == 0 else Gf.Vec3f(0.0, 0.0, 0.0))
        j.CreateLocalRot0Attr().Set(ident)
        j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        j.CreateLocalRot1Attr().Set(ident)
        j.CreateAxisAttr(axes[i])
        # USD units: m and N/m for prismatic joints, degrees and N·m/deg for revolute joints
        if linear:
            lim, k, d = sv.SIM_LINEAR_LIMIT[name], sv.SIM_LINEAR_STIFFNESS, sv.SIM_LINEAR_DAMPING
        else:
            lim = math.degrees(sv.SIM_ANGULAR_LIMIT)
            k, d = sv.SIM_ANGULAR_STIFFNESS * math.pi / 180, sv.SIM_ANGULAR_DAMPING * math.pi / 180
        j.CreateLowerLimitAttr(float(-lim))
        j.CreateUpperLimitAttr(float(lim))
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear" if linear else "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(float(k))
        drive.CreateDampingAttr(float(d))
        drive.CreateMaxForceAttr(float(sv.SIM_EFFORT_LIMIT))
    stage.GetRootLayer().Save()
    return out


def build_real() -> Path:
    out = sv.STEWART_REAL_USD_PATH
    stage = new_stage(
        out, "Generated by scripts/build_stewart_v2_usd.py (real version = v1 platform + frames). Do not edit."
    )
    root = stage.DefinePrim(ROOT, "Xform")
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference(os.path.relpath(st.STEWART_USD_PATH, out.parent))
    assert stage.GetPrimAtPath(f"{ROOT}/{sv.TOP_BODY}"), "v1 Stewart USD has no top_plate"
    frames(stage, f"{ROOT}/{sv.TOP_BODY}", material(stage, "frame", COLORS["frame"]))
    apriltag_plate(stage, f"{ROOT}/{sv.TOP_BODY}", out.parent, material(stage, "white", COLORS["white"]))
    stage.GetRootLayer().Save()
    return out


def main():
    for out in (build_sim(), build_real()):
        print(f"[stewart_v2] wrote {out.relative_to(REPO)}")
    print(f"[stewart_v2] arm_mount {sv.ARM_MOUNT_POS}, imu_link {sv.IMU_POS_TOP} in the top plate frame")
    if at.APRILTAG:
        tex = at.texture_path().relative_to(REPO)
        print(f"[stewart_v2] apriltag {at.APRILTAG_FAMILY} id {at.APRILTAG_ID}, {at.APRILTAG_SIZE} m (plate "
              f"{at.plate_edge():.3f} m) at {sv.APRILTAG_POS_TOP}, texture {tex}")  # fmt: skip


if __name__ == "__main__":
    main()
