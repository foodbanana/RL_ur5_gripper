"""Build the measured drone USDs (``assets/mavic3.py``, ``assets/spry_plus.py``); no simulator needed.

Writes ``assets/data/drones/<name>/<name>.usda`` per drone, the same layout as the Iris (``assets/drones.py``):

    /drone                articulation root (Xform)
      body                rigid body: mass, center of mass, principal inertia; visual/<piece> meshes and
                          collision/<piece> convex hulls (purpose guide), bound to a contact material
      rotor0..3           rigid bodies at the propeller hubs: visual/ blades, collision/disk = the disk the
                          spinning propeller sweeps (``PROP_RADIUS`` x ``PROP_DISK_HEIGHT``, convex, purpose guide);
                          jointN revolute about z locked by +-0.01 deg limits (MuJoCo rejects an empty range), as the
                          Iris rotor joints

Every piece is the convex hull of its points (``assets/drone_geometry.py``) and is drawn and collided as the same
shape, so PhysX and Newton load the same fixed colliders. The body mass properties are computed for uniform density
over the union of the colliders (grid sampling, ``--grid`` mm) unless the module gives ``COM``.

``--mavic-mesh`` (default: the purchased reference mesh, if present) also writes the local Mavic 3 visual into
``assets/data/drones/mavic3/local/`` (git-ignored; seller's license: no redistribution, use only modified):
``mavic3_mesh.usdc`` (the reference mesh moved into ``body``, internal parts removed, decimated, painted with the
measured colors) and ``mavic3_with_mesh.usda`` (references ``mavic3.usda``, hides the piece visual, adds the mesh).
``assets/drones.py`` picks the local file when it exists.

Usage (from the repository root):

    uv run python scripts/build_drone_usd.py                  # both drones (+ local Mavic visual if the mesh exists)
    uv run python scripts/build_drone_usd.py --drone spry_plus
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from drone_grasp_rl.assets import drone_geometry as dg  # noqa: E402
from drone_grasp_rl.assets import mavic3, spry_plus  # noqa: E402

DRONES = {"mavic3": mavic3, "spry_plus": spry_plus}
DATA = REPO / "src/drone_grasp_rl/assets/data/drones"
ROOT = "/drone"
TORSIONAL_FRICTION = 0.02
"""[m] Newton torsional friction on the colliders (MuJoCo makes one contact per finger-piece pair; see the Iris)."""
ROTOR_LIMIT_DEG = 0.01
MAVIC_MESH = REPO / "outputs/drone_reference/mavic3/Mavic3Unfolded.stl"
MAVIC_MODEL_TO_BODY = np.array([[0, 1, 0, 15.25], [-1, 0, 0, 0], [0, 0, 1, -60.0], [0, 0, 0, 1]], float)
"""Reference mesh [mm, x right, y forward, z up, feet at z 0] -> Mavic ``body`` [mm] (a rotation, no mirror)."""

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--drone", choices=[*DRONES, "all"], default="all")
parser.add_argument("--grid", type=float, default=2.0, help="Grid step for the mass properties [mm].")
parser.add_argument("--mavic-mesh", type=Path, default=MAVIC_MESH, help="Purchased reference mesh (local only).")
parser.add_argument("--mesh-faces", type=int, default=60000, help="Faces kept in the local Mavic visual.")
args = parser.parse_args()


def hull(points_mm: np.ndarray) -> trimesh.Trimesh:
    h = trimesh.convex.convex_hull(points_mm / 1000.0)
    h.fix_normals()
    return h


def mass_properties(hulls: list[trimesh.Trimesh], mass: float, step_mm: float):
    """Uniform-density mass properties of the union of convex hulls: volume [m^3], COM [m], inertia about the COM."""
    lo = np.min([h.bounds[0] for h in hulls], axis=0)
    hi = np.max([h.bounds[1] for h in hulls], axis=0)
    s = step_mm / 1000.0
    axes = [np.arange(lo[i] + s / 2, hi[i], s) for i in range(3)]
    inside_pts = []
    for x in axes[0]:  # one slab at a time keeps the memory small
        g = np.stack(np.meshgrid([x], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        inside = np.zeros(len(g), bool)
        for h in hulls:
            n, d = h.face_normals, np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])
            inside |= np.all(g @ n.T - d <= 1e-9, axis=1)
        inside_pts.append(g[inside])
    p = np.vstack(inside_pts)
    vol = len(p) * s**3
    com = p.mean(0)
    r = p - com
    dm = mass / len(p)
    inertia = dm * (np.eye(3) * np.sum(r * r) - r.T @ r) + np.eye(3) * mass * s**2 / 6  # + the cells' own inertia
    return vol, com, inertia


def principal(inertia: np.ndarray):
    """Principal moments and the rotation (quaternion w, x, y, z) of the principal axes in the body frame."""
    w, v = np.linalg.eigh(inertia)
    v = v * np.where(np.diag(v) < 0, -1.0, 1.0)  # axes close to the body axes -> quaternion close to identity
    if np.linalg.det(v) < 0:
        v[:, 2] *= -1
    m = v
    t = np.trace(m)
    if t > 0:
        k = math.sqrt(t + 1.0) * 2
        q = (0.25 * k, (m[2, 1] - m[1, 2]) / k, (m[0, 2] - m[2, 0]) / k, (m[1, 0] - m[0, 1]) / k)
    else:
        i = int(np.argmax(np.diag(m)))
        j, n = (i + 1) % 3, (i + 2) % 3
        k = math.sqrt(1.0 + m[i, i] - m[j, j] - m[n, n]) * 2
        q = [0.0] * 4
        q[0] = (m[n, j] - m[j, n]) / k
        q[1 + i] = 0.25 * k
        q[1 + j] = (m[j, i] + m[i, j]) / k
        q[1 + n] = (m[n, i] + m[i, n]) / k
    return w, tuple(q)


def new_stage(path: Path, comment: str) -> Usd.Stage:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetMetadata("comment", comment)
    return stage


def looks(stage, colors: dict) -> dict:
    out = {}
    for name, rgba in colors.items():
        # A material named like a link (``body``, ``rotorN``) also matches ``/Drone/<link>`` patterns: the PhysX contact
        # sensor filter ``{ENV_REGEX_NS}/Drone/body`` then found two entries per env and the grasp task failed to build.
        if name == "body" or name.startswith("rotor"):
            raise ValueError(f"material name {name!r} is also a link name; rename the color (e.g. 'paint')")
        mat = UsdShade.Material.Define(stage, f"{ROOT}/Looks/{name}")
        sh = UsdShade.Shader.Define(stage, f"{ROOT}/Looks/{name}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
        if len(rgba) == 4:  # translucent (opacity < 1)
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        out[name] = mat
    return out


def mesh_prim(stage, path: str, m: trimesh.Trimesh, offset=(0.0, 0.0, 0.0)) -> UsdGeom.Mesh:
    prim = UsdGeom.Mesh.Define(stage, path)
    pts = Vt.Vec3fArray([Gf.Vec3f(*(p - offset)) for p in m.vertices])
    prim.CreatePointsAttr(pts)
    prim.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))  # the renderer culls meshes without an extent
    prim.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
    prim.CreateFaceVertexIndicesAttr(Vt.IntArray(m.faces.flatten().tolist()))
    prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return prim


def prop_disk(radius_mm: float, height_mm: float, sides: int = 32) -> trimesh.Trimesh:
    """Disk swept by a propeller, centered on the hub [m]."""
    a = np.linspace(0.0, 2 * math.pi, sides, endpoint=False)
    ring = np.c_[radius_mm * np.cos(a), radius_mm * np.sin(a)]
    pts = np.vstack([np.c_[ring, np.full(sides, z)] for z in (-height_mm / 2, height_mm / 2)])
    return hull(pts)


def rigid_body(stage, path: str, pos, mass: float, com, moments, quat):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
    xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    prim = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    prim.CreateAttribute("physics:velocity", Sdf.ValueTypeNames.Vector3f).Set(Gf.Vec3f(0.0))
    prim.CreateAttribute("physics:angularVelocity", Sdf.ValueTypeNames.Vector3f).Set(Gf.Vec3f(0.0))
    mapi = UsdPhysics.MassAPI.Apply(prim)
    mapi.CreateMassAttr(float(mass))
    mapi.CreateCenterOfMassAttr(Gf.Vec3f(*[float(v) for v in com]))
    mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in moments]))
    mapi.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[0]), Gf.Vec3f(*[float(v) for v in quat[1:]])))
    return prim


def build(name: str, mod):
    out = DATA / name / f"{name}.usda"
    shift = np.array(mod.SHIFT, float)
    body = [(n, p, pts) for n, p, pts in dg.expand(mod.BODY, shift)]
    props = [(n, p, pts) for n, p, pts in dg.expand(mod.PROPS, shift)]
    hulls = {n: hull(pts) for n, _, pts in body + props}
    colliders = [hulls[n] for n, p, _ in body if p.collide]

    body_mass = mod.MASS - 4 * mod.ROTOR_MASS
    vol, com, inertia = mass_properties(colliders, body_mass, args.grid)
    if mod.COM is not None:
        r = com - np.array(mod.COM)
        inertia = inertia + body_mass * (np.eye(3) * (r @ r) - np.outer(r, r))
        com = np.array(mod.COM)
    moments, quat = principal(inertia)

    stage = new_stage(out, f"Generated by scripts/build_drone_usd.py from assets/{name}.py. Do not edit by hand.")
    root = UsdGeom.Xform.Define(stage, ROOT)
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    mats = looks(stage, mod.COLORS)

    contact = UsdShade.Material.Define(stage, f"{ROOT}/Looks/contact")
    capi = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    capi.CreateStaticFrictionAttr().Set(1.0)
    capi.CreateDynamicFrictionAttr().Set(1.0)
    contact.GetPrim().CreateAttribute("newton:torsionalFriction", Sdf.ValueTypeNames.Float).Set(TORSIONAL_FRICTION)

    bpath = f"{ROOT}/body"
    rigid_body(stage, bpath, (0.0, 0.0, 0.0), body_mass, com, moments, quat)
    UsdGeom.Xform.Define(stage, f"{bpath}/visual")
    UsdGeom.Xform.Define(stage, f"{bpath}/collision")
    for n, p, _ in body:
        vis = mesh_prim(stage, f"{bpath}/visual/{n}", hulls[n])
        UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(mats[p.material])
        if p.collide:
            col = mesh_prim(stage, f"{bpath}/collision/{n}", hulls[n])
            col.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(col.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
            UsdShade.MaterialBindingAPI.Apply(col.GetPrim()).Bind(
                contact, UsdShade.Tokens.weakerThanDescendants, materialPurpose="physics"
            )

    r_mass, r_rad = mod.ROTOR_MASS, mod.PROP_RADIUS / 1000.0
    r_moments = (r_mass * r_rad**2 / 6, r_mass * r_rad**2 / 6, r_mass * r_rad**2 / 3)
    for i in range(4):
        hub = np.array(mod.PROP_HUBS[i], float) / 1000.0  # PROP_HUBS are in body
        rpath = f"{ROOT}/rotor{i}"
        rigid_body(stage, rpath, hub, r_mass, (0.0, 0.0, 0.0), r_moments, (1.0, 0.0, 0.0, 0.0))
        UsdGeom.Xform.Define(stage, f"{rpath}/visual")
        # the spinning propeller as one thin disk collider (blades turn ~500 deg per physics step at hover, so they
        # are not collided one by one); on the rotor link so its contacts are told apart from the body's
        UsdGeom.Xform.Define(stage, f"{rpath}/collision")
        disk = mesh_prim(stage, f"{rpath}/collision/disk", prop_disk(mod.PROP_RADIUS, mod.PROP_DISK_HEIGHT))
        disk.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(disk.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(disk.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        UsdShade.MaterialBindingAPI.Apply(disk.GetPrim()).Bind(
            contact, UsdShade.Tokens.weakerThanDescendants, materialPurpose="physics"
        )
        for n, p, _ in props:
            if p.link == f"rotor{i}":
                vis = mesh_prim(stage, f"{rpath}/visual/{n}", hulls[n], offset=hub)
                UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(mats[p.material])
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{rpath}/joint{i}")
        joint.CreateBody0Rel().SetTargets([bpath])
        joint.CreateBody1Rel().SetTargets([rpath])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in hub]))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateAxisAttr("Z")
        joint.CreateLowerLimitAttr(-ROTOR_LIMIT_DEG)
        joint.CreateUpperLimitAttr(ROTOR_LIMIT_DEG)
    stage.GetRootLayer().Save()

    allm = trimesh.util.concatenate(colliders)
    lo, hi = allm.bounds * 1000
    print(
        f"[{name}] wrote {out.relative_to(REPO)}: {len(body)} body pieces ({len(colliders)} colliders), "
        f"{len(props)} prop pieces"
    )
    print(
        f"[{name}] colliders x[{lo[0]:.1f},{hi[0]:.1f}] y[{lo[1]:.1f},{hi[1]:.1f}] z[{lo[2]:.1f},{hi[2]:.1f}] mm, "
        f"volume {vol * 1e6:.0f} cm^3, body mass {body_mass:.3f} kg (density {body_mass / vol:.0f} kg/m^3)"
    )
    print(
        f"[{name}] COM {np.round(com * 1000, 1).tolist()} mm, principal inertia {np.round(moments * 1e6, 1).tolist()} "
        f"x1e-6 kg m^2, axes quat (w, x, y, z) {np.round(quat, 4).tolist()}"
    )
    return hulls


def mavic_local_visual(mesh_path: Path):
    """Reference mesh -> local visual layer (internal parts removed, decimated, painted). Never committed."""
    import fast_simplification

    ldir = DATA / "mavic3/local"
    ldir.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(mesh_path, force="mesh")
    m.apply_transform(MAVIC_MODEL_TO_BODY)
    parts = m.split(only_watertight=False)

    # keep the parts seen from outside: axis-aligned rays on a 1.5 mm grid from the 6 sides (diagonal rays make the
    # ray-box candidate lists of trimesh's pure-Python ray tracer explode)
    big = trimesh.util.concatenate(parts)
    owner = np.concatenate([np.full(len(p.faces), i) for i, p in enumerate(parts)])
    seen = np.zeros(len(parts), bool)
    lo, hi = big.bounds
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        U, V = np.meshgrid(np.arange(lo[a], hi[a], 1.5), np.arange(lo[b], hi[b], 1.5))
        for sign in (1.0, -1.0):
            o = np.zeros((U.size, 3))
            o[:, a], o[:, b] = U.ravel(), V.ravel()
            o[:, ax] = lo[ax] - 10 if sign > 0 else hi[ax] + 10
            d = np.zeros(3)
            d[ax] = sign
            _, _, tri = big.ray.intersects_location(o, np.tile(d, (len(o), 1)), multiple_hits=False)
            seen[np.unique(owner[tri])] = True
    kept = [p for p, s in zip(parts, seen, strict=True) if s]

    # paint: propellers (flat parts reaching far out) with orange tips, gimbal camera dark, arms / motors / legs (parts
    # centered outside the body width) darker gray, the rest the body paint
    groups = {"paint": [], "arm": [], "dark": [], "prop": [], "prop_tip": []}
    hubs = np.array([mavic3.MOTORS[i] for i in range(4)])
    for p in kept:
        c = p.bounds.mean(0)
        far_out = np.min(np.linalg.norm(hubs - c[:2], axis=1)) < mavic3.PROP_RADIUS and abs(c[1]) > 60
        if far_out and p.extents[2] < 21 and max(p.extents[:2]) > 80:  # blades (not the flat top shell)
            r = np.min(np.linalg.norm(p.triangles_center[:, None, :2] - hubs[None], axis=2), axis=1)
            tip = r > mavic3.PROP_RADIUS - 12
            groups["prop"].append(p.submesh([np.where(~tip)[0]], append=True))
            if tip.any():
                groups["prop_tip"].append(p.submesh([np.where(tip)[0]], append=True))
        elif c[0] > 108 and abs(c[1]) < 23 and -30 < c[2] < 11 and p.extents.max() < 45:
            groups["dark"].append(p)
        elif abs(c[1]) > 55:
            groups["arm"].append(p)
        else:
            groups["paint"].append(p)
    n_in = sum(len(p.faces) for p in kept)
    stage = new_stage(ldir / "mavic3_mesh.usdc", "Local only (purchased reference mesh, modified): never commit.")
    root = UsdGeom.Xform.Define(stage, "/mesh")
    stage.SetDefaultPrim(root.GetPrim())
    mats = {}
    for gname, items in groups.items():
        if not items:
            continue
        g = trimesh.util.concatenate(items)
        target = max(200, int(len(g.faces) * args.mesh_faces / n_in))
        if len(g.faces) > target and not gname.startswith("prop"):  # thin blades break up when decimated
            v, f = fast_simplification.simplify(g.vertices, g.faces, 1.0 - target / len(g.faces))
            g = trimesh.Trimesh(v, f)
        g.apply_scale(1e-3)
        prim = mesh_prim(stage, f"/mesh/{gname}", g)
        if gname not in mats:
            mats.update(looks_at(stage, "/mesh/Looks", {gname: mavic3.COLORS[gname]}))
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mats[gname])
        print(f"[mavic3 local] {gname}: {len(g.faces)} faces")
    stage.GetRootLayer().Save()

    wrap = new_stage(
        ldir / "mavic3_with_mesh.usda",
        "Local only: mavic3.usda with the modified reference mesh as visual. Never commit.",
    )
    d = wrap.DefinePrim(ROOT, "Xform")
    d.GetReferences().AddReference("../mavic3.usda")
    wrap.SetDefaultPrim(d)
    wrap.OverridePrim(f"{ROOT}/body/visual").SetActive(False)
    for i in range(4):
        wrap.OverridePrim(f"{ROOT}/rotor{i}/visual").SetActive(False)
    mesh = wrap.DefinePrim(f"{ROOT}/body/visual_mesh", "Xform")
    mesh.GetReferences().AddReference("./mavic3_mesh.usdc")
    wrap.GetRootLayer().Save()
    print(
        f"[mavic3 local] {len(kept)}/{len(parts)} parts kept (internal ones dropped), {n_in} -> ~{args.mesh_faces} "
        f"faces; wrote {(ldir / 'mavic3_with_mesh.usda').relative_to(REPO)}"
    )


def looks_at(stage, scope: str, colors: dict) -> dict:
    out = {}
    for name, rgb in colors.items():
        mat = UsdShade.Material.Define(stage, f"{scope}/{name}")
        sh = UsdShade.Shader.Define(stage, f"{scope}/{name}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb[:3]))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        out[name] = mat
    return out


def main():
    names = list(DRONES) if args.drone == "all" else [args.drone]
    for n in names:
        build(n, DRONES[n])
    if "mavic3" in names:
        if args.mavic_mesh.exists():
            mavic_local_visual(args.mavic_mesh)
        else:
            print(f"[mavic3 local] no reference mesh at {args.mavic_mesh}: only the piece visual")


if __name__ == "__main__":
    main()
