"""Gazebo (gz-sim, SDF 1.9) models of the measured drones, read from their USDs; no simulator needed.

The USD (``scripts/build_drone_usd.py``) is the single source: what Isaac simulates is what Gazebo gets. Per drone,
``assets/data/drones/<name>/gazebo/<name>/`` (a Gazebo model folder: put ``.../gazebo`` on ``GZ_SIM_RESOURCE_PATH``):

    model.config, model.sdf
    meshes/visual/<link>_<material>.obj   visual pieces per link and material, flat normals, link frame
    meshes/collision/<piece>.stl          the body colliders (convex hulls, body frame)
    flight.yaml                           mass properties and thrust model for the PX4 bridge (same keys as the
                                          Isaac export the Gazebo Iris uses, ``isaac_flight.yaml``)

Layout like the Gazebo Iris of the sim2sim workspace (``iris_075``), so the models swap with it:

    body            USD body mass / COM / inertia, visuals, convex hull colliders, contact sensor /drone/contacts
    rotor0..3       at the USD rotor poses, USD rotor mass properties, propeller visuals, collider = the disk the
                    spinning propeller sweeps as a cylinder (radius and height of the USD disk), /drone/contacts
    rotorN_joint    revolute body -> rotorN about z, no limits (the sim2sim DroneLockstep plugin sets its speed;
                    Isaac locks it at +-0.01 deg)
    plugins         DetachableJoint (body held on the world model ``drone_anchor``: /drone/attach, /drone/detach,
                    /drone/state), DroneLockstep (sim2sim PX4 bridge, port 4570), OdometryPublisher (/drone/odometry)

Friction = the USD contact material (static friction). Colors = the USD UsdPreviewSurface inputs (linear), a USD
opacity < 1 becomes the visual's transparency.

Thrust model and PX4 values in ``flight.yaml`` = what the Isaac PX4 controller flies the drone with:
``tasks/grasp/drone_flight.py`` ``use_drone()`` applied to a ``DronePX4ControllerCfg`` (rotor constants, top rotor
speed and drag of ``DRONE_FLIGHT``, motor map from the idle speed, motor time constants, ``MPC_THR_HOVER`` /
``MPC_TKO_RAMP_T`` / ``MC_YAWRATE_MAX``, and the rate gain scaling references incl. the hover thrust and moment slopes).
The rotor values are estimates (static propeller coefficients and an assumed thrust-to-weight ratio), not identified on
the real drones.

ArUco variants (``assets/drone_markers.py``, ``<drone>_aruco.usda``) give a model ``<drone>_aruco`` next to the plain
one: the marker face as a textured OBJ + MTL (Gazebo takes its material from the MTL) and the marker frame as an SDF
``<frame>`` attached to the body. The plain models are not changed by them.

The Mavic 3 local visual (``mavic3/local/mavic3_with_mesh.usda``, purchased mesh, never committed) gives a second
model ``mavic3_mesh`` in ``mavic3/local/gazebo/`` (git-ignored), same physics.

Usage (from the repository root):

    uv run python scripts/build_drone_sdf.py                  # both drones (+ local Mavic model if present)
    uv run python scripts/build_drone_sdf.py --drone spry_plus
"""

import argparse
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
import yaml
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from drone_grasp_rl.assets import drone_markers as dm  # noqa: E402
from drone_grasp_rl.tasks.grasp.drone_flight import DRONE_FLIGHT, use_drone  # noqa: E402
from drone_grasp_rl.tasks.grasp.mdp.drone_px4 import DronePX4ControllerCfg  # noqa: E402

DATA = REPO / "src/drone_grasp_rl/assets/data/drones"
ROOT = "/drone"
ROTORS = [f"rotor{i}" for i in range(4)]
ROTOR_DIRECTIONS = (-1, -1, 1, 1)
"""Reaction torque sign per rotor, PX4 quad-x order (``tasks/grasp/mdp/drone_px4.py`` ``rotor_directions``)."""
ROUGHNESS = 0.55

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--drone", choices=["mavic3", "spry_plus", "all"], default="all")


def quat_R(q) -> np.ndarray:
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def mass_of(prim) -> dict:
    """USD MassAPI -> mass, COM, full inertia about the COM (link frame)."""
    m = UsdPhysics.MassAPI(prim)
    R = quat_R(m.GetPrincipalAxesAttr().Get())
    d = np.array(m.GetDiagonalInertiaAttr().Get(), float)
    # the rotors are flat disks (Ixx + Iyy = Izz, the edge of the triangle inequality): float32 rounding in the USD
    # makes sdformat reject them, so lift the small moments to 1e-4 inside the bound
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        lack = d[k] * (1 + 1e-4) - d[i] - d[j]
        if lack > 0:
            d[i], d[j] = d[i] + lack / 2, d[j] + lack / 2
    inertia = R @ np.diag(d) @ R.T
    return {"mass": float(m.GetMassAttr().Get()), "com": np.array(m.GetCenterOfMassAttr().Get(), float), "I": inertia}


def color_of(mesh) -> tuple[str, tuple, float]:
    mat = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    sh = UsdShade.Shader(mat.GetPrim().GetChildren()[0])
    rgb = tuple(float(v) for v in sh.GetInput("diffuseColor").Get())
    op = sh.GetInput("opacity")
    return mat.GetPrim().GetName(), rgb, float(op.Get()) if op else 1.0


def texture_of(mesh) -> Path | None:
    """Image file of a UsdUVTexture in the bound material, else None (plain color)."""
    mat = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    for c in mat.GetPrim().GetChildren():
        sh = UsdShade.Shader(c)
        if sh and sh.GetIdAttr().Get() == "UsdUVTexture":
            return Path(sh.GetInput("file").Get().resolvedPath)
    return None


def textured_obj(path: Path, prim, m: trimesh.Trimesh, tex: Path):
    """Textured mesh (the marker sticker) -> OBJ with UVs + MTL (map_Kd) + the image, like the sim2sim AprilTag
    plate; the SDF visual then has no material of its own, Gazebo takes the MTL."""
    st = np.array(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get(), float)
    lines = [f"# {prim.GetPath()} (textured, {tex.name})", f"mtllib {path.stem}.mtl", "usemtl marker"]
    lines += [f"v {fmt(v, '{:.6f}')}" for v in m.vertices] + [f"vt {u:.6f} {w:.6f}" for u, w in st]
    lines += [f"vn {fmt(n, '{:.6f}')}" for n in m.vertex_normals]
    lines += ["f " + " ".join(f"{i + 1}/{i + 1}/{i + 1}" for i in f) for f in m.faces]
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".mtl").write_text(
        f"newmtl marker\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nNs 1\nillum 1\nmap_Kd {tex.name}\n"
    )
    shutil.copy(tex, path.parent / tex.name)


def body_frames(stage) -> list[str]:
    """Xforms named ``*_frame`` under the body (marker frames) -> SDF ``<frame>`` elements."""
    cache = UsdGeom.XformCache()
    body = stage.GetPrimAtPath(f"{ROOT}/body")
    to_body = np.array(cache.GetLocalToWorldTransform(body).GetInverse(), float)
    out = []
    for p in body.GetChildren():
        if not (p.IsA(UsdGeom.Xform) and p.GetName().endswith("_frame")):
            continue
        T = np.array(cache.GetLocalToWorldTransform(p), float) @ to_body
        R, t = T[:3, :3].T, T[3, :3]  # USD rows are the images of the axes
        rpy = (math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1.0, min(1.0, -R[2, 0]))), math.atan2(R[1, 0], R[0, 0]))
        out.append(f"""    <frame name="{p.GetName()}" attached_to="body">
      <pose relative_to="body">{fmt(t)} {fmt(rpy)}</pose>
    </frame>""")
    return out


def link_meshes(stage, link: str):
    """Active meshes under a link, in the link frame: (prim, trimesh, is_collider)."""
    cache = UsdGeom.XformCache()
    link_prim = stage.GetPrimAtPath(f"{ROOT}/{link}")
    to_link = np.array(cache.GetLocalToWorldTransform(link_prim).GetInverse(), float)
    out = []
    for p in Usd.PrimRange(link_prim):
        if not p.IsA(UsdGeom.Mesh):
            continue
        g = UsdGeom.Mesh(p)
        T = np.array(cache.GetLocalToWorldTransform(p), float) @ to_link  # USD row vectors: v' = v T
        v = np.array(g.GetPointsAttr().Get(), float)
        v = np.c_[v, np.ones(len(v))] @ T
        f = np.array(g.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
        out.append((p, trimesh.Trimesh(v[:, :3], f, process=False), p.HasAPI(UsdPhysics.CollisionAPI)))
    return out


def fmt(a, f="{:.7f}") -> str:
    return " ".join(f.format(float(x)) for x in a)


def inertial(L: dict, ind: str) -> str:
    c, J = L["com"], L["I"]
    return f"""{ind}<inertial>
{ind}  <pose>{fmt(c, "{:.8f}")} 0 0 0</pose>
{ind}  <mass>{L["mass"]:.6f}</mass>
{ind}  <inertia>
{ind}    <ixx>{J[0, 0]:.8e}</ixx><ixy>{J[0, 1]:.8e}</ixy><ixz>{J[0, 2]:.8e}</ixz>
{ind}    <iyy>{J[1, 1]:.8e}</iyy><iyz>{J[1, 2]:.8e}</iyz><izz>{J[2, 2]:.8e}</izz>
{ind}  </inertia>
{ind}</inertial>"""


def visual(name: str, uri: str, rgb, opacity: float, ind: str) -> str:
    col = fmt(rgb, "{:.6g}")
    tr = f"\n{ind}  <transparency>{1.0 - opacity:.3g}</transparency>" if opacity < 1.0 else ""
    return f"""{ind}<visual name="{name}">
{ind}  <geometry><mesh><uri>{uri}</uri></mesh></geometry>
{ind}  <material>
{ind}    <ambient>{col} 1</ambient><diffuse>{col} {opacity:.3g}</diffuse><specular>1 1 1 1</specular>
{ind}    <pbr><metal><roughness>{ROUGHNESS:g}</roughness><metalness>0</metalness></metal></pbr>
{ind}  </material>{tr}
{ind}</visual>"""


def collision(name: str, geometry: str, mu: float, ind: str) -> str:
    return f"""{ind}<collision name="{name}">
{ind}  <geometry>{geometry}</geometry>
{ind}  <surface><friction><ode><mu>{mu:g}</mu><mu2>{mu:g}</mu2></ode></friction></surface>
{ind}</collision>"""


def contact(names: list[str], ind: str) -> str:
    coll = "\n".join(f"{ind}    <collision>{n}</collision>" for n in names)
    return f"""{ind}<sensor name="contacts" type="contact">
{ind}  <always_on>true</always_on><update_rate>240</update_rate><topic>/drone/contacts</topic>
{ind}  <contact>
{coll}
{ind}    <topic>/drone/contacts</topic>
{ind}  </contact>
{ind}</sensor>"""


def combined(links: dict, pos: dict):
    """Whole-drone mass, COM and inertia about it (body frame; links are translated, not rotated)."""
    M = sum(L["mass"] for L in links.values())
    cw = {n: L["com"] + pos[n] for n, L in links.items()}
    com = sum(L["mass"] * cw[n] for n, L in links.items()) / M
    inertia = np.zeros((3, 3))
    for n, L in links.items():
        r = cw[n] - com
        inertia += L["I"] + L["mass"] * (r @ r * np.eye(3) - np.outer(r, r))
    return M, com, inertia


def build(name: str, usd: Path, out: Path, model: str, about: str):
    stage = Usd.Stage.Open(str(usd))
    if out.exists():
        shutil.rmtree(out)
    (out / "meshes/visual").mkdir(parents=True)
    (out / "meshes/collision").mkdir(parents=True)
    uri = f"model://{model}"
    contact_mat = stage.GetPrimAtPath(f"{ROOT}/Looks/contact")
    mu = float(UsdPhysics.MaterialAPI(contact_mat).GetStaticFrictionAttr().Get())

    links, pos, xml, n_col = {}, {}, [], {}
    for link in ["body", *ROTORS]:
        prim = stage.GetPrimAtPath(f"{ROOT}/{link}")
        links[link] = mass_of(prim)
        pos[link] = np.array(prim.GetAttribute("xformOp:translate").Get(), float)
        vis, cols, textured = {}, [], []
        for p, m, is_col in link_meshes(stage, link):
            if is_col:
                cols.append((p.GetName(), m))
            elif UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.default_:
                tex = texture_of(p)
                if tex is not None:
                    textured.append((f"{p.GetParent().GetName()}_{p.GetName()}", p, m, tex))
                else:
                    vis.setdefault(color_of(p), []).append(m)
        ind = "      "
        parts = [inertial(links[link], ind)]
        for vname, p, m, tex in textured:
            fname = f"{link}_{vname}.obj"
            textured_obj(out / "meshes/visual" / fname, p, m, tex)
            parts.append(f"""{ind}<visual name="{vname}">
{ind}  <geometry><mesh><uri>{uri}/meshes/visual/{fname}</uri></mesh></geometry>
{ind}</visual>""")
        for (mname, rgb, op), ms in sorted(vis.items()):
            g = trimesh.util.concatenate(ms)
            g.unmerge_vertices()  # flat shading: the pieces are faceted hulls
            fname = f"{link}_{mname}.obj"
            g.export(out / "meshes/visual" / fname, include_normals=True)
            parts.append(visual(mname, f"{uri}/meshes/visual/{fname}", rgb, op, ind))
        names = []
        for cname, m in cols:
            if link == "body":
                fname = f"{cname}.stl"
                m.convex_hull.export(out / "meshes/collision" / fname)
                geom = f"<mesh><uri>{uri}/meshes/collision/{fname}</uri></mesh>"
            else:  # the swept propeller disk -> exact cylinder
                r = float(np.linalg.norm(m.vertices[:, :2], axis=1).max())
                h = float(np.ptp(m.vertices[:, 2]))
                zc = float(m.vertices[:, 2].mean())
                geom = f"<cylinder><radius>{r:.5f}</radius><length>{h:.5f}</length></cylinder>"
                cname = "disk"
                if abs(zc) > 1e-6:
                    raise SystemExit(f"{link} disk not centered on the hub (z {zc})")
            names.append(cname)
            parts.append(collision(cname, geom, mu, ind))
        n_col[link] = len(names)
        parts.append(contact(names, ind))
        head = f'    <link name="{link}">'
        if link != "body":
            head += f'\n      <pose relative_to="body">{fmt(pos[link])} 0 0 0</pose>'
        xml.append(head + "\n" + "\n".join(parts) + "\n    </link>")
        if link != "body":
            xml.append(f"""    <joint name="{link}_joint" type="revolute">
      <parent>body</parent>
      <child>{link}</child>
      <axis>
        <xyz>0 0 1</xyz>
        <limit><lower>-1e16</lower><upper>1e16</upper><effort>-1</effort><velocity>-1</velocity></limit>
        <dynamics><damping>0</damping><friction>0</friction><spring_stiffness>0</spring_stiffness></dynamics>
      </axis>
    </joint>""")

    xml += body_frames(stage)
    joints = " ".join(f"{r}_joint" for r in ROTORS)
    sdf = f"""<?xml version="1.0"?>
<!-- Generated by drone_grasp_rl scripts/build_drone_sdf.py from {usd.name}. Do not edit. -->
<sdf version="1.9">
  <model name="{model}">
{chr(10).join(xml)}

    <!-- world-fixed hover: hold the body on the model "drone_anchor" (welded to the world) until /drone/detach -->
    <plugin filename="gz-sim-detachable-joint-system" name="gz::sim::systems::DetachableJoint">
      <parent_link>body</parent_link>
      <child_model>drone_anchor</child_model>
      <child_link>link</child_link>
      <attach_topic>/drone/attach</attach_topic>
      <detach_topic>/drone/detach</detach_topic>
      <output_topic>/drone/state</output_topic>
    </plugin>
    <!-- PX4 drone: lockstep with the sim2sim bridge node (rotor wrench on the body + prop joint speeds, thrust model
         in flight.yaml). Idle while no bridge is connected -->
    <plugin filename="OceanSim2simDroneLockstep" name="ocean_sim2sim::DroneLockstep">
      <link_name>body</link_name>
      <rotor_joints>{joints}</rotor_joints>
      <port>4570</port>
      <rate>120</rate>
      <timeout>10</timeout>
    </plugin>
    <!-- drone body pose (world) -->
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <odom_frame>world</odom_frame>
      <robot_base_frame>drone</robot_base_frame>
      <odom_publish_frequency>60</odom_publish_frequency>
      <odom_topic>/drone/odometry</odom_topic>
      <dimensions>3</dimensions>
    </plugin>
  </model>
</sdf>
"""
    (out / "model.sdf").write_text(sdf)
    (out / "model.config").write_text(f"""<?xml version="1.0"?>
<model>
  <name>{model}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author><name>drone_grasp_rl</name></author>
  <description>
    {about}
    Generated by drone_grasp_rl scripts/build_drone_sdf.py from {usd.name} (same links, mass properties, colliders
    as the Isaac asset). Thrust model in flight.yaml is an estimate.
  </description>
</model>
""")

    # flight values (PX4 bridge), same keys as the Isaac export of the Gazebo Iris
    M, com, inertia = combined(links, pos)
    model_values, px4 = px4_flight(name, M)
    flight = {
        "source": f"drone_grasp_rl scripts/build_drone_sdf.py from {usd.name}; drone body frame (FLU), SI units",
        "mass": round(M, 6),
        "com": [round(float(v), 7) for v in com],
        "inertia_about_com": [[round(float(v), 9) for v in row] for row in inertia],
        "link_masses": {n: round(L["mass"], 6) for n, L in links.items()},
        "rotors": [
            {
                "name": r,
                "position": [round(float(v), 6) for v in pos[r]],
                "thrust_axis": [0.0, 0.0, 1.0],
                "direction": d,
            }
            for r, d in zip(ROTORS, ROTOR_DIRECTIONS, strict=True)
        ],  # fmt: skip
        **model_values,
        "px4": px4,
        "links": {
            n: {
                "mass": round(L["mass"], 6),
                "com": [round(float(v), 7) for v in L["com"]],
                "inertia_about_com": [[round(float(v), 10) for v in row] for row in L["I"]],
                "pose_in_body": {"position": [round(float(v), 6) for v in pos[n]], "orientation_wxyz": [1, 0, 0, 0]},
            }
            for n, L in links.items()
        },
    }
    with open(out / "flight.yaml", "w") as f:
        f.write(f"# Generated by drone_grasp_rl scripts/build_drone_sdf.py from {usd.name}. Do not edit.\n")
        yaml.safe_dump(flight, f, sort_keys=False, width=120)

    w_hover = np.sqrt(M * 9.81 / (4 * flight["rotor_constant"]))
    w_max = flight["max_rotor_velocity"]
    print(f"[{model}] wrote {out.relative_to(REPO)}: body {n_col['body']} colliders, rotor disks "
          f"{[n_col[r] for r in ROTORS]}, friction {mu:g}")  # fmt: skip
    print(f"[{model}] mass {M:.4f} kg, COM {np.round(com * 1000, 2).tolist()} mm, inertia diag "
          f"{np.round(np.diag(inertia) * 1e6, 1).tolist()} x1e-6; hover {w_hover:.0f} rad/s "
          f"({w_hover / w_max:.0%} of max {w_max:.0f}); PX4 params {px4['params']}")  # fmt: skip


def px4_flight(drone: str, mass: float) -> tuple[dict, dict]:
    """Thrust model and ``px4`` block of ``flight.yaml``: ``use_drone()`` on a ``DronePX4ControllerCfg``, so Gazebo's
    PX4 bridge gets exactly the values the Isaac PX4 controller flies ``drone`` with."""
    f = DRONE_FLIGHT[drone]
    if abs(f.mass - mass) > 1e-3:
        raise ValueError(f"{drone}: DRONE_FLIGHT mass {f.mass} kg != USD mass {mass:.4f} kg")
    spawn = SimpleNamespace(usd_path=None)
    env_cfg = SimpleNamespace(scene=SimpleNamespace(drone=SimpleNamespace(spawn=spawn)),
                              actions=SimpleNamespace(drone_hover=DronePX4ControllerCfg()))  # fmt: skip
    use_drone(env_cfg, drone)
    c = env_cfg.actions.drone_hover
    per_rotor = lambda v: [float(v[0])] * 4 if len(v) == 1 else [float(x) for x in v]  # noqa: E731
    w_hover = math.sqrt(mass * 9.81 / (4 * c.rotor_constant))
    model = {
        "thrust_model_note": (
            f"ESTIMATE (not identified): tasks/grasp/drone_flight.py DRONE_FLIGHT['{drone}'] as use_drone() sets it "
            f"for DronePX4ControllerCfg: static propeller coefficients and an assumed thrust-to-weight ratio "
            f"{f.thrust_to_weight:.2f}; hover {w_hover:.0f} rad/s, motor command {f.hover_command:.3f}; Iris drag and "
            f"motor time constants"
        ),
        "rotor_constant": float(f"{c.rotor_constant:.9g}"),
        "rolling_moment_coefficient": float(f"{c.rolling_moment_coefficient:.9g}"),
        "max_rotor_velocity": float(f"{c.max_rotor_velocity:.9g}"),
        "linear_drag": [float(v) for v in c.linear_drag],
    }
    px4 = {
        "airframe": c.airframe,
        "input_offset": per_rotor(c.input_offset),
        "input_scaling": [float(f"{v:.9g}") for v in per_rotor(c.input_scaling)],
        "zero_position_armed": per_rotor(c.zero_position_armed),
        "rotor_geometry_from_sim": bool(c.rotor_geometry_from_sim),
        "rate_gain_scaling": {
            "enabled": bool(c.rate_gain_scaling),
            "reference_inertia": [float(v) for v in c.reference_inertia],
            "reference_arm_xy": [float(v) for v in c.reference_arm_xy],
            # thrust / moment change of one rotor per motor command around hover, 0.75x Iris: the bridge scales
            # MC_*RATE_K by the drone's own slopes over these (DronePX4Controller._airframe_params)
            "reference_hover_thrust_slope": float(f"{c.reference_hover_thrust_slope:.9g}"),
            "reference_hover_moment_slope": float(f"{c.reference_hover_moment_slope:.9g}"),
        },
        "downward_sensor_position": [0.0, 0.0, 0.0],
        "motor_dynamics": {"enabled": True, "tau_up": float(c.motor_tau_up), "tau_down": float(c.motor_tau_down)},
        "sensor_kinematics": "pose_difference",  # the only mode the sim2sim bridge ports
        "sensor_overrides": {},
        "params": {k: float(v) for k, v in c.params.items()},
    }
    return model, px4


def main():
    args = parser.parse_args()
    names = ["mavic3", "spry_plus"] if args.drone == "all" else [args.drone]
    about = {"spry_plus": "SwellPro SPRY+ (measured).", "mavic3": "DJI Mavic 3 (measured), piece visual."}
    for n in names:
        build(n, DATA / n / f"{n}.usda", DATA / n / "gazebo" / n, n, about[n])
    for drone in dm.MARKERS:  # ArUco variants (assets/drone_markers.py), next to the plain models
        if drone in names and dm.variant_usd_path(drone).exists():
            build(drone, dm.variant_usd_path(drone), DATA / drone / "gazebo" / f"{drone}_aruco", f"{drone}_aruco",
                  f"{about[drone]} With ArUco marker(s) under the body ({dm.DICTIONARY}).")  # fmt: skip
    local = DATA / "mavic3/local/mavic3_with_mesh.usda"
    if "mavic3" in names and local.exists():
        build("mavic3", local, DATA / "mavic3/local/gazebo/mavic3_mesh", "mavic3_mesh",
              "DJI Mavic 3, LOCAL ONLY visual from a purchased mesh (no redistribution): never commit.")  # fmt: skip


if __name__ == "__main__":
    main()
