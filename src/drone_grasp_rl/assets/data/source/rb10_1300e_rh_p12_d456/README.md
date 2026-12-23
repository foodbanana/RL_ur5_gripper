# v2 arm assembly: RB10-1300 (E model) + wrist mount v2 + RH-P12-RN(A) + D456 — source description

The URDF here is **generated** by `scripts/build_arm_assembly_urdf.py` from the part sources; do not edit it by
hand. It copies no meshes: the mesh paths point into the sibling source folders, so the assembly follows the parts.

| Part | Source | Placement |
|---|---|---|
| arm `link0`..`link6` | `../rb10_1300e` (official rbpodo_ros2 E model, see its README) | as is |
| `tool_flange` (massless) | new | Control Box default TCP: link6 + (0, -0.1153, 0) m; +z tool axis (link6 -y), +x = link6 x, +y = link6 z; flange pin hole at -y |
| `wrist_mount` | `../wrist_mount_v2` (STL visual, plate collider), mass / CoM / inertia `assets/wrist_mount_v2.py` | on the physical flange face: `tool_flange` + 1.0 mm along +z (see below) |
| `gripper_bracket` | v1 `../ur5_rh_p12_d435i` URDF, unchanged | wrist_mount z 5 mm, 90 deg about z; gripper 10 mm above it |
| gripper `rh_p12_rn_*` | `../rh_p12_rn_a` (mimic followers, `rh_p12_rn_tcp` at z 0.11 m) | on the bracket |
| `wrist_camera` (D456 `rear_mount`, ROS camera_link axes) | mesh `../realsense/meshes/d455.stl`, mass `assets/cameras.py` | `wrist_mount_v2.camera_rear_mount_pose("d456")`: (11.5, 57.5, 5) mm, face tilted 10 deg |
| `wrist_camera_color_optical_frame`, `..._depth_optical_frame` | camera USD `cameras/d456/d456.usdc` | as in the camera USD |

Mass: 37.750 kg in total, 0.655 kg on the flange (mount 0.043 slicer estimate, bracket 0.080, gripper 0.416, D456
0.116). The arm gains (`assets/arms.py`) were designed for 0.66 kg on the flange plus a 1 kg drone.

## Mount seat (spigot) and orientation (flange holes)

The mount's Ø63.5 pocket with its 6.45 mm rim goes over the flange's Ø63 x 6.5 mm spigot (radial gap 0.24 mm), so
the plate bears on the spigot face and the rim stays 0.05 mm off the shoulder. The build script measures the spigot
in the official `link6` mesh and fails if the pocket does not clear it. The official STEP
(`RB10-1300E(E-Version).step`) gives the same spigot (face, Ø63 h7 with a 1 mm chamfer, shoulder 6.5 mm below); the
"5.5" in the flange drawing is the pin hole depth.

The flange face is 1.0 mm beyond the URDF `tcp` (= the drawing's 115.3 mm, the Control Box default TCP): at zero
the mesh and the STEP both put the face at y = -272.55 mm, the URDF `tcp` at -271.55 mm. The mount sits on the face
(the meshes do not overlap); `tool_flange` stays at the Control Box TCP, so a pose sent to the real arm means the
same point. Image: `outputs/drone_assets_preview/rb10/flange_spigot_section.png` (local).


The mount turns on the ISO 9409-1-50-4-M6 flange in 90 deg steps; the dowel pin fixes one. The build script reads
the holes from the official `link6` collision mesh (section 2 mm into the flange face) and fails if the mount's
holes do not land on them within 0.2 mm. Result: 4 x M6 (Ø4.9 tap drill) at 45 deg on PCD 50 under the mount's
Ø6.5 holes, off 0.02 mm; the Ø6 pin hole (depth 5.5 mm, link6 -z) under the mount's pin hole (0, -25) mm, off
0.03 mm. The camera tab therefore points to link6 +z.

Reading only the manual drawing (Appendix C, pin opposite the M12 connector) gave the opposite orientation; the
mesh was taken as the reference. Check the pin on the real N flange before printing.

The D456 rear M4 holes (datasheet: 95 mm apart, symmetric about the housing) land on the mount's Ø4.5 holes
(off 0.01 mm). The camera mesh has no rear holes, so this checks the placement, not the datasheet value.

## Build and checks

```bash
uv run python scripts/build_arm_assembly_urdf.py
uv run --extra isaacsim python scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456
uv run --extra isaacsim python scripts/check_arm_assembly.py --backend isaacsim_physx
uv run python scripts/check_arm_assembly.py --backend newton_mjwarp
```

`check_arm_assembly.py` (PhysX 8/8, Newton 8/8, 2026-12-23): names, mass, TCP and camera frames vs the URDF
(< 0.03 deg), finger-camera clearance (geometry: open 26.4 mm, closed 40.2 mm), gravity sag with the tool
(<= 0.057 deg, shoulder 185 N·m < rated 281), 0.5 deg step (settle <= 0.075 s), gripper close (65.0 deg, 62 deg
at 2.12 s, mimic error <= 0.02 deg, TCP still) and open (2.17 s).

## Known gaps

- The gripper bracket is the simplified v1 model (plate + square frame, no holes, no bolt heads).
- Mount mass is the slicer estimate; replace `wrist_mount_v2.PRINT_MASS` with the scale value of the print.
- Self collisions are on in `assets/arms.py` (2026-12-23; v1 had them off). Joint-connected bodies are filtered by
  the engines; the bolted `link6` / `wrist_mount` pair, whose colliders touch at the flange face, gets
  `physics:filteredPairs` from `scripts/convert_assets.py` (`BOLTED_PAIRS`). The fully closed fingers touch (~1 mm
  hull overlap), as the real ones. The finger-camera clearance is also checked geometrically.
- All arm gaps of `../rb10_1300e` (N vs E model, mass, armature, friction) apply.
