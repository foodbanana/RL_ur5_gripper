# Arm assembly with wrist mount v2_ra: RB10-1300 (E model) + wrist mount v2_ra + RH-P12-RN(A) + D456 — source description

The URDF here is **generated** by `scripts/build_arm_assembly_urdf.py --mount v2_ra`; do not edit it by hand. It is
the v2 assembly (`../rb10_1300e_rh_p12_d456/README.md`: arm, `tool_flange`, flange seat and holes, bracket, gripper,
camera pose) with these differences:

| Part | v2_ra |
|---|---|
| `wrist_mount` | `../wrist_mount_v2_ra` (STL visual with the plug channel; collider: the convex plate, as v2), mass / CoM / inertia `assets/wrist_mount_v2_ra.py` (41.93 g, estimate) |
| `wrist_camera` | v2's pose (`wrist_mount_v2.camera_rear_mount_pose("d456")`, upright) |
| USB-C plug | right-angle head, box 9 x 34 x 12 mm (camera x, y, z) at (6.14, -47.01, -20.5) mm under the bottom face (`wrist_mount_v2_ra.plug_box_camera`), second visual and collider of `wrist_camera`; mass 0.010 kg merged into the body's inertial |
| optical frames | identical to v2 (color and depth: 0.000 mm, 0.000 deg at random poses) |

Mass: 37.759 kg in total, 0.664 kg on the flange (mount 0.042 estimate, bracket 0.080, gripper 0.416, D456 0.116,
plug 0.010).

USD: `scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v2_ra` (same options, gripper mimic fixup and the
`link6` / `wrist_mount` filtered pair as v2). Isaac Lab cfg: `assets/arms.py` `RB10_1300E_RH_P12_D456_V2_RA_CFG`
(prim paths `RB10_1300E_RH_P12_D456_PRIM_PATHS`); on the Stewart platform `mounted.rb10_on_stewart_v2_cfg(version,
mount="v2_ra")` (`mounted/rb10_1300e_rh_p12_d456_v2_ra_on_stewart_{sim,real}.usda`).

## Build and checks

```bash
uv run --project tools/cad --locked python tools/cad/wrist_mount_v2_ra.py
uv run python scripts/build_arm_assembly_urdf.py --mount v2_ra
uv run --extra isaacsim python scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v2_ra
uv run python scripts/build_mounted_robot_usd.py --name rb10_1300e_rh_p12_d456_v2_ra_on_stewart_sim
uv run python scripts/build_mounted_robot_usd.py --name rb10_1300e_rh_p12_d456_v2_ra_on_stewart_real
uv run --extra isaacsim python scripts/check_arm_assembly.py --backend isaacsim_physx --mount v2_ra
uv run python scripts/check_arm_assembly.py --backend newton_mjwarp --mount v2_ra
uv run --extra isaacsim python scripts/check_arm_on_stewart_v2.py --backend isaacsim_physx --version sim --mount v2_ra
```

Geometry (URDF meshes and colliders, 2026-12-29):

- Plug head to the nearest bodies (gripper open / closed): bracket 3.6 / 3.7 mm, `link6` 5.6 mm, gripper base
  9.5 mm, `link5` 46 mm.
- Tool vs arm links: home -21.3 mm (v2 -21.5) and the gripper-up pose [16.5, 5.4, 136.4, -51.8, -90, -163.5] deg
  clear; 300 random poses in the joint limits: contact in 57, the same poses as v2 (none only with v2_ra).

## Known gaps

- Plug size and mass are generic (a right-angle head a little larger than common ones); the hanging cable is not
  modeled.
- Mount mass is an estimate (v2's slicer mass scaled by volume).
- All gaps of the v2 assembly apply (simplified bracket, E-model arm).
- The Gazebo model (vrx_ws) is built from the v2 assembly; it has no plug.
