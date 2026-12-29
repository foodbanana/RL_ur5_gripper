# Arm assembly with wrist mount v3_demo: RB10-1300 (E model) + wrist mount v3_demo + RH-P12-RN(A) + D456 — source description

The URDF here is **generated** by `scripts/build_arm_assembly_urdf.py --mount v3_demo`; do not edit it by hand. It is the
v2 assembly (`../rb10_1300e_rh_p12_d456/README.md`: arm, `tool_flange`, flange seat and holes, bracket, gripper)
with these differences:

| Part | v3_demo |
|---|---|
| `wrist_mount` | `../wrist_mount_v3_demo` (STL visual; colliders: convex plate and plug cradle), mass / CoM / inertia `assets/wrist_mount_v3_demo.py` (39.97 g, estimate) |
| `wrist_camera` (D456 `rear_mount`, ROS camera_link axes) | `wrist_mount_v3_demo.camera_rear_mount_pose()`: (-11.5, 57.5, 5) mm, face tilted 10 deg, camera **upside down** (camera +y = mount -x, +z toward the tool axis) |
| USB-C plug | box 11 x 24 x 38 mm (camera x, y, z) under the camera's bottom face at the receptacle (`wrist_mount_v3_demo.plug_box_camera`), second visual and collider of `wrist_camera`; mass 0.012 kg merged into the body's inertial |
| optical frames | as in the camera USD, below the turned body: `wrist_camera_color_optical_frame` at v2's position, turned 180 deg about its z; `wrist_camera_depth_optical_frame` (left imager) 118 mm away from v2's, on the other side of the color lens |

Mass: 37.759 kg in total, 0.664 kg on the flange (mount 0.040 estimate, bracket 0.080, gripper 0.416, D456 0.116,
plug 0.012).

USD: `scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v3_demo` (same options, gripper mimic fixup and the
`link6` / `wrist_mount` filtered pair as v2). Isaac Lab cfg: `assets/arms.py` `RB10_1300E_RH_P12_D456_V3_DEMO_CFG` (prim
paths `RB10_1300E_RH_P12_D456_PRIM_PATHS`); on the Stewart platform `mounted.rb10_on_stewart_v2_cfg(version,
mount="v3_demo")` (`mounted/rb10_1300e_rh_p12_d456_v3_demo_on_stewart_{sim,real}.usda`).

## Build and checks

```bash
uv run python scripts/build_arm_assembly_urdf.py --mount v3_demo
uv run --extra isaacsim python scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v3_demo
uv run python scripts/build_mounted_robot_usd.py --name rb10_1300e_rh_p12_d456_v3_demo_on_stewart_sim
uv run python scripts/build_mounted_robot_usd.py --name rb10_1300e_rh_p12_d456_v3_demo_on_stewart_real
uv run --extra isaacsim python scripts/check_arm_assembly.py --backend isaacsim_physx --mount v3_demo
uv run python scripts/check_arm_assembly.py --backend newton_mjwarp --mount v3_demo
uv run --extra isaacsim python scripts/check_arm_on_stewart_v2.py --backend isaacsim_physx --version sim --mount v3_demo
```

Geometry (URDF colliders, 2026-12-29):

- Color optical frame equals v2's turned 180 deg about its optical axis (position difference 0.000 mm at random
  poses).
- USB keep-out (plug + 2 mm, 60 mm) clear of `link6`, bracket, gripper and `link5` (gripper open and closed).
- Camera body clearances as v2 (gripper base 11.7 mm, `link6` 9.0 mm, open fingers 26.4 mm); plug to `link6` 32.5 mm.
- Tool (camera + plug, mount + cradle) vs arm links: home and the gripper-up pose
  [16.5, 5.4, 136.4, -51.8, -90, -163.5] deg clear; 300 random poses in the joint limits: contact in 58 (v2 57),
  10 of them only with v3_demo.

## Known gaps

- Plug size and mass are generic (dual thumbscrew head); the hanging cable is not modeled.
- Mount mass is an estimate (v2's slicer mass scaled by volume).
- All gaps of the v2 assembly apply (simplified bracket, E-model arm).
- The Gazebo model (vrx_ws) is built from the v2 assembly; a v3_demo one is not made yet.
