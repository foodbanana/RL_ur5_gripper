# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rainbow Robotics RB10-1300 arm on its own (v2 component; the v1 UR5 robot in ``robots.py`` stays unchanged).

The USD is converted from ``data/source/rb10_1300e`` by ``scripts/convert_assets.py --assets rb10_1300e``: the
official **E-series** model ``rb10_1300e`` of RainbowRobotics/rbpodo_ros2 (see the source README). The real arm is
the discontinued N version (serial R1013-2108006, 2021-08, nameplate 33 kg); Rainbow Robotics has no N model and
says to use the published files. Known differences and gaps:

- wrist1 lateral offset: E model 148.4 mm, U model and the current dimension drawing 151.4 mm. Which one the N arm
  has is not known (3 mm at the TCP); check with ``rb10_tools probe`` (rb10_ws) on the real arm.
- link masses and inertias are the E values (links 34.2 kg + base 2.9 kg estimated = 37.1 kg E spec; the N arm is
  33 kg). Randomize them in training until identified.
- torque limits: official maximum torque (Rainbow Robotics support, 2026-12). The rated (continuous) torque is
  lower; :data:`RB10_1300E_RATED_TORQUE` for checks.
- no armature (rotor inertia x 100^2 gear ratio, not published), no joint friction.

Frames: root link ``link0`` (base mount face at z = 0, +z up). ``tcp`` is the tool flange face (link6 + 0.1153 m
along -y); the flange normal (tool axis) is link6 -y. The URDF ``tcp`` is massless, so it is a plain Xform in the USD.

Gains: :data:`RB10_1300E_STIFFNESS` / :data:`RB10_1300E_DAMPING` from ``scripts/compute_arm_gains.py`` (the v1 method of
``data_collection_ur5_gripper`` ``compute_gain_seed.py``): I = largest mass-matrix diagonal over random poses with
the v2 tool and a drone on the flange, w = max(settle 0.3 s, gravity sag 0.05 deg, 100 rad/s), K = I w^2,
D = 2 I w (critical). Units: N·m/rad, N·m·s/rad.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from . import DRONE_GRASP_RL_ASSETS_DIR
from .grippers import GRIPPER_JOINT_NAME, GRIPPER_MIMIC_JOINT_NAMES, RH_P12_RN_A_ACTUATORS

RB10_1300E_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "robots/rb10_1300e/rb10_1300e/rb10_1300e.usda"
"""Arm USD converted by ``scripts/convert_assets.py --assets rb10_1300e``."""

RB10_1300E_URDF_PATH = DRONE_GRASP_RL_ASSETS_DIR / "source/rb10_1300e/urdf/rb10_1300e.urdf"
"""Source URDF of the USD (root link ``link0``)."""

RB10_1300E_JOINT_NAMES = ["base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3"]
"""Arm joints in chain order (the rbpodo / Control Box order J0..J5)."""

RB10_1300E_BASE_BODY_NAME = "link0"
RB10_1300E_FLANGE_BODY_NAME = "link6"
RB10_1300E_FLANGE_OFFSET_POS = (0.0, -0.1153, 0.0)
"""Tool flange face center in :data:`RB10_1300E_FLANGE_BODY_NAME` [m] (URDF ``tcp``); the tool axis is link6 -y."""

RB10_1300E_MAX_TORQUE = {
    "base": 433.0,
    "shoulder": 433.0,
    "elbow": 204.0,
    "wrist1": 70.0,
    "wrist2": 70.0,
    "wrist3": 70.0,
}
"""Maximum joint torque [N·m] (Rainbow Robotics support, 2026-12: joints 0-1 433, 2 204, 3-5 70); the effort limits."""

RB10_1300E_RATED_TORQUE = {
    "base": 281.0,
    "shoulder": 281.0,
    "elbow": 140.0,
    "wrist1": 51.0,
    "wrist2": 51.0,
    "wrist3": 51.0,
}
"""Rated (continuous) joint torque [N·m] (same source). Not enforced; checks report time above it."""

RB10_1300E_MAX_VELOCITY = 3.14159
"""Joint speed limit [rad/s] = 180 deg/s, all joints (RB10-1300 manual v3_demo.2.1, Appendix A)."""

RB10_1300E_GEAR_RATIO = 100.0
"""Joint gear ratio (Rainbow Robotics support). The rotor inertia is not published, so no armature is set."""

RB10_1300E_STIFFNESS = {
    "base": 177553.3,
    "shoulder": 185619.2,
    "elbow": 65529.6,
    "wrist1": 6138.2,
    "wrist2": 4862.4,
    "wrist3": 563.4,
}
"""Joint stiffness [N·m/rad] (``scripts/compute_arm_gains.py``, 303 poses, arm alone and with tool + 1 kg drone).
Base and shoulder: I_max ~17.5 kg·m², w 100 rad/s; elbow and wrists: the 0.05 deg gravity-sag term. The v1 UR5
values have the same wrists and about 2-3x lower base / shoulder / elbow (the RB10 is longer and heavier)."""

RB10_1300E_DAMPING = {
    "base": 3551.07,
    "shoulder": 3575.29,
    "elbow": 980.93,
    "wrist1": 55.54,
    "wrist2": 39.83,
    "wrist3": 2.61,
}
"""Joint damping [N·m·s/rad] (``scripts/compute_arm_gains.py``)."""

RB10_1300E_ACTUATORS = {
    "arm": ImplicitActuatorCfg(
        joint_names_expr=RB10_1300E_JOINT_NAMES,
        stiffness=RB10_1300E_STIFFNESS,
        damping=RB10_1300E_DAMPING,
        joint_effort_limit=RB10_1300E_MAX_TORQUE,
        joint_velocity_limit=RB10_1300E_MAX_VELOCITY,
        armature=0.0,
        viscous_friction=0.0,
    ),
}
"""Arm actuator group, shared by the standalone arm and the v2 assembly."""

RB10_1300E_HOME_JOINT_POS = {
    "base": 0.0,
    "shoulder": 0.0,
    "elbow": 1.5708,
    "wrist1": 0.0,
    "wrist2": 1.5708,
    "wrist3": 0.0,
}
"""A neutral pose for tests [rad]: upper arm up, forearm horizontal, flange facing down."""

RB10_1300E_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Arm",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(RB10_1300E_USD_PATH),
        variants={"Physics": "physx"},
        # Held at the spawn pose (arm tests); the v2 assembly mounts link0 on the Stewart top plate instead.
        fix_root_link=True,
        activate_contact_sensors=True,
        # Self collisions on (as on the real robot): arm links, wrist mount, gripper and D456 collide with each other,
        # and on the Stewart platform (assets/mounted.py keeps these props) also with the platform. Joint-connected
        # bodies are filtered by PhysX / Newton, the bolted link6 / wrist_mount pair by the USD
        # (scripts/convert_assets.py BOLTED_PAIRS). The fully closed fingers touch each other (~1 mm), as the real ones.
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
                sleep_threshold=0.0,
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos=RB10_1300E_HOME_JOINT_POS),
    actuators=RB10_1300E_ACTUATORS,
    soft_joint_pos_limit_factor=1.0,
)
"""RB10-1300 (E model) alone, base fixed at the spawn pose, in :data:`RB10_1300E_HOME_JOINT_POS`."""


# --- v2 arm assembly: RB10 + wrist mount v2 + gripper bracket + RH-P12-RN(A) + D456 ---------------------------------

RB10_1300E_RH_P12_D456_USD_PATH = (
    DRONE_GRASP_RL_ASSETS_DIR / "robots/rb10_1300e_rh_p12_d456/rb10_1300e_rh_p12_d456/rb10_1300e_rh_p12_d456.usda"
)
"""Assembly USD: ``scripts/build_arm_assembly_urdf.py``, then
``scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456``."""

RB10_1300E_RH_P12_D456_URDF_PATH = (
    DRONE_GRASP_RL_ASSETS_DIR / "source/rb10_1300e_rh_p12_d456/urdf/rb10_1300e_rh_p12_d456.urdf"
)
"""Generated source URDF of the assembly (root link ``link0``)."""

_WRIST = "Geometry/link0/link1/link2/link3/link4/link5/link6/tool_flange/wrist_mount"

RB10_1300E_RH_P12_D456_PRIM_PATHS = {
    "tool_flange": "Geometry/link0/link1/link2/link3/link4/link5/link6/tool_flange",
    "wrist_mount": _WRIST,
    "rh_p12_rn_base": f"{_WRIST}/gripper_bracket/rh_p12_rn_base",
    "rh_p12_rn_r1": f"{_WRIST}/gripper_bracket/rh_p12_rn_base/rh_p12_rn_r1",
    "rh_p12_rn_r2": f"{_WRIST}/gripper_bracket/rh_p12_rn_base/rh_p12_rn_r1/rh_p12_rn_r2",
    "rh_p12_rn_l1": f"{_WRIST}/gripper_bracket/rh_p12_rn_base/rh_p12_rn_l1",
    "rh_p12_rn_l2": f"{_WRIST}/gripper_bracket/rh_p12_rn_base/rh_p12_rn_l1/rh_p12_rn_l2",
    "rh_p12_rn_tcp": f"{_WRIST}/gripper_bracket/rh_p12_rn_base/rh_p12_rn_tcp",
    "wrist_camera": f"{_WRIST}/wrist_camera",
    "wrist_camera_color_optical_frame": f"{_WRIST}/wrist_camera/wrist_camera_color_optical_frame",
    "wrist_camera_depth_optical_frame": f"{_WRIST}/wrist_camera/wrist_camera_depth_optical_frame",
}
"""Prim paths below the robot prim (contact sensors and cameras need the full nested path). The wrist camera sensor
goes under ``wrist_camera_color_optical_frame`` with the ROS convention and no offset (intrinsics:
``cameras.pinhole_spawn_cfg(cameras.D456)``)."""

RB10_1300E_RH_P12_D456_TOOL_MASS = 0.6547
"""[kg] on the flange: mount 0.0427 (slicer) + bracket 0.080 + gripper 0.416 + D456 0.116 (the gain design assumed
0.66 kg)."""

RB10_1300E_RH_P12_D456_CFG = RB10_1300E_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=RB10_1300E_CFG.spawn.replace(usd_path=str(RB10_1300E_RH_P12_D456_USD_PATH)),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={**RB10_1300E_HOME_JOINT_POS, GRIPPER_JOINT_NAME: 0.0, **{j: 0.0 for j in GRIPPER_MIMIC_JOINT_NAMES}},
    ),
    actuators={**RB10_1300E_ACTUATORS, **RH_P12_RN_A_ACTUATORS},
)
"""v2 arm assembly, base fixed at the spawn pose (the Stewart top plate later), home pose, gripper open. Arm drives
from :data:`RB10_1300E_ACTUATORS`, gripper drives from ``grippers.RH_P12_RN_A_ACTUATORS`` (leader ``rh_r1_joint``)."""


# --- wrist mount v3_demo: the same assembly with the D456 upside down and its straight USB-C plug -------------------

RB10_1300E_RH_P12_D456_V3_DEMO_USD_PATH = (
    DRONE_GRASP_RL_ASSETS_DIR
    / "robots/rb10_1300e_rh_p12_d456_v3_demo/rb10_1300e_rh_p12_d456_v3_demo/rb10_1300e_rh_p12_d456_v3_demo.usda"
)
"""Assembly USD: ``scripts/build_arm_assembly_urdf.py --mount v3_demo``, then
``scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v3_demo``."""

RB10_1300E_RH_P12_D456_V3_DEMO_URDF_PATH = (
    DRONE_GRASP_RL_ASSETS_DIR / "source/rb10_1300e_rh_p12_d456_v3_demo/urdf/rb10_1300e_rh_p12_d456_v3_demo.urdf"
)
"""Generated source URDF of the v3_demo assembly (root link ``link0``)."""

RB10_1300E_RH_P12_D456_V3_DEMO_TOOL_MASS = 0.6640
"""[kg] on the flange: mount v3_demo 0.0400 (estimate) + bracket 0.080 + gripper 0.416 + D456 0.116 + USB-C plug 0.012
(generic)."""

RB10_1300E_RH_P12_D456_V3_DEMO_CFG = RB10_1300E_RH_P12_D456_CFG.replace(
    spawn=RB10_1300E_RH_P12_D456_CFG.spawn.replace(usd_path=str(RB10_1300E_RH_P12_D456_V3_DEMO_USD_PATH)),
)
"""v2 arm assembly with wrist mount v3_demo (``assets/wrist_mount_v3_demo.py``): same links, joints, prim paths
(:data:`RB10_1300E_RH_P12_D456_PRIM_PATHS`), drives and initial state. The D456 is rotated 180 deg about its optical
axis (its bottom-face USB-C receptacle looks away from the tool axis), so ``wrist_camera_color_optical_frame`` sits
where v2's does, rotated 180 deg about its z: the raw image is v2's turned 180 deg (fingers at the top), and the depth
origin (left imager) is on the other side of the color lens. The ``wrist_camera`` body also carries the plug
envelope (collider, generic size) and ``wrist_mount`` the plug cradle."""


# --- wrist mount v2_ra: v2 with a channel for a right-angle USB-C plug (camera and view as v2) --------------------

RB10_1300E_RH_P12_D456_V2_RA_USD_PATH = (
    DRONE_GRASP_RL_ASSETS_DIR
    / "robots/rb10_1300e_rh_p12_d456_v2_ra/rb10_1300e_rh_p12_d456_v2_ra/rb10_1300e_rh_p12_d456_v2_ra.usda"
)
"""Assembly USD: ``scripts/build_arm_assembly_urdf.py --mount v2_ra``, then
``scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v2_ra``."""

RB10_1300E_RH_P12_D456_V2_RA_URDF_PATH = (
    DRONE_GRASP_RL_ASSETS_DIR / "source/rb10_1300e_rh_p12_d456_v2_ra/urdf/rb10_1300e_rh_p12_d456_v2_ra.urdf"
)
"""Generated source URDF of the v2_ra assembly (root link ``link0``)."""

RB10_1300E_RH_P12_D456_V2_RA_TOOL_MASS = 0.6639
"""[kg] on the flange: mount v2_ra 0.0419 (estimate) + bracket 0.080 + gripper 0.416 + D456 0.116 + right-angle plug
0.010 (generic)."""

RB10_1300E_RH_P12_D456_V2_RA_CFG = RB10_1300E_RH_P12_D456_CFG.replace(
    spawn=RB10_1300E_RH_P12_D456_CFG.spawn.replace(usd_path=str(RB10_1300E_RH_P12_D456_V2_RA_USD_PATH)),
)
"""v2 arm assembly with wrist mount v2_ra (``assets/wrist_mount_v2_ra.py``): v2's mount with a channel for a
right-angle USB-C plug, the D456 upright exactly as on v2 (same camera pose, view and images as
:data:`RB10_1300E_RH_P12_D456_CFG`). Same links, joints, prim paths, drives and initial state; the ``wrist_camera``
body also carries the plug head (collider, generic size)."""
