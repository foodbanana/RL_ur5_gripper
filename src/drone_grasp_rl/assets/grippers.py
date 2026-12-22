# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ROBOTIS RH-P12-RN(A) gripper on its own (v2 component; the v1 UR5 robot in ``robots.py`` stays unchanged).

The USD is converted from ``data/source/rh_p12_rn_a`` by ``scripts/convert_assets.py --assets rh_p12_rn_a``.
Its root link is ``rh_p12_rn_base`` with the mount face at z = 0 and +z toward the fingertips, so the v2 arm
assembly can attach it to a flange with one fixed joint. Link and joint names are the v1 names.

The drive values are the v1 values (``robots.py``), which come from ``data_collection_ur5_gripper``
``isaacsim/config/drive_gains.yaml`` (tuned for PhysX at dt = 1/120 s). Units are radians: stiffness [N·m/rad],
damping [N·m·s/rad], effort [N·m], velocity [rad/s]. None of them was identified on the real gripper.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from . import DRONE_GRASP_RL_ASSETS_DIR

RH_P12_RN_A_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "robots/rh_p12_rn_a/rh_p12_rn_a/rh_p12_rn_a.usda"
"""Gripper USD converted by ``scripts/convert_assets.py --assets rh_p12_rn_a``."""

RH_P12_RN_A_URDF_PATH = DRONE_GRASP_RL_ASSETS_DIR / "source/rh_p12_rn_a/urdf/rh_p12_rn_a.urdf"
"""Source URDF of the USD (standalone, root link ``rh_p12_rn_base``)."""

GRIPPER_BASE_BODY_NAME = "rh_p12_rn_base"
"""Root link: mount face at z = 0, +z toward the fingertips, +-y finger opening direction."""

GRIPPER_JOINT_NAME = "rh_r1_joint"
"""The only driven joint. 0 = open, :data:`GRIPPER_CLOSED_POS` = fully closed."""

GRIPPER_MIMIC_JOINT_NAMES = ["rh_r2", "rh_l1", "rh_l2"]
"""Mimic followers of :data:`GRIPPER_JOINT_NAME` (multiplier 1; no ``_joint`` suffix, as in v1)."""

GRIPPER_CLOSED_POS = 1.1351
"""Fully closed joint position [rad] (65.04 deg) = URDF upper limit, real raw command 1150."""

GRIPPER_PROFILE_VELOCITY = 0.516
"""Speed at which the position target moves toward the goal [rad/s] = 1.1351 rad / 2.2 s.

Real gripper, measured in data_collection_ur5_gripper: open -> closed about 2.24 s, closed -> open about 2.20 s
(Profile Velocity 1000, Profile Acceleration 300). No acceleration phase is modelled."""

GRIPPER_MAX_EFFORT = 2.28
"""Joint effort limit of the leader [N·m]: grip current limit 400 mA -> about 20 N per finger (linear in the 170 N
/ 3.33 A spec) x 2 fingers x 0.057 m (r1 -> r2 axis). Whether 170 N is per finger or total is not stated by
ROBOTIS, so this can be off by a factor of 2."""

TCP_OFFSET_POS = (0.0, 0.0, 0.11)
"""TCP in :data:`GRIPPER_BASE_BODY_NAME` [m]: between the finger pads (the URDF TCP frame is massless)."""

FINGER_BODY_NAMES = ["rh_p12_rn_r1", "rh_p12_rn_r2", "rh_p12_rn_l1", "rh_p12_rn_l2"]
"""Finger links (contact sensors, friction material)."""

GRIPPER_BODY_PRIM_PATHS = {
    GRIPPER_BASE_BODY_NAME: "Geometry/rh_p12_rn_base",
    "rh_p12_rn_r1": "Geometry/rh_p12_rn_base/rh_p12_rn_r1",
    "rh_p12_rn_r2": "Geometry/rh_p12_rn_base/rh_p12_rn_r1/rh_p12_rn_r2",
    "rh_p12_rn_l1": "Geometry/rh_p12_rn_base/rh_p12_rn_l1",
    "rh_p12_rn_l2": "Geometry/rh_p12_rn_base/rh_p12_rn_l1/rh_p12_rn_l2",
}
"""Body prim paths below the gripper prim in the converted USD (sensors need the full nested path)."""

RH_P12_RN_A_ACTUATORS = {
    # Only the leader is driven; with gains on the followers PhysX would apply the effort twice.
    "gripper": ImplicitActuatorCfg(
        joint_names_expr=[GRIPPER_JOINT_NAME],
        # Blocked by an object the gripper still pushes with the full effort: K >= 2.28 N·m / 0.05 rad = 45.6.
        stiffness=45.6,
        # Critical damping D = 2 sqrt(K I), I = 4 finger joints (3.78e-4) + armature 0.01 = 0.010378 kg·m².
        damping=1.3758,
        joint_effort_limit=GRIPPER_MAX_EFFORT,
        # Not the profile speed: a 0.516 rad/s joint limit acts like viscous drag with the mimic
        # chain and the gripper cannot open. The profile is applied to the target instead.
        joint_velocity_limit=6.5,
        # Without armature only ~26 % of the effort limit reaches the fingers (PhysX solver convergence with
        # 32 position iterations); 0.01 is the smallest value that transferred 104-112 % and kept the 2.2 s close.
        armature=0.01,
        # The URDF gives the gripper joints 0.7 N·m·s/rad of passive damping, stored as newton:damping.
        # Only Newton reads it, and on the light distal links it beat the soft mimic constraint.
        viscous_friction=0.0,
    ),
    "gripper_passive": ImplicitActuatorCfg(
        joint_names_expr=GRIPPER_MIMIC_JOINT_NAMES,
        stiffness=0.0,
        damping=0.0,
        viscous_friction=0.0,
    ),
}
"""Gripper actuator groups, shared by the standalone gripper and the v2 arm assembly."""

RH_P12_RN_A_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Gripper",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(RH_P12_RN_A_USD_PATH),
        # PhysX payload by default (gains above are PhysX-tuned). Newton consumers select "mujoco".
        variants={"Physics": "physx"},
        # Held at the spawn pose (gripper tests); an assembly attaches the gripper to a flange instead.
        fix_root_link=True,
        activate_contact_sensors=True,
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
                # A sleeping articulation stops the light fingers mid-stroke.
                sleep_threshold=0.0,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={GRIPPER_JOINT_NAME: 0.0, "rh_r2": 0.0, "rh_l1": 0.0, "rh_l2": 0.0},
    ),
    actuators=RH_P12_RN_A_ACTUATORS,
    soft_joint_pos_limit_factor=1.0,
)
"""RH-P12-RN(A) alone, fixed at the spawn pose, open."""
