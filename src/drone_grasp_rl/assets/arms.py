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
  lower; :data:`RB10_RATED_TORQUE` for checks.
- no armature (rotor inertia x 100^2 gear ratio, not published), no joint friction.

Frames: root link ``link0`` (base mount face at z = 0, +z up). ``tcp`` is the tool flange face (link6 + 0.1153 m
along -y); the flange normal (tool axis) is link6 -y. The URDF ``tcp`` is massless, so it is a plain Xform in the USD.

Gains: :data:`RB10_STIFFNESS` / :data:`RB10_DAMPING` from ``scripts/compute_arm_gains.py`` (the v1 method of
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

RB10_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "robots/rb10_1300e/rb10_1300e/rb10_1300e.usda"
"""Arm USD converted by ``scripts/convert_assets.py --assets rb10_1300e``."""

RB10_URDF_PATH = DRONE_GRASP_RL_ASSETS_DIR / "source/rb10_1300e/urdf/rb10_1300e.urdf"
"""Source URDF of the USD (root link ``link0``)."""

RB10_JOINT_NAMES = ["base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3"]
"""Arm joints in chain order (the rbpodo / Control Box order J0..J5)."""

RB10_BASE_BODY_NAME = "link0"
RB10_FLANGE_BODY_NAME = "link6"
RB10_FLANGE_OFFSET_POS = (0.0, -0.1153, 0.0)
"""Tool flange face center in :data:`RB10_FLANGE_BODY_NAME` [m] (URDF ``tcp``); the tool axis is link6 -y."""

RB10_MAX_TORQUE = {"base": 433.0, "shoulder": 433.0, "elbow": 204.0, "wrist1": 70.0, "wrist2": 70.0, "wrist3": 70.0}
"""Maximum joint torque [N·m] (Rainbow Robotics support, 2026-12: joints 0-1 433, 2 204, 3-5 70); the effort limits."""

RB10_RATED_TORQUE = {"base": 281.0, "shoulder": 281.0, "elbow": 140.0, "wrist1": 51.0, "wrist2": 51.0, "wrist3": 51.0}
"""Rated (continuous) joint torque [N·m] (same source). Not enforced; checks report time above it."""

RB10_MAX_VELOCITY = 3.14159
"""Joint speed limit [rad/s] = 180 deg/s, all joints (RB10-1300 manual v3.2.1, Appendix A)."""

RB10_GEAR_RATIO = 100.0
"""Joint gear ratio (Rainbow Robotics support). The rotor inertia is not published, so no armature is set."""

RB10_STIFFNESS = {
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

RB10_DAMPING = {
    "base": 3551.07,
    "shoulder": 3575.29,
    "elbow": 980.93,
    "wrist1": 55.54,
    "wrist2": 39.83,
    "wrist3": 2.61,
}
"""Joint damping [N·m·s/rad] (``scripts/compute_arm_gains.py``)."""

RB10_ACTUATORS = {
    "arm": ImplicitActuatorCfg(
        joint_names_expr=RB10_JOINT_NAMES,
        stiffness=RB10_STIFFNESS,
        damping=RB10_DAMPING,
        joint_effort_limit=RB10_MAX_TORQUE,
        joint_velocity_limit=RB10_MAX_VELOCITY,
        armature=0.0,
        viscous_friction=0.0,
    ),
}
"""Arm actuator group, shared by the standalone arm and the v2 assembly."""

RB10_HOME_JOINT_POS = {"base": 0.0, "shoulder": 0.0, "elbow": 1.5708, "wrist1": 0.0, "wrist2": 1.5708, "wrist3": 0.0}
"""A neutral pose for tests [rad]: upper arm up, forearm horizontal, flange facing down."""

RB10_1300E_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Arm",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(RB10_USD_PATH),
        variants={"Physics": "physx"},
        # Held at the spawn pose (arm tests); the v2 assembly mounts link0 on the Stewart top plate instead.
        fix_root_link=True,
        activate_contact_sensors=True,
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
                sleep_threshold=0.0,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos=RB10_HOME_JOINT_POS),
    actuators=RB10_ACTUATORS,
    soft_joint_pos_limit_factor=1.0,
)
"""RB10-1300 (E model) alone, base fixed at the spawn pose, in :data:`RB10_HOME_JOINT_POS`."""
