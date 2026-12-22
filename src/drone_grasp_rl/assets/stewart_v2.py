# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stewart platform of v2 in three versions (``docs/design_structure_v2.md`` 1.4), chosen by a CLI argument:

- ``stable``: the platform stands still (the ``sim`` asset with the pose command held at zero)
- ``sim`` (default): only the top plate, moved as commanded by six stiff servo joints
  (x, y, z, yaw, pitch, roll); no legs, so no leg dynamics or workspace limits beyond the joint limits
- ``real``: the closed-loop v1 model (six legs, inverse kinematics to the leg actuators, ``assets/stewart.py``)

Both USDs (``scripts/build_stewart_v2_usd.py``) share the v1 geometry and give the top plate body the same name and
frame (origin at the top surface center = rotation center), so the same mounted-arm code works for every version.
Below the top plate (plain Xforms and colliders, no mass of their own):

- ``arm_mount``: where the arm base sits (the top plate origin, no yaw)
- ``imu_link``: the base IMU at :data:`drone_grasp_rl.assets.base_imu.IMU_OFFSET_ARM_BASE` from the arm base
- only with ``assets/apriltag.py`` ``APRILTAG`` True (default False: not built):
  ``apriltag`` (with ``apriltag_frame`` at the top face center) and ``apriltag_bar``: the AprilTag plate of
  ``assets/apriltag.py`` on its 0.40 m post at (0.90, 0, 0.40) from the arm base, and a crossbar from inside the top
  plate edge to the post's foot; colliders without mass of their own, the same plate and place as on the Gazebo boat.
  Isaac uses no part of it: it is not a policy input (the wrist camera does not see it), and the drone camera and tag
  following exist only in Gazebo (vrx_ws ``docs/tag_follow.md``). It is here only so that the scene matches the
  Gazebo boat.

The v1 assets (``bases/stewart/stewart.usda``, ``bases.STEWART_CFG``) stay unchanged; the ``real`` USD references
the v1 file and only adds the items above.
"""

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from . import DRONE_GRASP_RL_ASSETS_DIR
from . import stewart as st
from .apriltag import APRILTAG_XYZ_ARM_BASE
from .base_imu import IMU_OFFSET_ARM_BASE
from .bases import STEWART_CFG

STEWART_VERSIONS = ("stable", "sim", "real")
STEWART_DEFAULT_VERSION = "sim"

STEWART_V2_DIR = DRONE_GRASP_RL_ASSETS_DIR / "bases" / "stewart_v2"
STEWART_SIM_USD_PATH = STEWART_V2_DIR / "stewart_sim.usda"
"""Top plate on six servo joints (versions ``stable`` and ``sim``)."""
STEWART_REAL_USD_PATH = STEWART_V2_DIR / "stewart_real.usda"
"""The v1 closed-loop platform plus the v2 frames (version ``real``)."""

TOP_BODY = "top_plate"
"""Top plate body (all versions); its origin is the top surface center, the rotation center."""
ARM_MOUNT_FRAME = "top_plate/arm_mount"
"""Arm base frame below the platform prim (the mounted-arm builder fixes the arm root here)."""
IMU_FRAME = "top_plate/imu_link"
"""Base IMU frame below the platform prim."""
ARM_MOUNT_POS = (0.0, 0.0, 0.0)
"""Arm base in the top plate frame [m]: the top surface center."""
IMU_POS_TOP = tuple(a + b for a, b in zip(ARM_MOUNT_POS, IMU_OFFSET_ARM_BASE, strict=True))
"""Base IMU in the top plate frame [m]."""
APRILTAG_FRAME = "top_plate/apriltag/apriltag_frame"
"""AprilTag detector frame (top face center, z up, x = image top) below the platform prim."""
APRILTAG_POS_TOP = tuple(a + b for a, b in zip(ARM_MOUNT_POS, APRILTAG_XYZ_ARM_BASE, strict=True))
"""AprilTag plate bottom center in the top plate frame [m]."""

SIM_JOINTS = ["top_x", "top_y", "top_z", "top_yaw", "top_pitch", "top_roll"]
"""Servo joints of the ``sim`` asset, base to top. The chain T(x, y, z) Rz(yaw) Ry(pitch) Rx(roll) is the v1 pose
convention (:func:`drone_grasp_rl.assets.stewart.rotation`), so joint positions equal the pose command."""
SIM_LINEAR_LIMIT = {"top_x": 1.0, "top_y": 1.0, "top_z": 0.5}
"""[m] symmetric limits (v1 big amplitude is 0.15 m; the margin leaves room for other motions)."""
SIM_ANGULAR_LIMIT = math.radians(30.0)
"""[rad] symmetric limit of yaw, pitch and roll (v1 big amplitude 0.105 rad)."""
SIM_LINK_MASS = 0.5
"""[kg] each of the five massless-in-spirit links between the joints (a physics engine needs a positive mass)."""
SIM_LINEAR_STIFFNESS, SIM_LINEAR_DAMPING = 1.0e6, 2.0e4
"""[N/m], [N·s/m]: about 0.6 mm static sag under 60 kg (plate + arm + gripper)."""
SIM_ANGULAR_STIFFNESS, SIM_ANGULAR_DAMPING = 1.0e6, 1.0e4
"""[N·m/rad], [N·m·s/rad]: about 0.15 mrad under a 140 N·m arm moment."""
SIM_ARMATURE = 10.0
"""[kg] / [kg·m^2] reflected inertia of each servo: keeps the stiff drives stable on Newton (explicit MuJoCo drives),
as for the v1 legs (``stewart.LEG_ARMATURE``)."""
SIM_EFFORT_LIMIT = 1.0e5
"""[N] / [N·m] effectively unlimited: the ``sim`` version should follow the command, not saturate."""


def pose_to_sim_joint_pos(pose: torch.Tensor) -> torch.Tensor:
    """Pose command (N, 6) = x, y, z, roll, pitch, yaw (v1 order) -> ``sim`` joint positions in :data:`SIM_JOINTS`
    order (x, y, z, yaw, pitch, roll). The same reordering maps the pose rate to the joint velocities."""
    return pose[:, [0, 1, 2, 5, 4, 3]]


def sim_joint_targets(pose: torch.Tensor, pose_vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Position and velocity targets (N, 6) of the ``sim`` joints for a pose command and its rate (N, 6).

    Always send both. With a zero velocity target the stiff drives lag by damping x speed / stiffness (2.5 mm in the
    v1 big sine) and PhysX reports the joint and body velocities about 25 % below the real motion (implicit drives
    far stiffer than the step can resolve), so the IMU gyro reads low. With the feedforward the pose error is 0.2 mm
    and the IMU matches the motion (``scripts/check_stewart_v2.py``).
    """
    return pose_to_sim_joint_pos(pose), pose_to_sim_joint_pos(pose_vel)


_ARTICULATION_PROPS = [
    PhysxArticulationCfg(
        enabled_self_collisions=False,
        solver_position_iteration_count=32,
        solver_velocity_iteration_count=4,
        sleep_threshold=0.0,
    ),
    NewtonArticulationCfg(self_collision_enabled=False),
]

STEWART_SIM_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Stewart",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(STEWART_SIM_USD_PATH), fix_root_link=True, articulation_props=_ARTICULATION_PROPS
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos={"top_.*": 0.0}),
    actuators={
        "top_linear": ImplicitActuatorCfg(
            joint_names_expr=["top_[xyz]"],
            stiffness=SIM_LINEAR_STIFFNESS,
            damping=SIM_LINEAR_DAMPING,
            joint_effort_limit=SIM_EFFORT_LIMIT,
            armature=SIM_ARMATURE,
        ),
        "top_angular": ImplicitActuatorCfg(
            joint_names_expr=["top_(yaw|pitch|roll)"],
            stiffness=SIM_ANGULAR_STIFFNESS,
            damping=SIM_ANGULAR_DAMPING,
            joint_effort_limit=SIM_EFFORT_LIMIT,
            armature=SIM_ARMATURE,
        ),
    },
)
"""Versions ``stable`` and ``sim``: base plate fixed to the world at the environment origin, top plate on servos."""

STEWART_REAL_CFG = STEWART_CFG.replace(spawn=STEWART_CFG.spawn.replace(usd_path=str(STEWART_REAL_USD_PATH)))
"""Version ``real``: the v1 closed-loop platform (leg actuators from ``bases.STEWART_CFG``) with the v2 frames."""


def stewart_v2_cfg(version: str = STEWART_DEFAULT_VERSION) -> ArticulationCfg:
    """Platform configuration of a version. ``stable`` uses the ``sim`` asset; the task holds its command at zero."""
    if version not in STEWART_VERSIONS:
        raise ValueError(f"unknown Stewart version {version!r}, expected one of {STEWART_VERSIONS}")
    return STEWART_REAL_CFG if version == "real" else STEWART_SIM_CFG


def real_leg_targets(pose: torch.Tensor) -> torch.Tensor:
    """Pose command (N, 6) -> ``real`` leg joint targets (N, 6) [m] (inverse kinematics minus the center length)."""
    b, p = st.anchors(pose.device)
    return st.leg_lengths(pose, b, p) - st.nominal_leg_length()


def real_leg_velocity_targets(pose: torch.Tensor, pose_vel: torch.Tensor, h: float = 1e-4) -> torch.Tensor:
    """Leg speed targets (N, 6) [m/s] for a pose command and its rate (N, 6): the IK Jacobian times the rate
    (central difference along the rate). Send them with :func:`real_leg_targets`: in the v1 big sine the pose error
    drops from 3.2 mm (v1: position targets only) to 0.37 mm. The legs saturate at ``stewart.LEG_SPEED_LIMIT``."""
    b, p = st.anchors(pose.device)
    return (st.leg_lengths(pose + h * pose_vel, b, p) - st.leg_lengths(pose - h * pose_vel, b, p)) / (2 * h)
