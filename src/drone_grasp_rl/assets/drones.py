# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""3DR Iris drone at 0.75x scale, the grasp target.

The USD (``iris_0p75.usda``) references the unmodified Pegasus ``iris.usd`` and applies the
overrides from ``data_collection_ur5_gripper`` (``isaacsim/config/drone_iris.yaml``): scale, link
masses, recomputed inertia, locked rotor joints and zeroed initial velocities.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from . import DRONE_GRASP_RL_ASSETS_DIR

IRIS_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "drones/iris/iris_0p75.usda"
"""Scaled Iris with the data-collection overrides and the original body collider (PhysX)."""

IRIS_NEWTON_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "drones/iris/iris_0p75_newton.usda"
"""The same with the body collider replaced by fixed convex pieces (Newton cannot load the original)."""

DRONE_BODY_NAME = "body"
"""Central rigid body: the grasp target and the link that receives the hover wrench."""

DRONE_MASS = 0.8
"""Total mass [kg] (body 0.78 + 4 rotors x 0.005)."""

DRONE_GRASP_WIDTH = 0.0813
"""Body width at the waist (drone x = 0) along drone y, where the fingers close [m]."""

ROTOR_CONSTANT = 8.54858e-6
"""Thrust per rotor F = k * omega^2 [N/(rad/s)^2] (Pegasus Iris)."""

ROLLING_MOMENT_COEFFICIENT = 1.0e-6
"""Rotor reaction torque c * omega^2 [N·m/(rad/s)^2]."""

MAX_ROTOR_VELOCITY = 1100.0
"""Maximum rotor speed [rad/s] (about 10.3 N per rotor)."""

LINEAR_DRAG = (0.50, 0.30, 0.0)
"""Body-frame linear drag coefficients [N·s/m]."""

NEWTON_DRONE_CONTACT = MujocoCollisionCfg(
    condim=4, solref=(0.005, 1.0), solimp=(0.95, 0.99, 0.001, 0.5, 2.0), priority=1
)
"""Stiffer MuJoCo contacts on the drone colliders (Newton only; PhysX ignores ``mjc:*``).

MuJoCo's default (time constant 0.02 s, impedance 0.9-0.95) let the gripper's ~25 N squeeze push the fingers about
1 cm into the drone: the gripper closed to 28 deg on a floating drone (PhysX: 16 deg) and to 63 deg on a hovering
one, past the judge's empty-close angle, so no grasp was ever detected. ``priority`` makes these values win for every
contact of the drone (finger, table)."""

IRIS_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Drone",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(IRIS_USD_PATH),
        activate_contact_sensors=True,
        collision_props=[NEWTON_DRONE_CONTACT],
        articulation_props=[
            # Stay awake while hovering; a sleeping articulation stops reacting to small wrenches.
            PhysxArticulationCfg(sleep_threshold=0.0),
            NewtonArticulationCfg(),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    actuators={
        # Rotor joints are locked by their +-0.01 deg limits in the USD; no drive acts on them.
        "rotors": ImplicitActuatorCfg(joint_names_expr=["joint[0-3]"], stiffness=0.0, damping=0.0),
    },
)
"""Iris drone floating at 1 m. Thrust/hover is applied by the task as a body wrench."""

# --- measured drones (scripts/build_drone_usd.py; shapes in assets/mavic3.py and assets/spry_plus.py) ---
# Same layout as the Iris: articulation root /drone, rigid body ``body`` + rotor0..3 on locked joint0..3, so the Iris
# actuator config and DRONE_BODY_NAME apply. One USD serves PhysX and Newton (fixed convex colliders). The propellers
# are visual only. Thrust parameters (rotor constant, drag) are not identified for these drones yet.

SPRY_PLUS_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "drones/spry_plus/spry_plus.usda"
"""SwellPro SPRY+ (shape from measurements and photos)."""

MAVIC3_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "drones/mavic3/mavic3.usda"
"""DJI Mavic 3 with the plain piece visual (in git)."""

MAVIC3_MESH_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "drones/mavic3/local/mavic3_with_mesh.usda"
"""The same with the detailed visual from the purchased reference mesh: built locally by ``build_drone_usd.py``,
never committed (seller's license). Physics identical to :data:`MAVIC3_USD_PATH`."""


def mavic3_usd_path(prefer_mesh: bool = True) -> Path:
    """The detailed local Mavic 3 if it was built on this machine (and ``prefer_mesh``), else the piece visual."""
    return MAVIC3_MESH_USD_PATH if prefer_mesh and MAVIC3_MESH_USD_PATH.exists() else MAVIC3_USD_PATH


SPRY_PLUS_MASS = 0.758
"""Total mass [kg] (spec; ``assets/spry_plus.py`` ``MASS``)."""
MAVIC3_MASS = 0.895
"""Total mass [kg] (DJI spec; ``assets/mavic3.py`` ``MASS``)."""
SPRY_PLUS_GRASP_WIDTH = 0.058
"""Waist width (caliper) where the fingers close [m]."""
MAVIC3_GRASP_WIDTH = 0.0542
"""Distance between the battery-bay side faces at mid height [m] (52.6 .. 55.0 from bottom to top)."""

SPRY_PLUS_CFG = IRIS_CFG.replace(spawn=IRIS_CFG.spawn.replace(usd_path=str(SPRY_PLUS_USD_PATH)))
"""SPRY+ floating at 1 m (same articulation settings as the Iris)."""
SPRY_PLUS_ARUCO_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "drones/spry_plus/spry_plus_aruco.usda"
"""SPRY+ with an ArUco sticker under the body (``assets/drone_markers.py``: DICT_4X4_50 id 0, 40 mm with its quiet
zone, bent over the underside; frame ``body/aruco_0_frame``, corner rectangle 29.67 x 30 mm). References
:data:`SPRY_PLUS_USD_PATH`; same physics."""
SPRY_PLUS_ARUCO_CFG = IRIS_CFG.replace(spawn=IRIS_CFG.spawn.replace(usd_path=str(SPRY_PLUS_ARUCO_USD_PATH)))
"""SPRY+ marker variant (same articulation settings as the Iris)."""
MAVIC3_CFG = IRIS_CFG.replace(spawn=IRIS_CFG.spawn.replace(usd_path=str(mavic3_usd_path())))
"""Mavic 3 floating at 1 m (detailed local visual when built, else the piece visual)."""
