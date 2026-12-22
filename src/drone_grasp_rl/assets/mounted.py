# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The robot arm on a moving base as one articulation (``scripts/build_mounted_robot_usd.py``).

The mounted USD references the arm USD as its default prim (arm prim paths, sensors and the ``Physics`` variant set
unchanged) and the base USD as ``Base``; a fixed joint inside the articulation holds the arm root on the base's
mount body. PhysX and Newton then simulate the arm's weight and reactions on the base the same way. Another arm:
add it to ``MOUNTS`` in the script and build its USD.
"""

from isaaclab.assets import ArticulationCfg

from . import DRONE_GRASP_RL_ASSETS_DIR

MOUNTED_USD_DIR = DRONE_GRASP_RL_ASSETS_DIR / "mounted"


def mounted_robot_cfg(robot_cfg: ArticulationCfg, base_cfg: ArticulationCfg, name: str) -> ArticulationCfg:
    """The arm ``robot_cfg`` on the base ``base_cfg`` from the mounted USD ``name`` (e.g. ``ur5_on_stewart``).

    Keeps the arm's prim path, spawn settings (variants, contact sensors, articulation properties) and initial joint
    positions; adds the base's actuators and initial joint positions. The root pose is the base's (its articulation
    root body is the mounted USD's origin), and the root is fixed to the world like the base's.
    """
    return robot_cfg.replace(
        spawn=robot_cfg.spawn.replace(usd_path=str(MOUNTED_USD_DIR / f"{name}.usda"), fix_root_link=True),
        init_state=robot_cfg.init_state.replace(
            pos=base_cfg.init_state.pos,
            rot=base_cfg.init_state.rot,
            joint_pos={**base_cfg.init_state.joint_pos, **robot_cfg.init_state.joint_pos},
        ),
        actuators={**robot_cfg.actuators, **base_cfg.actuators},
    )


RB10_ON_STEWART_V2_USD = {
    "stable": "rb10_1300e_rh_p12_d456_on_stewart_sim",
    "sim": "rb10_1300e_rh_p12_d456_on_stewart_sim",
    "real": "rb10_1300e_rh_p12_d456_on_stewart_real",
}
"""v2 Stewart version -> mounted USD of the RB10 wrist assembly (``stable`` uses the ``sim`` platform held at zero)."""


def rb10_on_stewart_v2_cfg(version: str = "sim") -> ArticulationCfg:
    """The RB10 wrist assembly (``arms.RB10_1300E_RH_P12_D456_CFG``) on a v2 Stewart version, one articulation.

    The arm base (``link0``) sits on the top plate's ``arm_mount`` frame. Joints: the platform's (``sim``: ``top_*``,
    ``real``: ``leg_*`` and the passive leg joints), the six arm joints and the gripper. Prim paths below the robot
    prim are the assembly's (``arms.RB10_1300E_RH_P12_D456_PRIM_PATHS``); the platform is under ``Base``.
    Drive the platform with ``stewart_v2.sim_joint_targets`` / ``real_leg_targets`` + ``real_leg_velocity_targets``.
    """
    from .arms import RB10_1300E_RH_P12_D456_CFG
    from .stewart_v2 import stewart_v2_cfg

    if version not in RB10_ON_STEWART_V2_USD:
        raise ValueError(f"unknown Stewart version {version!r}, expected one of {tuple(RB10_ON_STEWART_V2_USD)}")
    return mounted_robot_cfg(RB10_1300E_RH_P12_D456_CFG, stewart_v2_cfg(version), RB10_ON_STEWART_V2_USD[version])
