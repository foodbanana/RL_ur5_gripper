# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms of the v2 drone grasp task: Isaac Lab built-ins, the v1 gripper action, and the v2 terms."""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from drone_grasp_rl.tasks.grasp.mdp.actions import (  # noqa: F401
    ProfiledBinaryJointPositionAction,
    ProfiledBinaryJointPositionActionCfg,
)

from .actions import (  # noqa: F401
    GripperCloseAction,
    GripperCloseActionCfg,
    StewartV2Motion,
    StewartV2MotionCfg,
    TcpIncrementAction,
    TcpIncrementActionCfg,
)
from .controls import gaussian_like, shuffle_envs  # noqa: F401
from .curriculum import LEVEL_NAMES, MAX_LEVEL, get_curriculum, grasp_curriculum, played_level  # noqa: F401
from .drone import DroneHoverControllerV2, DroneHoverControllerV2Cfg, reset_drone_in_region  # noqa: F401
from .future import BASE_TAUS, future_dim, predicted_future, true_future  # noqa: F401
from .image_aug import drone_camera_target, drone_in_camera, make_backgrounds, wrist_rgbd_aug  # noqa: F401
from .judge import (  # noqa: F401
    APPROACH,
    CLOSING,
    FAILED,
    HOLDING,
    SUCCESS,
    HeldTilt,
    get_judge,
    grasp_failed,
    grasp_judge,
)
from .memory import M_CANDIDATES_MM, M_TOKEN_FEATURES, candidate_tokens  # noqa: F401
from .observations import (  # noqa: F401
    base_ang_vel,
    base_lin_vel_w,
    base_motion_state,
    base_rpy,
    curriculum_level,
    drone_ang_vel_b,
    drone_contact_force,
    drone_lin_vel_b,
    drone_pos_b,
    drone_quat_b,
    drone_yaw_rel,
    grasp_in_tcp,
    gripper_closing,
    gripper_yaw_error,
    judge_phase,
    tcp_pos_b,
    tcp_target_b,
    time_left,
)
from .residual_mpc import (  # noqa: F401
    ResidualGripperAction,
    ResidualGripperActionCfg,
    ResidualMpcAction,
    ResidualMpcActionCfg,
    gripper_residual_from,
    mpc_increment,
    residual_from,
)
from .rewards import (  # noqa: F401
    action_change,
    approach_potential,
    fine_alignment,
    grasp_quality,
    grasp_success,
    near_relative_speed,
    safety_filter,
)
from .sensors import (  # noqa: F401
    BASE_MEASUREMENT_DIM,
    DRONE_ESTIMATE_DIM,
    SENSOR_MODES,
    base_history,
    base_measurement,
    drone_estimate,
    marker_stats,
    measurement_params,
)
from .student_obs import STUDENT_DEPTH_MAX, policy_term, wrist_rgbd  # noqa: F401
from .terminations import (  # noqa: F401
    drone_collision,
    drone_lost,
    drone_pushed,
    left_after_near,
    propeller_strike,
    workspace_exit,
)
