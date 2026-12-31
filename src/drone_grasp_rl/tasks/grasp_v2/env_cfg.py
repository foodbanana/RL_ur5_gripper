# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 drone grasp environment: RB10-1300E wrist assembly on the v2 Stewart platform grasps a hovering SPRY+ from below.

Design: ``docs/pipeline_block_diagram/v2/v2_structure_design.tex`` (authoritative), work plan ``v2_plan.md`` Step 0.
v1 (``tasks/grasp``, UR5 + Iris) stays as it is; this task reuses only its gripper action and drone controller.

- Scene: one articulation (``assets/mounted.py`` ``rb10_on_stewart_v2_cfg``), arm base ``link0`` on the top plate
  1.0 m above the floor; the SPRY+ (``assets/drones.py``) with the flight values of ``drone_flight.py``.
- Arm start pose [16.5, 5.42, 136.44, -51.76, -90, -163.5] deg: gripper up, TCP (0.55, 0, 0.60) in ``link0``. The
  earlier example [16.5, 23.1, 111.8, -224.8, 90, 16.5] deg puts the D456 13 mm into the forearm (self collisions are
  on since ``f0e4d1b``); this is the other IK solution of the same TCP pose (vrx_ws ``docs/rb10.md``). Still
  provisional until the reach map.
- Actions: TCP increment (3) -> IK -> safety filter; gripper close (1, latched); base motion and drone hover (no
  policy input).
- Judge: gripper angle in the grip range for N s -> motors off -> hold T_hold (``mdp/judge.py``).
- Rewards and terminations: the teacher plan's tables (``mdp/rewards.py``, ``mdp/terminations.py``).
- Curriculum: per-env levels C0-C3 set the base motion band and amplitude, the hover drift, gusts and T_hold
  (``mdp/curriculum.py``); the drone's hover target is fixed in the world.
- Still to come (Step 0 list): the teacher's full actor input (L1/L2 noise, sensor mode flag, predictor outputs,
  grasp candidate tokens, history), level C4 (recorded replay, base shocks).
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.modifiers import ModifierCfg
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import preset

from drone_grasp_rl.assets import spry_plus
from drone_grasp_rl.assets import stewart as st
from drone_grasp_rl.assets.arms import (
    RB10_1300E_JOINT_NAMES,
    RB10_1300E_RH_P12_D456_URDF_PATH,
)
from drone_grasp_rl.assets.drones import DRONE_BODY_NAME, SPRY_PLUS_CFG
from drone_grasp_rl.assets.grippers import (
    GRIPPER_BASE_BODY_NAME,
    GRIPPER_CLOSED_POS,
    GRIPPER_JOINT_NAME,
    GRIPPER_PROFILE_VELOCITY,
    TCP_OFFSET_POS,
)
from drone_grasp_rl.assets.mounted import rb10_on_stewart_v2_cfg
from drone_grasp_rl.physics import PHYSICS_VARIANT, SIM_DT, DroneGraspPhysicsCfg
from drone_grasp_rl.tasks.grasp.drone_flight import DRONE_FLIGHT

from . import mdp

STEWART_VERSION = "sim"
"""v2 Stewart version of the training scene (``stable`` / ``sim`` / ``real``)."""

START_JOINT_POS_DEG = {
    "base": 16.5,
    "shoulder": 5.42,
    "elbow": 136.44,
    "wrist1": -51.76,
    "wrist2": -90.0,
    "wrist3": -163.5,
}
"""Arm start pose [deg]: gripper up under the drone, TCP (0.5502, 0, 0.5996) in ``link0``, tool z up."""
START_JOINT_POS = {k: math.radians(v) for k, v in START_JOINT_POS_DEG.items()}

BASE_POS_DEFAULT = (0.0, 0.0, st.HEIGHT)
"""Arm base (``link0``) above the env origin at the platform's zero pose [m]."""

POLICY_HZ = 30.0
"""Policy rate the per-step settings of the task are written for (physics 120 Hz, decimation 4)."""
GAMMA = 0.995
"""Discount per policy step at ``POLICY_HZ`` (rewards' potential terms and PPO; a 6.7 s horizon)."""


GRASP_REGION = ((0.45, -0.20, 0.70), (0.65, 0.20, 0.80))
"""Box of the drone grasp point at reset, in ``link0`` [m]: x 0.45-0.65, z 0.70-0.80 (the RB10 asset notes) and the v1
lateral +-0.20. The reach map (``scripts/reach_map.py``) puts it at the inner edge of R_reach (manipulability below 25 %
of the largest from x 0.44 m): under the C3 base motion the drone is inside R_reach 91 % of the time (65 % for the
worst tenth of the box). See ``use_start_region_v2``."""

GRASP_REGION_V2 = ((0.60, -0.20, 0.70), (0.80, 0.20, 0.80))
"""The same box 15 cm farther out: inside R_reach for the whole C1-C3 base motion (reach map box sweep), manipulability
0.55-0.66 of the largest at y = 0 (0.27-0.39 for ``GRASP_REGION``)."""

START_JOINT_POS_V2_DEG = {
    "base": 12.9,
    "shoulder": 17.33,
    "elbow": 120.57,
    "wrist1": -47.79,
    "wrist2": -90.0,
    "wrist3": -167.1,
}
"""Arm start pose for ``GRASP_REGION_V2``: TCP (0.70, 0, 0.60) in ``link0``, tool z up as ``START_JOINT_POS_DEG``
(IK), manipulability 0.57 of the largest (0.36 at the first start pose)."""

WORKSPACE_X_LOWER_V2 = 0.42
"""Safety filter workspace box lower x for ``GRASP_REGION_V2`` [m]: 95 % of the default box outside R_reach is the strip
x < 0.45 near the base."""

PAD_ABOVE_TCP = 0.0078
"""Middle of the finger pad faces above the TCP along the gripper axis at the grip angle 0.59 rad [m]: the parallel
linkage lifts the pads as they close (URDF + ``r2.stl``: faces 96.5-139.1 mm from the gripper base at 0.59 rad,
73.9-116.5 mm open; TCP at 110 mm). With the TCP level with the waist middle the pads met the waist off-centre and the
fingers stopped below the grip angle range (gate 0 baselines on a still base: 23 of 34 succeeded; 8-12 mm lower:
25 of 26)."""

SPRY_GRASP_OFFSET = (sum(spry_plus.GRASP_X) / 2000.0, 0.0, sum(spry_plus.GRASP_Z) / 2000.0 - PAD_ABOVE_TCP)
"""SPRY+ grasp point in its body frame [m], the TCP target: under the middle of the straight waist section (x -20..12
mm, z -10..9 mm) by :data:`PAD_ABOVE_TCP`, so the pads center on the waist when they close (from ``v2_teacher_e``
on; b, c and d had the waist middle)."""
SPRY_PROP_HUBS = [(x / 1000.0, y / 1000.0, z / 1000.0) for x, y, z in spry_plus.PROP_HUBS.values()]
"""SPRY+ propeller hubs in its body frame [m]."""
PROP_KEEPOUT_RADIUS = spry_plus.PROP_RADIUS / 1000.0 + 0.03
"""Keep-out sphere of the TCP target around each hub [m]: propeller radius + 3 cm. The grasp point is 0.137 m from
each hub, outside it."""

FLIGHT = DRONE_FLIGHT["spry_plus"]

FINGER_OPEN_HALF_WIDTH = 0.057
"""Open finger link distance from the TCP axis [m] (check_v2_task: distal links at y = +-0.057 in the TCP frame)."""
CAPTURE_RADIUS = FINGER_OPEN_HALF_WIDTH - spry_plus.GRASP_WIDTH_MID / 2000.0 - 0.008
"""Capture radius r_c = open half width - waist half width - 8 mm margin = 0.020 m (design: grasp quality sigma_c =
r_c / 2)."""
GRIPPER_POINTS_TCP = [
    (0.0, 0.0, 0.0),
    (0.0, FINGER_OPEN_HALF_WIDTH, 0.0),
    (0.0, -FINGER_OPEN_HALF_WIDTH, 0.0),
    (0.0, FINGER_OPEN_HALF_WIDTH, -0.033),
    (0.0, -FINGER_OPEN_HALF_WIDTH, -0.033),
]
"""Gripper points in the TCP frame for the propeller strike check: TCP, open finger tips, distal link origins [m]."""


@configclass
class GraspV2SceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = rb10_on_stewart_v2_cfg(STEWART_VERSION).replace(prim_path="{ENV_REGEX_NS}/Robot")
    drone: ArticulationCfg = SPRY_PLUS_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Drone",
        init_state=ArticulationCfg.InitialStateCfg(pos=(GRASP_REGION[0][0] + 0.1, 0.0, BASE_POS_DEFAULT[2] + 0.75)),
    )
    # anything pushing on the drone body (before the close only the arm can)
    drone_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Drone/" + DRONE_BODY_NAME, history_length=1)
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=1000.0))

    def __post_init__(self):
        self.robot.spawn.variants = {"Physics": preset(default=PHYSICS_VARIANT["isaacsim_physx"], **PHYSICS_VARIANT)}
        self.robot.init_state = self.robot.init_state.replace(
            joint_pos={**self.robot.init_state.joint_pos, **START_JOINT_POS}
        )


@configclass
class ActionsCfg:
    # base motion and hover drift per curriculum level (mdp/curriculum.py); the fallback levels apply only without
    # the curriculum term. Each episode starts inside the motion (warm start: no ramp from rest, the drone moved with
    # the base). First in the order: action terms reset in this order, and the arm's reset reads the new base pose
    base_motion = mdp.StewartV2MotionCfg(
        asset_name="robot", version=STEWART_VERSION, warm_start=True, arm_base_zero=BASE_POS_DEFAULT
    )
    arm_action = mdp.TcpIncrementActionCfg(
        asset_name="robot",
        joint_names=RB10_1300E_JOINT_NAMES,
        urdf_path=str(RB10_1300E_RH_P12_D456_URDF_PATH),
        base_link="link0",
        tip_link="rh_p12_rn_tcp",
        prop_keepout_radius=PROP_KEEPOUT_RADIUS,
        prop_hubs=SPRY_PROP_HUBS,
        drone_body_name=DRONE_BODY_NAME,
    )
    # one grasp attempt per episode: the first close command holds; the fingers close at the real gripper's profile
    # speed (fully closed in about 2.2 s). Close below -1.16: about 1 % per step at the initial std 0.5
    gripper_action = mdp.GripperCloseActionCfg(
        asset_name="robot",
        joint_names=[GRIPPER_JOINT_NAME],
        open_command_expr={GRIPPER_JOINT_NAME: 0.0},
        close_command_expr={GRIPPER_JOINT_NAME: GRIPPER_CLOSED_POS},
        profile_velocity=GRIPPER_PROFILE_VELOCITY,
        latch_close=True,
        close_threshold=-1.16,
    )
    # hover target fixed in the world + slow drift + gusts (design tex: training drone), no base following
    drone_hover = mdp.DroneHoverControllerV2Cfg(
        asset_name="drone",
        body_name=DRONE_BODY_NAME,
        disturbance_std=0.1,
        max_thrust=FLIGHT.max_thrust,
        linear_drag=FLIGHT.linear_drag,
        cache_masses=True,  # the mass randomization is a startup event
    )


_ARM = SceneEntityCfg("robot", joint_names=RB10_1300E_JOINT_NAMES, preserve_order=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Actor: what the student can measure or infer. The drone estimate and the base state go through the
        measurement models (``mdp/sensors.py``: marker noise, delay and losses; L1 motion capture or L2 IMU/AHRS with
        the sensor mode); the predictor slot's future (``mdp/future.py``) after them; the grasp candidate tokens come
        with that module."""

        arm_joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": _ARM})
        arm_joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": _ARM})
        gripper_pos = ObsTerm(
            func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[GRIPPER_JOINT_NAME])}
        )
        gripper_closing = ObsTerm(func=mdp.gripper_closing)
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        tcp_target = ObsTerm(func=mdp.tcp_target_b)
        # e^B, e^T, rate of e^B, valid, age, drone yaw (13); the critic's measurement_params reads these two by name
        drone = ObsTerm(func=mdp.drone_estimate)
        # gravity, yaw, position, velocity, angular velocity, sensor mode (14)
        base = ObsTerm(func=mdp.base_measurement)
        # predictor slot (design (B)): e(tau) for tau = 0 .. 1.5 s, the predicted base pose, drone held flag (85);
        # reads the two terms above, so it comes after them
        future = ObsTerm(func=mdp.predicted_future)
        actions = ObsTerm(func=mdp.last_action)
        phase = ObsTerm(func=mdp.judge_phase)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critic extras (with the actor input): true drone and base state, the true future, the drawn measurement
        errors, contact force, time left, level."""

        drone_pos = ObsTerm(func=mdp.drone_pos_b)
        drone_vel = ObsTerm(func=mdp.drone_lin_vel_b)
        drone_yaw = ObsTerm(func=mdp.drone_yaw_rel)
        grasp_in_tcp = ObsTerm(func=mdp.grasp_in_tcp)
        base_rpy = ObsTerm(func=mdp.base_rpy)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        measurement = ObsTerm(func=mdp.measurement_params)
        drone_quat = ObsTerm(func=mdp.drone_quat_b)
        drone_ang_vel = ObsTerm(func=mdp.drone_ang_vel_b)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel_w)
        base_motion = ObsTerm(func=mdp.base_motion_state)
        true_future = ObsTerm(func=mdp.true_future)
        drone_contact = ObsTerm(func=mdp.drone_contact_force, scale=0.1)
        time_left = ObsTerm(func=mdp.time_left)
        level = ObsTerm(func=mdp.curriculum_level)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ObservationsTrueCfg:
    """Actor with the true drone and base state (the layout before the measurement models, server run
    ``v2_teacher_b``, commit 554141a): evaluates those checkpoints and serves as the information ablation."""

    @configclass
    class PolicyCfg(ObsGroup):
        arm_joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": _ARM})
        arm_joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": _ARM})
        gripper_pos = ObsTerm(
            func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[GRIPPER_JOINT_NAME])}
        )
        gripper_closing = ObsTerm(func=mdp.gripper_closing)
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        tcp_target = ObsTerm(func=mdp.tcp_target_b)
        drone_pos = ObsTerm(func=mdp.drone_pos_b)
        drone_vel = ObsTerm(func=mdp.drone_lin_vel_b)
        drone_yaw = ObsTerm(func=mdp.drone_yaw_rel)
        grasp_in_tcp = ObsTerm(func=mdp.grasp_in_tcp)
        base_rpy = ObsTerm(func=mdp.base_rpy)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        actions = ObsTerm(func=mdp.last_action)
        phase = ObsTerm(func=mdp.judge_phase)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        drone_quat = ObsTerm(func=mdp.drone_quat_b)
        drone_ang_vel = ObsTerm(func=mdp.drone_ang_vel_b)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel_w)
        base_motion = ObsTerm(func=mdp.base_motion_state)
        drone_contact = ObsTerm(func=mdp.drone_contact_force, scale=0.1)
        time_left = ObsTerm(func=mdp.time_left)
        level = ObsTerm(func=mdp.curriculum_level)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    # domain randomization: SPRY+ mass and COM (spec 0.758 kg, COM an estimate; +-15 % / +-1 cm until measured, then
    # about +-5 %)
    drone_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("drone", body_names=[DRONE_BODY_NAME]),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    drone_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("drone", body_names=[DRONE_BODY_NAME]),
            "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)},
        },
    )
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    reset_drone = EventTerm(
        func=mdp.reset_drone_in_region,
        mode="reset",
        params={
            "lower": GRASP_REGION[0],
            "upper": GRASP_REGION[1],
            "base_pos_default": BASE_POS_DEFAULT,
            "grasp_offset": SPRY_GRASP_OFFSET,
        },
    )


@configclass
class RewardsCfg:
    """Teacher plan rewards. Weights: per second for the per-step terms, the reward itself for the potential and
    one-time terms (see ``mdp/rewards.py``). Sizes: success <= 100 > grasp quality <= 30 > fine alignment <= 10 >
    approach sum ~10 >> penalties ~5."""

    approach = RewTerm(func=mdp.approach_potential, weight=50.0, params={"gamma": GAMMA, "d_max": 0.5})
    # potential (the per-step form was farmed, see mdp/rewards.py): from far to d = 0 pays 2 x 5 = 10, as the approach
    fine_alignment = RewTerm(func=mdp.fine_alignment, weight=5.0, params={"gamma": GAMMA})
    grasp_quality = RewTerm(func=mdp.grasp_quality, weight=30.0, params={"sigma_c": CAPTURE_RADIUS / 2.0})
    grasp_success = RewTerm(func=mdp.grasp_success, weight=100.0)
    action_change = RewTerm(func=mdp.action_change, weight=-0.15)
    near_relative_speed = RewTerm(func=mdp.near_relative_speed, weight=-0.5)
    safety_filter = RewTerm(func=mdp.safety_filter, weight=-0.5)


@configclass
class TerminationsCfg:
    """The judge must stay first: the failure term and the rewards of the same step read its state."""

    grasp_success = DoneTerm(
        func=mdp.grasp_judge,
        params={
            "gripper_joint": GRIPPER_JOINT_NAME,
            # grip on the SPRY+ waist (58 mm): the fingers stop at 33.7-33.8 deg (check_v2_task grasp, 8 envs); the
            # range keeps about +-6 deg for off-centre grips and the drone size randomization. Empty close: the
            # fingers stop at 64.1-64.3 deg (self collisions), so 62.5 deg = missed
            "angle_range": (0.50, 0.70),
            "empty_angle": 1.09,
            "confirm_time": 0.5,
            "stall_speed": 0.05,
            "hold_time": 1.0,
            "slip_limit": 0.01,
            "close_timeout": 3.5,
            "gripper_body": GRIPPER_BASE_BODY_NAME,
            "tcp_offset": TCP_OFFSET_POS,
            "grasp_offset": SPRY_GRASP_OFFSET,
            "drone_body": DRONE_BODY_NAME,
        },
    )
    grasp_failed = DoneTerm(func=mdp.grasp_failed)
    drone_collision = DoneTerm(func=mdp.drone_collision)
    # the arm shoves the flying drone before the fingers stop inside the grip range (an off-centre or mistimed close)
    drone_pushed_closing = DoneTerm(func=mdp.drone_pushed, params={"stage": "closing"})
    # After the fingers stop inside the grip range the same condition (the base drags the held drone while its hover
    # controller still fights) ends nothing from v2_teacher_e on: the judge's slip and timeout checks decide. In the
    # v2_teacher_d counterfactual (eval_v2 --gripped_push_log, 256 per cell) 263 of the 328 episodes it would have cut
    # succeeded (judge failures among them: timeout 54, slip 6). eval_v2 logs it; --gripped_push_end restores the end
    # for the runs up to v2_teacher_d.
    drone_pushed_gripped: DoneTerm | None = None
    propeller_strike = DoneTerm(
        func=mdp.propeller_strike,
        params={
            "hubs": SPRY_PROP_HUBS,
            "radius": spry_plus.PROP_RADIUS / 1000.0,
            "points_tcp": GRIPPER_POINTS_TCP,
            "camera_body": "wrist_camera",
            "drone_body": DRONE_BODY_NAME,
        },
    )
    left_after_near = DoneTerm(func=mdp.left_after_near)
    workspace_exit = DoneTerm(func=mdp.workspace_exit)
    drone_lost = DoneTerm(func=mdp.drone_lost)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    # per-env levels C0-C3 (C4 after the replay and shock generators), mdp/curriculum.py
    level = CurrTerm(func=mdp.grasp_curriculum, params={"init_level": 0, "max_level": mdp.MAX_LEVEL})
    # logging only: marker in the wrist camera view (mdp/sensors.py, view geometry instead of a view reward)
    marker = CurrTerm(func=mdp.marker_stats)


@configclass
class GraspV2EnvCfg(ManagerBasedRLEnvCfg):
    """v2 grasp env: physics 120 Hz, policy 30 Hz (decimation 4), 10 s episodes."""

    scene: GraspV2SceneCfg = GraspV2SceneCfg(num_envs=1024, env_spacing=3.0, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = SIM_DT
        self.sim.render_interval = self.decimation
        self.sim.physics = DroneGraspPhysicsCfg()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(2.2, -2.0, 2.2), lookat=(0.5, 0.0, 1.5))
        self.actions.drone_hover.judge_term = "grasp_success"


@configclass
class GraspV2TrueObsEnvCfg(GraspV2EnvCfg):
    """The v2 env with the true-state actor (``ObservationsTrueCfg``)."""

    observations: ObservationsTrueCfg = ObservationsTrueCfg()

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.marker = None  # no drone estimate to log


@configclass
class GraspV2StabEnvCfg(GraspV2EnvCfg):
    """The v2 env with the control-cycle gap option (a): the arm's target held still in the rest frame between policy
    steps (``TcpIncrementActionCfg.stabilize``; L1 envs full pose, L2 envs tilt only)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action.stabilize = True


def _drop_future(cfg: GraspV2EnvCfg):
    """Teacher ablation without the predictor slot: no predicted future in the actor, no true future in the critic."""
    cfg.observations.policy.future = None
    cfg.observations.critic.true_future = None


@configclass
class GraspV2NoFutureEnvCfg(GraspV2EnvCfg):
    """The v2 env without the predictor slot (teacher ablation '-future'; everything else as the task)."""

    def __post_init__(self):
        super().__post_init__()
        _drop_future(self)


@configclass
class GraspV2StabNoFutureEnvCfg(GraspV2StabEnvCfg):
    """Option (a) without the predictor slot (teacher ablation '-future' of the ``-Stab`` task)."""

    def __post_init__(self):
        super().__post_init__()
        _drop_future(self)


DRONE_YAW_RANGE_DEG = 90.0
"""Drone yaw at the reset, uniform in +- this about the vertical (``-Yaw`` tasks): with the 180 deg symmetric waist
grip, every heading."""


def use_drone_yaw(cfg: GraspV2EnvCfg):
    """Task revision of the ``-Yaw`` variants (teacher series f on): random drone yaw, the yaw rule layer turning the
    fingers across the waist (2 rad/s; the wrist joint's 1.5 rad/s limit binds first), the measured gripper-drone yaw
    error in the actor input, and the curriculum up to C4 (recorded ship-motion replay, base shocks, gusts). Also the
    safety filter fixes found by ``scripts/hold_feasibility.py``: the leash caps the target instead of pulling it to
    the TCP, and the policy-step IK starts from the last goal."""
    y = math.radians(DRONE_YAW_RANGE_DEG)
    cfg.events.reset_drone.params["yaw_range"] = (-y, y)
    arm = cfg.actions.arm_action
    arm.yaw_follow = True
    arm.yaw_rate = 2.0
    arm.leash_mode = "cap"
    arm.ik_seed = "goal"
    cfg.observations.policy.gripper_yaw = ObsTerm(func=mdp.gripper_yaw_error)
    cfg.curriculum.level.params["max_level"] = 4  # C4: recorded replay, base shocks, gusts


@configclass
class GraspV2StabYawEnvCfg(GraspV2StabEnvCfg):
    """Option (a) with the drone yaw revision (:func:`use_drone_yaw`): the task from ``v2_teacher_f`` on."""

    def __post_init__(self):
        super().__post_init__()
        use_drone_yaw(self)


@configclass
class GraspV2StabYawNoFutureEnvCfg(GraspV2StabYawEnvCfg):
    """The ``-Stab-Yaw`` task without the predictor slot (teacher ablation '-future')."""

    def __post_init__(self):
        super().__post_init__()
        _drop_future(self)


@configclass
class GraspV2StabYawNoFutureSlotEnvCfg(GraspV2StabYawNoFutureEnvCfg):
    """Actor-input control pilots (study_v2_reading proposal 2026-12-25): the no-future teacher plus the predictor
    slot (held, 85) in the actor only, the critic as in the no-future teacher. ``CONTROL``: None (the real slot),
    ``"shuffle"`` (another env's slot, :class:`mdp.shuffle_envs`) or ``"noise"`` (:func:`mdp.gaussian_like`)."""

    CONTROL: str | None = None

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.future = ObsTerm(func=mdp.predicted_future, modifiers=_control_modifiers(self.CONTROL))


@configclass
class GraspV2StabYawNoFutureSlotShuffleEnvCfg(GraspV2StabYawNoFutureSlotEnvCfg):
    CONTROL: str | None = "shuffle"


@configclass
class GraspV2StabYawNoFutureSlotNoiseEnvCfg(GraspV2StabYawNoFutureSlotEnvCfg):
    CONTROL: str | None = "noise"


def _control_modifiers(control: str | None):
    if control is None:
        return None
    func = {"shuffle": mdp.shuffle_envs, "noise": mdp.gaussian_like}[control]
    return [ModifierCfg(func=func)]


@configclass
class GraspV2StabYawOracleEnvCfg(GraspV2StabYawNoFutureEnvCfg):
    """Future oracle L0 (design input level, analysis only: an upper bound on what the future is worth, never a
    student's teacher, never deployed). The teacher without the predictor slot plus the true future in the actor:
    ``e(tau)`` (held definition, true base pose) for tau = 0 .. 1.5 s and the true base pose at 0 .. 1.5 s from the
    motion command (84). The critic reads the policy group, so it gets it too. The drone point moves with the hover
    target's drift (known per episode); its OU disturbance and gusts are not given. Check (zero actions, C3, L1): the
    median error to the realized error tau = 1.5 s later is 29 mm, base part only (``drone_future=False``) 56 mm,
    no-change 58 mm, so with option (a) the drone's drift is most of the knowable future."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.true_future = ObsTerm(
            func=mdp.true_future, params={"relative_to": "held", "drone_future": True}
        )


@configclass
class GraspV2StabYawNoFutureHistCnnEnvCfg(GraspV2StabYawNoFutureEnvCfg):
    """Teacher memory as the design's default (v2 design tex: "teacher 이력 창, 1D CNN 기본"): the no-future teacher
    plus the ``teacher_history`` group (the students' 0.5 s history of the marker estimate, base measurement, TCP, its
    target and the actions, (N, 15, 37)), summarized by the 1D CNN of the students (agent
    ``TeacherHistCnnPPORunnerCfg``) instead of stacked raw into the MLP."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.teacher_history = _history_group(self)


@configclass
class GraspV2StabYawNoFutureBaseHistEnvCfg(GraspV2StabYawNoFutureEnvCfg):
    """The teacher without the predictor slot plus the past base measurements in the actor (user request
    2026-12-25: let the policy read the base motion's history itself instead of a forecast). Window by
    ``env.observations.policy.base_hist.params.seconds`` / ``stride`` (default 2 s at 10 Hz, 20 x 14)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base_hist = ObsTerm(func=mdp.base_history, params={"seconds": 2.0, "stride": 3})


@configclass
class GraspV2StabYawNoFutureBaseHistShuffleEnvCfg(GraspV2StabYawNoFutureBaseHistEnvCfg):
    """Control: another env's base history (2 s, 280), see :class:`GraspV2StabYawNoFutureSlotEnvCfg`."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base_hist.modifiers = _control_modifiers("shuffle")


@configclass
class GraspV2StabYawNoFutureBaseHistNoiseEnvCfg(GraspV2StabYawNoFutureBaseHistEnvCfg):
    """Control: Gaussian noise of the base history's size (280)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.base_hist.modifiers = _control_modifiers("noise")


def use_policy_rate(cfg: GraspV2EnvCfg, policy_hz: float = 25.0, physics_hz: float = 125.0):
    """Run the policy at ``policy_hz`` over physics (and the low-level safety filter) at ``physics_hz``. Design row
    '정책 주기': 25 or 30 Hz, chosen after the RB10 controller period and the laptop's inference latency are measured
    (the RB10 manual gives no control period). What the task states in seconds stays as it is (episode, judge windows,
    delays, predictor horizon, yaw rate, base motion); what it states per policy step is rescaled to keep its meaning
    per second: the TCP move per step (0.45 m/s), the marker and motion-capture dropout chance per step and their
    lengths in steps, the predictor's sample interval (a whole number of steps; the AR order keeps a 2 s span), and the
    discount (the PPO runner's ``gamma`` must be set to the same :func:`policy_rate_gamma`)."""
    dec = round(physics_hz / policy_hz)
    if abs(dec * policy_hz - physics_hz) > 1e-6:
        raise ValueError(f"physics {physics_hz} Hz is not a whole multiple of the policy rate {policy_hz} Hz")
    k = POLICY_HZ / policy_hz  # new step length over the old one
    cfg.decimation = dec
    cfg.sim.dt = 1.0 / physics_hz
    cfg.sim.render_interval = dec
    cfg.actions.arm_action.max_step = cfg.actions.arm_action.max_step * k
    pol = cfg.observations.policy
    steps = lambda r: (max(1, round(r[0] / k)), max(1, round(r[1] / k)))  # noqa: E731
    prob = lambda r: (r[0] * k, r[1] * k)  # noqa: E731
    pol.drone.params["drop_steps"] = steps(pol.drone.params.get("drop_steps", (1, 10)))
    pol.drone.params["drop_prob"] = prob(pol.drone.params.get("drop_prob", (0.0, 0.01)))
    pol.base.params["mocap_drop_steps"] = steps(pol.base.params.get("mocap_drop_steps", (1, 6)))
    pol.base.params["mocap_drop_prob"] = prob(pol.base.params.get("mocap_drop_prob", (0.0, 0.01)))
    if getattr(pol, "future", None) is not None:
        dt = 1.0 / policy_hz
        interval = max(1, round(0.1 / dt)) * dt  # the 0.1 s of the benchmark, rounded to whole steps
        pol.future.params["interval"] = interval
        pol.future.params["order"] = round(20 * 0.1 / interval)
    g = policy_rate_gamma(policy_hz)
    cfg.rewards.approach.params["gamma"] = g
    cfg.rewards.fine_alignment.params["gamma"] = g


def policy_rate_gamma(policy_hz: float) -> float:
    """Discount per step at ``policy_hz`` with the same horizon in seconds as ``GAMMA`` at ``POLICY_HZ``."""
    return GAMMA ** (POLICY_HZ / policy_hz)


@configclass
class GraspV2StabYaw25HzEnvCfg(GraspV2StabYawEnvCfg):
    """The ``-Stab-Yaw`` task with the policy at 25 Hz over physics at 125 Hz (:func:`use_policy_rate`)."""

    def __post_init__(self):
        super().__post_init__()
        use_policy_rate(self, 25.0, 125.0)


HISTORY_S = 0.5
"""Teacher history window [s] (design: a fixed window of the recent arm, base and drone state with a validity
channel; the drone estimate carries its valid flag and age)."""
HISTORY_TERMS = ("drone", "tcp_pos", "tcp_target", "actions")


def _history_group(cfg: GraspV2EnvCfg) -> ObsGroup:
    """(N, k, 37) group: the last ``HISTORY_S`` of the marker estimate (with valid and age), the base measurement,
    the TCP, its target, and the actions, oldest first (the history summary input of the students and of the teacher
    with a 1D CNN summary)."""
    k = max(1, round(HISTORY_S / (cfg.sim.dt * cfg.decimation)))
    hist = {"history_length": k, "flatten_history_dim": False}

    @configclass
    class HistoryCfg(ObsGroup):
        drone = ObsTerm(func=mdp.policy_term, params={"cls_name": "drone_estimate"}, **hist)
        base = ObsTerm(func=mdp.policy_term, params={"cls_name": "base_measurement"}, **hist)
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b, **hist)
        tcp_target = ObsTerm(func=mdp.tcp_target_b, **hist)
        actions = ObsTerm(func=mdp.last_action, **hist)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    return HistoryCfg()


def use_history(cfg: GraspV2EnvCfg, seconds: float = HISTORY_S):
    """Teacher with memory (Step 1 ablation 'memory'): the actor sees the last ``seconds`` of the drone estimate (with
    valid and age), the TCP, its target, and its own actions, stacked and flattened into the MLP input. The teacher
    without it has only the last estimate and its age through a marker loss (the last ~4 cm and the closing)."""
    k = max(1, round(seconds / (cfg.sim.dt * cfg.decimation)))
    for name in HISTORY_TERMS:
        term = getattr(cfg.observations.policy, name)
        term.history_length = k
        term.flatten_history_dim = True


@configclass
class GraspV2StabYawHistEnvCfg(GraspV2StabYawEnvCfg):
    """The ``-Stab-Yaw`` task with the teacher history window (:func:`use_history`)."""

    def __post_init__(self):
        super().__post_init__()
        use_history(self)


@configclass
class GraspV2StabYawNoVelEnvCfg(GraspV2StabYawEnvCfg):
    """The ``-Stab-Yaw`` task without the measured rate of ``e^B`` in the actor (teacher ablation 'drone velocity';
    the critic keeps the true velocity)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.drone.params["zero_rate"] = True


WRIST_CAM_SIZE = (128, 96)
"""Student wrist image size [px] (D456 intrinsics scaled from 640 x 480; same field of view)."""


def use_wrist_camera(cfg: GraspV2EnvCfg, width: int = WRIST_CAM_SIZE[0], height: int = WRIST_CAM_SIZE[1]):
    """Student input (Step 2a): the wrist D456 as a tiled camera, RGB and depth along the optical axis, below the
    assembly's ``wrist_camera_color_optical_frame`` (ROS convention, no offset; intrinsics from ``assets/cameras.py``).
    Isaac Lab turns camera rendering on by itself when the scene has a camera."""
    from isaaclab.sensors import TiledCameraCfg

    from drone_grasp_rl.assets.arms import RB10_1300E_RH_P12_D456_PRIM_PATHS
    from drone_grasp_rl.assets.cameras import D456, pinhole_spawn_cfg

    cfg.scene.wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/"
        + RB10_1300E_RH_P12_D456_PRIM_PATHS["wrist_camera_color_optical_frame"]
        + "/cam",
        offset=TiledCameraCfg.OffsetCfg(convention="ros"),
        spawn=pinhole_spawn_cfg(D456),
        data_types=["rgb", "distance_to_image_plane"],
        width=width,
        height=height,
    )


@configclass
class GraspV2StabYawCamEnvCfg(GraspV2StabYawEnvCfg):
    """The ``-Stab-Yaw`` task with the student's wrist camera (:func:`use_wrist_camera`)."""

    def __post_init__(self):
        super().__post_init__()
        use_wrist_camera(self)


@configclass
class GraspV2StabYawStillEnvCfg(GraspV2StabYawEnvCfg):
    """Baseline (S) (design: still training + action-side kinematic compensation, STDArm): the ``-Stab-Yaw`` task
    with the base at rest in every episode (curriculum fixed at C0; the drone drift, measurement models and
    randomization stay). Evaluated on the moving grid as ``-Stab-Yaw``: option (a) re-expresses the held target with
    the measured base pose, which is the kinematic compensation (here with the delayed current pose, not yet the
    predictor's future pose)."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.level.params["fixed_level"] = 0


STUDENT_FUTURE_HORIZON = 1.5
STUDENT_FUTURE_STEP = 0.1
"""The predictor slot's e(tau) times (tau = 0, 0.1, .., 1.5 s: 16 trajectory tokens), as the policy future term."""

STUDENT_NUM_ENVS = 1024
"""Student environments: the rollout stores the images (4 x 96 x 128 floats = 197 kB per env and step; 24 steps x
1024 envs = 4.8 GB), and the cameras render every step."""


def use_student(
    cfg: GraspV2EnvCfg, future: bool = False, history: bool = True, marker: bool = True, teacher_future: bool = True
):
    """Student task (Step 2a): the wrist camera (:func:`use_wrist_camera`), the ``student`` group (the teacher's
    ``policy`` group without the predictor slot unless ``future``; the stateful terms read the teacher's own
    realization through :func:`mdp.policy_term`, so teacher and student see the same marker readings),
    ``student_history`` (with ``history``: the last 0.5 s for the history summary, (N, 15, 37)),
    ``student_memory`` (the M candidate tokens, (N, 63); only the +M candidates use it) and
    ``student_image`` (:func:`mdp.wrist_rgbd`, (N, 4, 96, 128)). The ``policy`` group stays for the teacher labels.
    Without ``marker`` (exploration of the design question in v2_plan Step 2a "해석 주의", option (c)) the student gets
    no marker estimate of the drone, neither now nor in the history, and must find the drone in the image; only for
    candidates without the future and M, which are built from the estimate. Without ``teacher_future`` the teacher
    (``policy`` group) is the one trained without the predictor slot (v2_plan gate 1 choice); the predictor still runs
    for the student's slot, in a group of its own (``predictor``) that no network reads."""
    import copy

    from .mdp.sensors import _SteppedTerm

    pred = cfg.observations.policy.future
    if not teacher_future:
        # the predictor runs only for the student here: it reads the student's view of the marker estimate
        pred.params = {**pred.params, "drone_view": "student"}
        # before the student groups: their terms read this instance (the only predicted_future, so the registered
        # one) when the manager infers their shapes, and the M tokens read its output (mdp.sensors._sensor_term)
        _drop_future(cfg)

        @configclass
        class PredictorCfg(ObsGroup):
            future = pred

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = True

        cfg.observations.predictor = PredictorCfg()
    use_wrist_camera(cfg)
    student = copy.deepcopy(cfg.observations.policy)
    n_e = 3 * (round(STUDENT_FUTURE_HORIZON / STUDENT_FUTURE_STEP) + 1)
    if future:
        # predictor slot split: e(tau) (16 x 3) as its own group (candidate 2 appends it to the query, candidate 3
        # attends to it as tokens), the predicted base pose and the held flag stay in the query
        p = pred.params
        assert p.get("horizon", 1.5) == STUDENT_FUTURE_HORIZON and p.get("tau_step", 0.1) == STUDENT_FUTURE_STEP
        student.future = ObsTerm(func=mdp.policy_term, params={"cls_name": "predicted_future", "start": n_e})

        @configclass
        class FutureCfg(ObsGroup):
            e_tau = ObsTerm(func=mdp.policy_term, params={"cls_name": "predicted_future", "stop": n_e})

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = True

        cfg.observations.student_future = FutureCfg()
    else:
        student.future = None
    # stateful terms (marker estimate, base measurement, predictor): read the teacher's realization, not a new draw
    for name, term in list(vars(student).items()):
        if isinstance(term, ObsTerm) and isinstance(term.func, type) and issubclass(term.func, _SteppedTerm):
            setattr(
                student,
                name,
                ObsTerm(
                    func=mdp.policy_term,
                    params={"cls_name": term.func.__name__, "view": "student"},
                    history_length=term.history_length,
                    flatten_history_dim=term.flatten_history_dim,
                ),
            )
    if not marker:
        assert not future, "the predictor's drone point comes from the marker estimate"
        student.drone = None
    cfg.observations.student = student

    @configclass
    class ImageCfg(ObsGroup):
        # mode "off" is mdp.wrist_rgbd exactly; "train" / "heldout" augment (mdp.image_aug), e.g. the hydra override
        # env.observations.student_image.image.params.mode=train
        image = ObsTerm(func=mdp.wrist_rgbd_aug, params={"mode": "off"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    cfg.observations.student_image = ImageCfg()

    @configclass
    class AuxCfg(ObsGroup):
        """(N, 4): the drone center in the camera's optical axes and its in-image flag, the target of the image
        auxiliary loss (:class:`drone_grasp_rl.rl.algorithms.AuxDistillation`); no network reads it."""

        drone_cam = ObsTerm(func=mdp.drone_camera_target)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    cfg.observations.student_aux = AuxCfg()

    if history:
        cfg.observations.student_history = _history_group(cfg)
        cfg.observations.student_history.drone.params = {"cls_name": "drone_estimate", "view": "student"}
        if not marker:
            cfg.observations.student_history.drone = None

    @configclass
    class MemoryCfg(ObsGroup):
        """(N, 9 x 7): the grasp-candidate tokens of M (:class:`mdp.candidate_tokens`); used by the +M candidates."""

        tokens = ObsTerm(func=mdp.candidate_tokens, params={"probe": "none"})  # probe: evaluation only (memory.py)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    cfg.observations.student_memory = MemoryCfg()
    cfg.scene.num_envs = STUDENT_NUM_ENVS


@configclass
class GraspV2StabYawStudentEnvCfg(GraspV2StabYawEnvCfg):
    """Student on the ``-Stab-Yaw`` task (candidates 1 and 7; the agent entry point picks the model)."""

    def __post_init__(self):
        super().__post_init__()
        use_student(self)


@configclass
class GraspV2StabYawStudentNoMarkerEnvCfg(GraspV2StabYawEnvCfg):
    """Student without the marker estimate (finds the drone in the image; candidates 1, 7, 9 without M)."""

    def __post_init__(self):
        super().__post_init__()
        use_student(self, marker=False)


@configclass
class GraspV2StabYawStudentFutureEnvCfg(GraspV2StabYawEnvCfg):
    """Student with the predicted future on the ``-Stab-Yaw`` task (candidates 2 and 3)."""

    def __post_init__(self):
        super().__post_init__()
        use_student(self, future=True)


@configclass
class GraspV2StabYawStudentNoFutTeacherEnvCfg(GraspV2StabYawEnvCfg):
    """Candidates 1, 7, 9 distilled from the teacher trained without the predictor slot (``-Stab-Yaw-NoFuture``)."""

    def __post_init__(self):
        super().__post_init__()
        use_student(self, teacher_future=False)


@configclass
class GraspV2StabYawStudentNoMarkerNoFutTeacherEnvCfg(GraspV2StabYawEnvCfg):
    """Student without the marker estimate (option (c)) distilled from the teacher without the predictor slot."""

    def __post_init__(self):
        super().__post_init__()
        use_student(self, marker=False, teacher_future=False)


@configclass
class GraspV2StabYawStudentFutureNoFutTeacherEnvCfg(GraspV2StabYawEnvCfg):
    """Candidates 2 and 3 distilled from the teacher trained without the predictor slot; the student keeps its slot."""

    def __post_init__(self):
        super().__post_init__()
        use_student(self, future=True, teacher_future=False)


def use_aruco_drone(cfg: GraspV2EnvCfg):
    """Render the SPRY+ variant with its ArUco sticker (``assets/drone_markers.py``; same physics), so the student's
    image shows the sticker the marker estimate comes from (realistic view, user 2026-12-28)."""
    from drone_grasp_rl.assets.drones import SPRY_PLUS_ARUCO_USD_PATH

    cfg.scene.drone = cfg.scene.drone.replace(
        spawn=cfg.scene.drone.spawn.replace(usd_path=str(SPRY_PLUS_ARUCO_USD_PATH))
    )


@configclass
class GraspV2StabYawStudentFutureNoFutTeacherArucoEnvCfg(GraspV2StabYawStudentFutureNoFutTeacherEnvCfg):
    """:class:`GraspV2StabYawStudentFutureNoFutTeacherEnvCfg` with the sticker rendered (:func:`use_aruco_drone`)."""

    def __post_init__(self):
        super().__post_init__()
        use_aruco_drone(self)


@configclass
class GraspV2StabYawStudentNoFutTeacherArucoEnvCfg(GraspV2StabYawStudentNoFutTeacherEnvCfg):
    """:class:`GraspV2StabYawStudentNoFutTeacherEnvCfg` (candidates 1, 7, 7-R, 9) with the sticker rendered
    (:func:`use_aruco_drone`), for the realistic-view (ii) recipe on the other image students."""

    def __post_init__(self):
        super().__post_init__()
        use_aruco_drone(self)


RESIDUAL_MAX = 0.03
"""(3R): largest shift of the inner MPC's target per axis [m]."""


def use_residual_mpc(cfg: GraspV2EnvCfg, mpc_params: dict | None = None, stabilize: bool = False):
    """(3R) Residual MPC on the task it is given (``mdp/residual_mpc.py``): the tuned (3+) plans the arm, the policy
    learns a residual on its target and the close command. Default: the 1.5/6 tuning (``TUNED_MPC_GRASP``, option
    (a) off, as the tuning chose)."""
    from .baselines import TUNED_MPC_GRASP

    params = dict(TUNED_MPC_GRASP if mpc_params is None else mpc_params)
    arm = mdp.residual_from(cfg.actions.arm_action, residual_max=RESIDUAL_MAX, mpc_params=params)
    arm.stabilize = stabilize
    cfg.actions.arm_action = arm
    cfg.observations.policy.mpc_increment = ObsTerm(func=mdp.mpc_increment)


@configclass
class GraspV2YawResidualMpcEnvCfg(GraspV2StabYawEnvCfg):
    """(3R) on the ``-Stab-Yaw`` task (drone yaw, C4, leash cap; (a) off for the inner MPC)."""

    def __post_init__(self):
        super().__post_init__()
        use_residual_mpc(self)


@configclass
class GraspV2YawResidualMpcA9EnvCfg(GraspV2StabYawEnvCfg):
    """(3R) at the joint limits 1.5 rad/s / 9 rad/s^2 (user decision 2026-12-25) with the inner (3+) of that tuning
    (``TUNED_MPC_GRASP_A9``, option (a) on, as the tuning chose): the same MPC as the (3+) row at 1.5/9."""

    def __post_init__(self):
        super().__post_init__()
        from .baselines import TUNED_MPC_GRASP_A9

        self.actions.arm_action.joint_acc_limit = 9.0
        use_residual_mpc(self, mpc_params=TUNED_MPC_GRASP_A9, stabilize=True)


@configclass
class GraspV2YawResidualMpcA9RuleEnvCfg(GraspV2YawResidualMpcA9EnvCfg):
    """(3R) at 1.5/9 with the close command as a residual on the inner (3+)'s close rule
    (``mdp.ResidualGripperAction``): with a zero residual it is the (3+) row, close rule included. The first (3R) run
    (``-ResidualMPC-A9``) learned the close from scratch and stayed below its own MPC (40.3 against about 47 % over
    the seen cells, curriculum flat from iteration 600)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.gripper_action = mdp.gripper_residual_from(self.actions.gripper_action)


@configclass
class GraspV2YawResidualMpcA9RuleRvEnvCfg(GraspV2StabYawEnvCfg):
    """(3R) under the realistic marker view (``drone_estimate(realistic="all")``: the residual policy and its inner
    MPC both see it), built on the (3+) re-tuned under that view (``TUNED_MPC_GRASP_A9_RV``, option (a) off, as that
    tuning chose); close command as a residual on the inner close rule, as in
    :class:`GraspV2YawResidualMpcA9RuleEnvCfg`. With a zero residual it is the realistic-view (3+) row."""

    def __post_init__(self):
        super().__post_init__()
        from .baselines import TUNED_MPC_GRASP_A9_RV

        self.actions.arm_action.joint_acc_limit = 9.0
        use_residual_mpc(self, mpc_params=TUNED_MPC_GRASP_A9_RV, stabilize=False)
        self.actions.gripper_action = mdp.gripper_residual_from(self.actions.gripper_action)
        self.observations.policy.drone.params["realistic"] = "all"


def use_start_region_v2(cfg: GraspV2EnvCfg):
    """Start the episodes in ``GRASP_REGION_V2`` from ``START_JOINT_POS_V2_DEG``, with the workspace box lower x at
    ``WORKSPACE_X_LOWER_V2`` (reach map). Not the default yet: the runs up to ``v2_teacher_e`` used ``GRASP_REGION``."""
    lo, hi = GRASP_REGION_V2
    cfg.events.reset_drone.params["lower"] = lo
    cfg.events.reset_drone.params["upper"] = hi
    cfg.scene.drone.init_state = cfg.scene.drone.init_state.replace(pos=(lo[0] + 0.1, 0.0, BASE_POS_DEFAULT[2] + 0.75))
    start = {k: math.radians(v) for k, v in START_JOINT_POS_V2_DEG.items()}
    cfg.scene.robot.init_state = cfg.scene.robot.init_state.replace(
        joint_pos={**cfg.scene.robot.init_state.joint_pos, **start}
    )
    ws = cfg.actions.arm_action.workspace_lower
    cfg.actions.arm_action.workspace_lower = (WORKSPACE_X_LOWER_V2, ws[1], ws[2])
