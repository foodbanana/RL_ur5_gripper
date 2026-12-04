# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR5 + RH-P12-RN(A) drone grasp environment, starting from ``under_drone`` below the drone."""

from pathlib import Path

from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import clone, configclass, replace

from isaaclab_tasks.utils import preset

from drone_grasp_rl.assets.drones import DRONE_BODY_NAME
from drone_grasp_rl.assets.robots import (
    ARM_JOINT_NAMES,
    BASE_BODY_NAME,
    BODY_PRIM_PATHS,
    FINGER_BODY_NAMES,
    GRIPPER_CLOSED_POS,
    GRIPPER_JOINT_NAME,
    GRIPPER_PROFILE_VELOCITY,
    TCP_BODY_NAME,
    TCP_OFFSET_POS,
    UNDER_DRONE_TCP_POS_B,
    UR5_RHP12_CFG,
)
from drone_grasp_rl.physics import PHYSICS_VARIANT

from ... import grasp_env_cfg as grasp
from ... import mdp

FRAME_MARKER_SMALL_CFG = clone(FRAME_MARKER_CFG)
FRAME_MARKER_SMALL_CFG.markers["frame"].scale = (0.1, 0.1, 0.1)
"""Frame axes for ``ee_frame`` in play: a fifth of the default (0.5), the size the cabinet example uses."""

FINGER_CONTACT_SENSORS = [f"{name.removeprefix('rh_p12_rn_')}_contact" for name in FINGER_BODY_NAMES]
"""One drone-filtered contact sensor per finger link: ``r1_contact``, ``r2_contact``, ``l1_contact``, ``l2_contact``."""


def _robot_path(body_name: str) -> str:
    return "{ENV_REGEX_NS}/Robot/" + BODY_PRIM_PATHS[body_name]


@configclass
class UR5GraspSceneCfg(grasp.GraspSceneCfg):
    """Scene with the UR5 at the env origin on the table top."""

    robot: ArticulationCfg = UR5_RHP12_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=UR5_RHP12_CFG.init_state.replace(pos=(0.0, 0.0, grasp.TABLE_TOP_Z)),
    )

    ee_frame = FrameTransformerCfg(
        prim_path=_robot_path(BASE_BODY_NAME),
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=_robot_path(TCP_BODY_NAME), name="tcp", offset=OffsetCfg(pos=TCP_OFFSET_POS)
            ),
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Drone/" + DRONE_BODY_NAME, name="drone"),
        ],
        debug_vis=False,
        visualizer_cfg=replace(FRAME_MARKER_SMALL_CFG, prim_path="/Visuals/EEFrame"),
    )

    def __post_init__(self):
        super().__post_init__()
        # The converted robot carries one physics payload per engine.
        self.robot.spawn.variants["Physics"] = preset(default=PHYSICS_VARIANT["isaacsim_physx"], **PHYSICS_VARIANT)
        for body_name, sensor_name in zip(FINGER_BODY_NAMES, FINGER_CONTACT_SENSORS, strict=True):
            setattr(
                self,
                sensor_name,
                ContactSensorCfg(
                    prim_path=_robot_path(body_name),
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Drone/" + DRONE_BODY_NAME],
                ),
            )


@configclass
class UR5ActionsCfg(grasp.ActionsCfg):
    """Bounded arm joint goal steps and an open/close gripper command."""

    # Goal moves at most 0.05 rad per 30 Hz step (1.5 rad/s, the old IK's joint target speed limit), reached by
    # linear interpolation like the old repo's 33 ms command interpolation.
    # domain randomization: 0-1 extra policy steps (0-33 ms) of command delay per episode
    # Smoothing, slowing within 25 cm of the grasp point and holding still once grasped: the teacher's demonstrations
    # should be calm (before these: median 27 cm/s over the last 5 cm and 7 deg/s of arm motion while holding; with
    # them 14 cm/s and 0.1 deg/s at the same success rate).
    arm_action = mdp.InterpolatedRelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        max_step=0.05,
        delay_steps=(0, 1),
        smoothing=0.5,
        slow_distance=0.25,
        min_step_scale=0.1,
        hold_after_grasp=True,
    )
    # Only the leader joint is commanded; the three mimic joints follow it. The target moves at the real
    # gripper's profile speed (fully closed in 2.2 s); action < 0 closes and stays closed for the episode.
    gripper_action = mdp.ProfiledBinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[GRIPPER_JOINT_NAME],
        open_command_expr={GRIPPER_JOINT_NAME: 0.0},
        close_command_expr={GRIPPER_JOINT_NAME: GRIPPER_CLOSED_POS},
        profile_velocity=GRIPPER_PROFILE_VELOCITY,
        # one grasp attempt per episode; also lets an exploring policy actually close the gripper
        latch_close=True,
    )


@configclass
class UR5GraspEnvCfg(grasp.GraspEnvCfg):
    """UR5 + RH-P12-RN(A) drone grasp."""

    scene: UR5GraspSceneCfg = UR5GraspSceneCfg(num_envs=1024, env_spacing=3.0, replicate_physics=True)
    actions: UR5ActionsCfg = UR5ActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        arm = SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True)
        self.observations.policy.arm_joint_pos.params["asset_cfg"] = arm
        self.observations.policy.arm_joint_vel.params["asset_cfg"] = arm
        self.rewards.joint_vel.params["asset_cfg"] = arm
        self.rewards.joint_acc.params["asset_cfg"] = arm
        self.observations.policy.finger_contact.params["sensor_names"] = FINGER_CONTACT_SENSORS
        self.rewards.joint_limits.params["asset_cfg"] = arm
        self.observations.policy.gripper_pos.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[GRIPPER_JOINT_NAME]
        )
        self.observations.critic.finger_contact.params["sensor_names"] = FINGER_CONTACT_SENSORS
        self.events.finger_material = grasp.contact_material(SceneEntityCfg("robot", body_names=FINGER_BODY_NAMES))
        # keep an ArUco marker in the wrist camera's view while approaching (all bases; the real robot reads the drone
        # pose from this camera): +visible, -lost for more than 0.2 s; not within 5 cm of the grasp point
        from isaaclab.managers import RewardTermCfg as RewTerm

        from .camera import marker_view

        self.rewards.marker_view = RewTerm(
            func=marker_view, weight=1.0, params={"visible_weight": 0.25, "lost_weight": 0.5}
        )
        # domain randomization: arm drive stiffness and damping x0.8-1.25 (log-uniform) per environment
        self.events.arm_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES),
                "stiffness_distribution_params": (0.8, 1.25),
                "damping_distribution_params": (0.8, 1.25),
                "operation": "scale",
                "distribution": "log_uniform",
            },
        )
        # Curriculum: half of the training resets put the drone 0-30 cm right above the start TCP, the rest use the
        # reference positions (play: none). 0-10 cm only taught the final rise and close; the approach from the
        # reference positions was lost until the range covered the full 30 cm.
        self.events.reset_drone.params.update(
            near_fraction=0.5,
            start_tcp_pos_b=UNDER_DRONE_TCP_POS_B,
            grasp_offset=mdp.GRASP_OFFSET,
            near_height_range=(0.0, 0.30),
        )
        self.terminations.grasp_success.params.update(
            right_sensors=[s for s in FINGER_CONTACT_SENSORS if s.startswith("r")],
            left_sensors=[s for s in FINGER_CONTACT_SENSORS if s.startswith("l")],
            gripper_joint=GRIPPER_JOINT_NAME,
        )


@configclass
class UR5GraspRecordEnvCfg(UR5GraspEnvCfg):
    """Drone grasp with the wrist camera, for recording VLA demonstrations with a trained teacher.

    Same task, observations and actions as :class:`UR5GraspEnvCfg` (the teacher checkpoint loads unchanged); the
    camera is a scene sensor read by ``scripts/record_demos.py``, not a policy input. Starts from the 25 reference
    positions only (no near-start curriculum), physics randomization on as in training.
    """

    def __post_init__(self):
        super().__post_init__()
        _setup_recording(self)


def _setup_recording(cfg):
    """Wrist camera, a ceiling and a key light for visual randomization, the 25 reference starts only."""
    from .camera import wrist_camera_cfg
    from .visuals import ceiling_cfg, key_light_cfg

    cfg.scene.wrist_cam = wrist_camera_cfg()
    # backdrop and shadows for the camera; randomized between recording rounds (visuals.randomize_visuals)
    cfg.scene.ceiling = ceiling_cfg()
    cfg.scene.key_light = key_light_cfg()
    cfg.scene.num_envs = 16
    # visual randomization edits per-environment USD prims; replicated environments are clones the renderer does
    # not read back from USD (a changed ceiling color did not show), as Isaac Lab's visual color terms also require
    cfg.scene.replicate_physics = False
    cfg.events.reset_drone.params["near_fraction"] = 0.0
    # no curricula: rewards do not matter while recording, and a moving base keeps its full amplitude (scale 1)
    cfg.curriculum = None


@configclass
class UR5GraspStewartEnvCfg(UR5GraspEnvCfg):
    """The drone grasp with the UR5 on the closed-loop Stewart platform (``assets/stewart.py``), no table.

    - the UR5 and the platform are one articulation (``assets/mounted.py``, ``ur5_on_stewart``): the robot base is
      fixed to the top plate (rotation center = mount) by a joint inside the articulation, so the arm loads the legs
      on PhysX and Newton alike; robot base 1.0 m above the floor, the drone at the same base-relative targets as on
      the table
    - ``base_motion``: the platform controller (pose command -> inverse kinematics -> leg actuators), presets of the
      data collection repo, amplitude ramped up by the ``base_motion`` curriculum while the success rate holds
    - the drone follows the base pose in the plane with latency and PX4-style limits (``follow_asset``): the robot
      sends its base pose, so the targets stay reachable
    - the policy additionally observes the base IMU (6, appended at the end of the policy group)
    """

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import CurriculumTermCfg as CurrTerm
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        from drone_grasp_rl.assets import stewart as st
        from drone_grasp_rl.assets.bases import STEWART_CFG, STEWART_LEG_JOINTS
        from drone_grasp_rl.assets.mounted import mounted_robot_cfg

        scene = self.scene
        scene.table = None
        scene.robot = mounted_robot_cfg(scene.robot, STEWART_CFG, "ur5_on_stewart")
        drone_pos = scene.drone.init_state.pos
        scene.drone = scene.drone.replace(
            init_state=scene.drone.init_state.replace(
                pos=(drone_pos[0], drone_pos[1], drone_pos[2] - grasp.TABLE_TOP_Z + st.HEIGHT)
            )
        )
        self.actions.base_motion = mdp.StewartMotionCfg(
            leg_joint_names=STEWART_LEG_JOINTS,
            # mostly small and mid, a little big (user decision 2026-11-22: big kept to see it, about 11 %): with the
            # platform moving from the start, big (x, z +-15 cm, roll / pitch +-6 deg, the base up to 0.3 m/s)
            # pushed the drone away in most approaches; the drone follows the base in x and y only (not z)
            preset_weights={"small": 1.0, "mid": 1.0, "big": 0.25},
        )
        self.actions.drone_hover.follow_asset = "robot"
        # the plain scene reset unless the platform runs in continuous mode (base_motion.continuous=True): then it
        # keeps the platform's joints and only the arm, the gripper and the drone reset
        self.events.reset_scene.func = mdp.reset_scene_keep_base
        # near the grasp point limit the TCP speed relative to the drone, not the joint step: with the joint step at
        # 0.1 the arm could not follow the platform's vertical motion while the gripper closed (big: the drone was
        # pushed away in most failures). try27b (from 25i, 3000 it): small / mid / big 97.1 / 96.2 / 82.5 % vs
        # 97.5 / 95.4 / 62.7 % (seeds 1, 2), last 5 cm approach 112 instead of 186 mm/s
        self.actions.arm_action.slow_mode = "relative"
        self.observations.policy.base_imu = ObsTerm(func=mdp.base_imu)
        # privileged (teacher): base velocity, displacement and tilt; scaled to about unit size
        self.observations.policy.base_state = ObsTerm(
            func=mdp.base_state, params={"default_pos": (0.0, 0.0, st.HEIGHT)}, scale=5.0
        )
        # pushing the drone was the main failure on the moving platform: -40 (fixed base -20) took mid from
        # 90.6 to 94.5 % with no knocked drone (try25e vs try25f)
        self.rewards.drone_push.weight = -40.0
        self.curriculum.base_motion = CurrTerm(func=mdp.ramp_base_motion, params={"initial": 0.0, "final": 1.0})


@configclass
class UR5GraspStudentEnvCfg(UR5GraspEnvCfg):
    """The fixed-base grasp with a ``student`` observation group for distilling the teacher into a deployable policy.

    The student sees only what the real robot can measure: arm joints, gripper position, TCP (forward kinematics),
    its own last action and gripper command, and the drone pose from the wrist camera's ArUco markers
    (``camera.marker_drone_pose_b``: detection by geometry, noise and latency from ``scripts/study_aruco.py``, the
    reading held with its age when no marker is seen), over the last ``STUDENT_HISTORY`` policy steps. The teacher
    keeps its ``policy`` group (52 entries with the simulator-only state).
    """

    def __post_init__(self):
        super().__post_init__()
        _add_student_obs(self)


STUDENT_HISTORY = 3


def _add_student_obs(cfg):
    """The deployable ``student`` group: the policy group without the simulator-only entries, the ArUco marker drone
    pose instead of mocap (base IMU kept on moving bases), over the last ``STUDENT_HISTORY`` policy steps."""
    import copy

    from isaaclab.managers import ObservationTermCfg as ObsTerm

    from .camera import marker_drone_pose_b

    student = copy.deepcopy(cfg.observations.policy)
    for name in ("drone_pos_true", "drone_quat_true", "drone_vel", "drone_in_tcp", "finger_contact", "grasped"):
        setattr(student, name, None)
    if getattr(student, "base_state", None) is not None:  # privileged base state (Stewart teacher)
        student.base_state = None
    # long marker losses (0.2-1 s, about every 3 s) besides the geometric visibility and finger occlusion, so the
    # student learns what to do without a fresh reading
    student.drone_pose = ObsTerm(func=marker_drone_pose_b, params={"blackout_rate": 0.01})
    student.history_length = STUDENT_HISTORY
    student.flatten_history_dim = True
    cfg.observations.student = student
    # deployable safety rule: within 25 cm of the drone (but not the last 5 cm, where the fingers hide the markers) and
    # before the close command, a marker reading older than 0.2 s slows the arm to 0.3x. Stopping instead, or keeping
    # the rule while closing, cost success (Stewart ss8b mid / big with marker losses: no rule 78.9 / 57.8, this
    # 88.3 / 55.5, stop at 0.2 s 77.7 / 48.4); without losses it changes nothing (89.8 / 71.9)
    cfg.actions.arm_action.stale_marker_age = 0.2
    cfg.actions.arm_action.stale_min_distance = 0.05
    cfg.actions.arm_action.stale_before_close = True


@configclass
class UR5GraspHuskyEnvCfg(UR5GraspEnvCfg):
    """The drone grasp with the UR5 on a Husky A200 that drives straight back and forth (no table).

    The Husky drives along its x axis like the data collection repo's kinematic Husky (``mdp.HuskyMotion``:
    0.30 m out and back at 0.05 m/s, provisional), as a carriage on a stiff driven rail that carries the Husky's
    look and, through a fixed joint inside one articulation (``assets/mounted.py``, ``ur5_on_husky_rail``), the robot
    (Clearpath's Husky + UR5 mount, yaw -90 deg). Drone following,
    base IMU and the motion curriculum as in :class:`UR5GraspStewartEnvCfg`.
    """

    def __post_init__(self):
        super().__post_init__()
        import math

        from isaaclab.managers import CurriculumTermCfg as CurrTerm
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        from drone_grasp_rl.assets.bases import (
            HUSKY_BASE_HEIGHT,
            HUSKY_RAIL_CFG,
            HUSKY_ROBOT_MOUNT_POS,
            HUSKY_ROBOT_MOUNT_YAW_DEG,
            HUSKY_VISUAL_CFG,
        )
        from drone_grasp_rl.assets.mounted import mounted_robot_cfg

        scene = self.scene
        scene.table = None
        scene.robot = mounted_robot_cfg(scene.robot, HUSKY_RAIL_CFG, "ur5_on_husky_rail")
        # the Husky's meshes on the carriage of the mounted robot's rail
        scene.husky = HUSKY_VISUAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot/Base/carriage/husky")
        yaw = math.radians(HUSKY_ROBOT_MOUNT_YAW_DEG)
        base = (HUSKY_ROBOT_MOUNT_POS[0], HUSKY_ROBOT_MOUNT_POS[1], HUSKY_BASE_HEIGHT + HUSKY_ROBOT_MOUNT_POS[2])
        # the drone at the same base-relative place as on the table
        d = scene.drone.init_state.pos
        d_b = (d[0], d[1], d[2] - grasp.TABLE_TOP_Z)
        c, s = math.cos(yaw), math.sin(yaw)
        scene.drone = scene.drone.replace(
            init_state=scene.drone.init_state.replace(
                pos=(base[0] + c * d_b[0] - s * d_b[1], base[1] + s * d_b[0] + c * d_b[1], base[2] + d_b[2])
            )
        )
        self.actions.base_motion = mdp.HuskyMotionCfg()
        self.actions.drone_hover.follow_asset = "robot"
        self.observations.policy.base_imu = ObsTerm(func=mdp.base_imu)
        self.curriculum.base_motion = CurrTerm(func=mdp.ramp_base_motion, params={"initial": 0.0, "final": 1.0})


@configclass
class UR5GraspStewartRecordEnvCfg(UR5GraspStewartEnvCfg):
    """:class:`UR5GraspStewartEnvCfg` with the recording setup (wrist camera, visual randomization), full motion."""

    def __post_init__(self):
        super().__post_init__()
        _setup_recording(self)


@configclass
class UR5GraspHuskyRecordEnvCfg(UR5GraspHuskyEnvCfg):
    """:class:`UR5GraspHuskyEnvCfg` with the recording setup (wrist camera, visual randomization), full motion."""

    def __post_init__(self):
        super().__post_init__()
        _setup_recording(self)


@configclass
class UR5GraspStewartStudentEnvCfg(UR5GraspStewartEnvCfg):
    """:class:`UR5GraspStewartEnvCfg` with the deployable ``student`` group (marker drone pose, base IMU) plus the
    platform's top-plate pose and rates from its leg encoders by forward kinematics (``mdp.stewart_fk_state``), the
    deployable counterpart of the teacher's privileged ``base_state``."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        from drone_grasp_rl.assets.bases import STEWART_LEG_JOINTS

        _add_student_obs(self)
        # pose ~0.1 m / 0.1 rad and rates ~0.3 m/s: scaled to about unit size
        self.observations.student.stewart_fk = ObsTerm(
            func=mdp.stewart_fk_state, params={"leg_joint_names": STEWART_LEG_JOINTS}, scale=5.0
        )
        # deployable slowdown near the grasp point: the drone velocity from the marker readings (Kalman filter), the
        # distance to the grasp point from the last marker reading, and the base-induced TCP velocity from the
        # leg encoders' forward kinematics (no simulator-only state in the action processing)
        # EMA by default (the existing students were distilled with it). The Kalman filter (velocity_filter="kalman")
        # used to break in training (TF32 matrix products on world positions, fixed in camera.py); evaluated with it,
        # the student B4 gained 1-7 %p in all conditions (docs/attention_grasp_structures.md section 23)
        self.observations.student.drone_pose.params["velocity_filter"] = "ema"
        self.actions.arm_action.drone_velocity = "marker"
        self.actions.arm_action.grasp_distance = "marker"
        self.actions.arm_action.base_velocity = "fk"


@configclass
class UR5GraspHuskyStudentEnvCfg(UR5GraspHuskyEnvCfg):
    """:class:`UR5GraspHuskyEnvCfg` with the deployable ``student`` group (marker drone pose, base IMU)."""

    def __post_init__(self):
        super().__post_init__()
        _add_student_obs(self)


def _setup_image_student(cfg, num_envs: int = 128):
    """The image student: the wrist camera's RGB + depth (``student_image``, (4, 96, 128)) and the student's
    proprioception without the marker drone pose (``student_proprio``: joints, gripper, TCP, last action, close
    command, and the base IMU / Stewart FK on moving bases, with the student's history). The marker group stays for
    the deployable slowdown (distance and drone velocity from the marker readings), not as a policy input. Visual
    randomization (lights, ceiling, colors) at startup and every 20-40 s, as between recording rounds."""
    import copy

    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.managers import ObservationGroupCfg as ObsGroup
    from isaaclab.managers import ObservationTermCfg as ObsTerm

    from .camera import (
        IMAGE_STUDENT_HEIGHT,
        IMAGE_STUDENT_WIDTH,
        ramp_image_noise,
        wrist_camera_cfg,
        wrist_rgbd_image,
        wrist_rgbd_image_aug,
    )
    from .visuals import ceiling_cfg, key_light_cfg, randomize_visuals_event

    cfg.scene.wrist_cam = wrist_camera_cfg(["rgb", "distance_to_image_plane"]).replace(
        width=IMAGE_STUDENT_WIDTH, height=IMAGE_STUDENT_HEIGHT
    )
    cfg.scene.ceiling = ceiling_cfg()
    cfg.scene.key_light = key_light_cfg()
    cfg.scene.num_envs = num_envs
    cfg.scene.replicate_physics = False  # per-environment colors (see _setup_recording)
    proprio = copy.deepcopy(cfg.observations.student)
    proprio.drone_pose = None
    cfg.observations.student_proprio = proprio

    @configclass
    class ImageCfg(ObsGroup):
        image = ObsTerm(func=wrist_rgbd_image)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    cfg.observations.student_image = ImageCfg()
    cfg.observations.student_image.image = ObsTerm(func=wrist_rgbd_image_aug)
    # camera noise, raised while the training success rate holds (level 0 = clean)
    cfg.curriculum.image_noise = CurrTerm(
        func=ramp_image_noise, params={"initial": 0.0, "final": 1.0, "resets_to_full": 60000.0, "min_success": 0.8}
    )
    cfg.events.visuals_startup = EventTerm(func=randomize_visuals_event, mode="startup", params={"seed": 0})
    cfg.events.visuals = EventTerm(
        func=randomize_visuals_event, mode="interval", interval_range_s=(20.0, 40.0), is_global_time=True
    )
    # deployable slowdown: distance to the grasp point from the marker readings
    cfg.actions.arm_action.grasp_distance = "marker"


@configclass
class UR5GraspImageStudentEnvCfg(UR5GraspStudentEnvCfg):
    """Fixed base: the student that sees the wrist camera image (``student_image`` + ``student_proprio``)."""

    def __post_init__(self):
        super().__post_init__()
        _setup_image_student(self)


@configclass
class UR5GraspStewartImageStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Stewart platform: the image student (image + proprioception incl. base IMU and FK)."""

    def __post_init__(self):
        super().__post_init__()
        _setup_image_student(self)


@configclass
class UR5GraspStewartFutureEnvCfg(UR5GraspStewartEnvCfg):
    """Baseline (teacher): :class:`UR5GraspStewartEnvCfg` whose policy also knows the platform's future poses exactly
    (``mdp.stewart_future_pose``: commanded pose at 0.1 / 0.2 / 0.3 / 0.5 / 1.0 s minus the current plate pose, 30
    entries appended at the end of the policy group, scaled to about unit size)."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        self.observations.policy.base_future = ObsTerm(
            func=mdp.stewart_future_pose, params={"source": "true"}, scale=5.0
        )


@configclass
class UR5GraspStewartFutureStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Baseline (student): the Stewart marker student plus the exact future platform poses relative to its FK pose
    (a perfect predictor), distilled from the :class:`UR5GraspStewartFutureEnvCfg` teacher."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        self.observations.policy.base_future = ObsTerm(
            func=mdp.stewart_future_pose, params={"source": "true"}, scale=5.0
        )
        self.observations.student.base_future = ObsTerm(
            func=mdp.stewart_future_pose, params={"source": "fk"}, scale=5.0
        )


BASE_MOTION_PREDICTOR = Path(__file__).resolve().parents[6] / "outputs" / "base_motion" / "predictor_h60.pt"
"""Trained base-motion predictor (``scripts/train_base_motion_predictor.py``; local training output, not in git)."""


@configclass
class UR5GraspStewartPredictedFutureStudentEnvCfg(UR5GraspStewartFutureStudentEnvCfg):
    """Baseline (deployable student): :class:`UR5GraspStewartFutureStudentEnvCfg` whose future platform poses come
    from a learned predictor on the last 2 s of FK and IMU readings (``mdp.stewart_predicted_future``) instead of the
    exact command. The teacher keeps the exact future."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        self.observations.student.base_future = ObsTerm(
            func=mdp.stewart_predicted_future, params={"model_path": str(BASE_MOTION_PREDICTOR)}
        )


@configclass
class UR5GraspStewartPredictedFutureOnlyStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Baseline (deployable student): the Stewart marker student plus the learned predictor's future platform poses
    (``mdp.stewart_predicted_future``); the teacher is the plain Stewart teacher (no future input, e.g. ``try28s``)."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        self.observations.student.base_future = ObsTerm(
            func=mdp.stewart_predicted_future, params={"model_path": str(BASE_MOTION_PREDICTOR)}
        )


BASE_MOTION_ENSEMBLE = [
    str(Path(__file__).resolve().parents[6] / "outputs" / "base_motion" / "ens" / f"mix_s{k}.pt") for k in range(5)
]
"""Base-motion predictor ensemble trained on the sine motion and the Pohang00 train split
(``scripts/train_base_motion_predictor.py --data outputs/base_motion/train.pt outputs/base_motion/pohang00_train.pt
--seed k``; local training output, not in git): mean = the future tokens, spread = the intercept uncertainty."""
ATTENTION_HISTORY = 60
"""Base-motion tokens of the attention structures: the last 2 s at 30 Hz."""
ATTENTION_DRONE_TOKENS = 10
"""Marker-reading tokens: the last 10 readings (0.33 s)."""


def _setup_attention_obs(cfg, structure: str):
    """Observation groups of the attention-based students (``docs/attention_grasp_structures.md`` 12), replacing the
    flat ``student`` group (each stateful term, e.g. the marker model, must exist once: the arm action reads it).

    - ``att_arm`` (A, B): the query, the arm state (joints, gripper, TCP, last action, close command), (N, 24)
    - ``att_base`` (A): FK pose / rates and base IMU over the last 2 s, (N, 60, 18), oldest first
    - ``att_future`` (A, B): the predictor ensemble's future platform poses, (N, 30) = 5 x 6
    - ``att_drone`` (A, B): the last 10 marker readings (position, quaternion, age), (N, 10, 8)
    - ``att_catch`` (B): the intercept candidates, (N, 10 x 13)
    - ``att_grid`` (G): the dense intercept grid, a 3 x 3 x 3 lattice around each candidate, (N, 270 x 17)
    - ``bel_arm`` / ``bel_base`` / ``bel_drone`` (C): the same per step without history; ``bel_targets`` (C): the
      privileged targets of the auxiliary decoders (not an input)
    Group order matters: the FK, IMU and marker terms run before the predictor and the candidates.
    """
    import copy

    from isaaclab.managers import ObservationGroupCfg as ObsGroup
    from isaaclab.managers import ObservationTermCfg as ObsTerm

    stu = cfg.observations.student

    def group(terms: dict, history: int = 0, corrupt: bool = True) -> ObsGroup:
        g = ObsGroup()
        for name, term in terms.items():
            setattr(g, name, copy.deepcopy(term))
        g.enable_corruption = corrupt
        g.concatenate_terms = True
        if history:
            g.history_length = history
            g.flatten_history_dim = False
        return g

    arm = {k: getattr(stu, k) for k in ("arm_joint_pos", "arm_joint_vel", "gripper_pos", "tcp_pos", "actions")}
    arm["gripper_closing"] = stu.gripper_closing
    base = {"stewart_fk": stu.stewart_fk, "base_imu": stu.base_imu}
    future = {"base_future": ObsTerm(func=mdp.stewart_predicted_future, params={"model_path": BASE_MOTION_ENSEMBLE})}
    drone = {"drone_pose": stu.drone_pose}
    obs = cfg.observations
    obs.student = None
    if structure in ("A", "B", "G"):
        obs.att_arm = group(arm)
        obs.att_base = group(base, history=ATTENTION_HISTORY)
        obs.att_future = group(future)
        obs.att_drone = group(drone, history=ATTENTION_DRONE_TOKENS)
        if structure == "B":
            obs.att_catch = group({"candidates": ObsTerm(func=mdp.intercept_candidates, params={"source": "marker"})})
        if structure == "G":
            obs.att_grid = group({"grid": ObsTerm(func=mdp.intercept_grid, params={"source": "marker"})})
    elif structure == "C":
        obs.bel_arm = group(arm)
        obs.bel_base = group(base)
        obs.bel_drone = group(drone)
        obs.bel_targets = group({"targets": ObsTerm(func=mdp.belief_targets)}, corrupt=False)
    else:
        raise ValueError(f"unknown attention structure {structure}")


@configclass
class UR5GraspStewartAttnAStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Structure A student (state-query cross-attention over base-motion time tokens and marker-reading tokens)."""

    def __post_init__(self):
        super().__post_init__()
        _setup_attention_obs(self, "A")


@configclass
class UR5GraspStewartAttnBStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Structure B student (intercept-point candidates attention, plus the marker-reading tokens)."""

    def __post_init__(self):
        super().__post_init__()
        _setup_attention_obs(self, "B")


@configclass
class UR5GraspStewartAttnGStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Structure G student (B with a dense 3D grid of intercept points instead of 10 candidates, plus the
    marker-reading tokens): the attention over the grid points is a map of where the policy aims to grasp."""

    def __post_init__(self):
        super().__post_init__()
        _setup_attention_obs(self, "G")


@configclass
class UR5GraspStewartAttnIStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Structure I student (comparison study, ``docs/attention_grasp_structures.md`` 18): the wrist RGB-D image as
    patch tokens (``student_image``, (N, 4, 96, 128), the image student's camera, noise curriculum and visual
    randomization) plus the base-motion tokens of A (``att_base``, ``att_future``); the arm state is the query. No
    marker input: ``att_drone`` stays only for the deployable slowdown of the arm action."""

    def __post_init__(self):
        super().__post_init__()
        _setup_image_student(self, num_envs=256)
        _setup_attention_obs(self, "A")
        self.observations.student_proprio = None


ATTENTION_ARM_HISTORY = 30
"""Arm time tokens of the attention teacher (structure T): the last 1 s of actions and TCP positions at 30 Hz."""


@configclass
class UR5GraspStewartAttnTeacherEnvCfg(UR5GraspStewartEnvCfg):
    """Structure T, the attention teacher (``docs/attention_grasp_structures.md`` 19): :class:`UR5GraspStewartEnvCfg`
    (the MLP teacher ``try28s``'s environment, privileged ``policy`` and ``critic`` groups) plus its token groups:

    - ``tea_base``: platform FK pose / rates and base IMU over the last 2 s, (N, 60, 18), oldest first
    - ``tea_future``: the exact future platform poses relative to now (``stewart_future_pose``, ``source="true"``),
      (N, 30) = 5 x 6
    - ``tea_arm``: last actions and TCP positions over the last 1 s, (N, 30, 10): the arm's side of the base-arm link
    - ``tea_grid``: the dense intercept grid from the true drone state and the exact future (``intercept_grid``,
      ``source="true"``), (N, 270 x 17)
    """

    def __post_init__(self):
        super().__post_init__()
        import copy

        from isaaclab.managers import ObservationGroupCfg as ObsGroup
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        from drone_grasp_rl.assets.bases import STEWART_LEG_JOINTS

        pol = self.observations.policy

        def group(terms: dict, history: int = 0) -> ObsGroup:
            g = ObsGroup()
            for name, term in terms.items():
                setattr(g, name, copy.deepcopy(term))
            g.enable_corruption = False
            g.concatenate_terms = True
            if history:
                g.history_length = history
                g.flatten_history_dim = False
            return g

        fk = ObsTerm(func=mdp.stewart_fk_state, params={"leg_joint_names": STEWART_LEG_JOINTS}, scale=5.0)
        obs = self.observations
        obs.tea_base = group({"stewart_fk": fk, "base_imu": pol.base_imu}, history=ATTENTION_HISTORY)
        obs.tea_future = group(
            {"base_future": ObsTerm(func=mdp.stewart_future_pose, params={"source": "true"}, scale=5.0)}
        )
        obs.tea_arm = group({"actions": pol.actions, "tcp_pos": pol.tcp_pos}, history=ATTENTION_ARM_HISTORY)
        obs.tea_grid = group({"grid": ObsTerm(func=mdp.intercept_grid, params={"source": "true"})})


@configclass
class UR5GraspStewartAttnCStudentEnvCfg(UR5GraspStewartStudentEnvCfg):
    """Structure C student (GRU belief encoder with a gate and auxiliary decoders)."""

    def __post_init__(self):
        super().__post_init__()
        _setup_attention_obs(self, "C")
