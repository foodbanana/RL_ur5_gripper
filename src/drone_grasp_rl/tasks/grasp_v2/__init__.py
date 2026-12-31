# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 drone grasp task: RB10-1300E on the v2 Stewart platform grasps a hovering SPRY+ from below."""

import gymnasium as gym

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-TrueObs",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2TrueObsEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-NoFuture",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2NoFutureEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-NoFuture",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabNoFutureEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawNoFutureEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Oracle",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawOracleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture-BaseHist",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawNoFutureBaseHistEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-25Hz",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYaw25HzEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPO25HzRunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2YawResidualMpcEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2YawResidualMpcA9RuleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule-RV",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2YawResidualMpcA9RuleRvEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2YawResidualMpcA9EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Hist",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawHistEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoVel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawNoVelEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Cam",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawCamEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentEnvCfg",
        # candidate 7 (CNN + MLP); --agent rsl_rl_attn_cfg_entry_point for candidate 1 (cross attention)
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnRunnerCfg",
        "rsl_rl_attn_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentAttnRunnerCfg",
        "rsl_rl_attn_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentAttnMRunnerCfg",
        "rsl_rl_frames_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentFrameAttnRunnerCfg",
        "rsl_rl_cnn_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnGruRunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentNoMarker",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentNoMarkerEnvCfg",
        # no marker estimate (v2_plan Step 2a option (c)): the drone only in the image; no M candidates
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnRunnerCfg",
        "rsl_rl_attn_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentAttnRunnerCfg",
        "rsl_rl_frames_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentFrameAttnRunnerCfg",
        "rsl_rl_cnn_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnGruRunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Still",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentFutureEnvCfg",
        # candidate 3 (trajectory cross attention); --agent rsl_rl_concat_cfg_entry_point for candidate 2,
        # rsl_rl_gru_cfg_entry_point for candidate 2-R
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentTrajAttnRunnerCfg",
        "rsl_rl_concat_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentConcatFutureRunnerCfg",
        "rsl_rl_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureRunnerCfg",
        "rsl_rl_gru_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureMRunnerCfg",
        "rsl_rl_gru_m_noimg_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruMNoImageRunnerCfg",
        "rsl_rl_gru_m_fixq_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruMFixedQueryRunnerCfg",
        "rsl_rl_gru_m_aux_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureMAuxRunnerCfg",
        "rsl_rl_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentTrajAttnMRunnerCfg",
    },
)

# the same students distilled from the teacher without the predictor slot (v2_plan gate 1 choice)
gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentNoFutTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnRunnerCfg",
        "rsl_rl_attn_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentAttnRunnerCfg",
        "rsl_rl_attn_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentAttnMRunnerCfg",
        "rsl_rl_frames_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentFrameAttnRunnerCfg",
        "rsl_rl_cnn_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnGruRunnerCfg",
        "rsl_rl_ft_cfg_entry_point": f"{__name__}.agents.rsl_rl_finetune_cfg:FinetuneCnnRunnerCfg",
        "rsl_rl_ft_attn_cfg_entry_point": f"{__name__}.agents.rsl_rl_finetune_cfg:FinetuneAttnRunnerCfg",
        "rsl_rl_ft_attn_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_finetune_cfg:FinetuneAttnMRunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentNoMarker-NoFutTeacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentNoMarkerNoFutTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnRunnerCfg",
        "rsl_rl_attn_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentAttnRunnerCfg",
        "rsl_rl_frames_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentFrameAttnRunnerCfg",
        "rsl_rl_cnn_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnGruRunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentFutureNoFutTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentTrajAttnRunnerCfg",
        "rsl_rl_concat_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentConcatFutureRunnerCfg",
        "rsl_rl_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureRunnerCfg",
        "rsl_rl_gru_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureMRunnerCfg",
        "rsl_rl_gru_m_noimg_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruMNoImageRunnerCfg",
        "rsl_rl_gru_m_fixq_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruMFixedQueryRunnerCfg",
        "rsl_rl_gru_m_aux_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureMAuxRunnerCfg",
        "rsl_rl_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentTrajAttnMRunnerCfg",
        "rsl_rl_ft_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_finetune_cfg:FinetuneTrajAttnMRunnerCfg",
    },
)

# realistic view (user 2026-12-28): the same student task with the ArUco sticker rendered on the drone
gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentFutureNoFutTeacherArucoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentTrajAttnRunnerCfg",
        "rsl_rl_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureRunnerCfg",
        "rsl_rl_gru_m_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruFutureMRunnerCfg",
        "rsl_rl_gru_m_noimg_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruMNoImageRunnerCfg",
        "rsl_rl_gru_m_fixq_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentGruMFixedQueryRunnerCfg",
    },
)

# the realistic-view (ii) recipe on candidates 7, 7-R and 9 (sticker rendered, no predictor slot)
gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawStudentNoFutTeacherArucoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnRunnerCfg",
        "rsl_rl_attn_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentAttnRunnerCfg",
        "rsl_rl_frames_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentFrameAttnRunnerCfg",
        "rsl_rl_cnn_gru_cfg_entry_point": f"{__name__}.agents.rsl_rl_student_cfg:StudentCnnGruRunnerCfg",
    },
)

# actor-input control pilots (v2_plan Step 1): real slot in the actor only, and shuffled / noise controls
for _name, _cfg in (
    ("NoFuture-Slot", "GraspV2StabYawNoFutureSlotEnvCfg"),
    ("NoFuture-SlotShuffle", "GraspV2StabYawNoFutureSlotShuffleEnvCfg"),
    ("NoFuture-SlotNoise", "GraspV2StabYawNoFutureSlotNoiseEnvCfg"),
    ("NoFuture-BaseHistShuffle", "GraspV2StabYawNoFutureBaseHistShuffleEnvCfg"),
    ("NoFuture-BaseHistNoise", "GraspV2StabYawNoFutureBaseHistNoiseEnvCfg"),
):
    gym.register(
        id=f"DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-{_name}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherPPORunnerCfg",
        },
    )

gym.register(
    id="DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture-HistCnn",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GraspV2StabYawNoFutureHistCnnEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:TeacherHistCnnPPORunnerCfg",
    },
)
