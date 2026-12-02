# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR5 + RH-P12-RN(A) drone grasp environment."""

import gymnasium as gym

from . import agents

gym.register(
    id="DroneGraspRl-Grasp-UR5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Record",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspRecordEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_student_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Husky",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspHuskyEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-Record",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartRecordEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Husky-Record",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspHuskyRecordEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_student_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Husky-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspHuskyStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_student_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-ImageStudent",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspImageStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:ImageDistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:ImageDistillationRunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-ImageStudent",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartImageStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:ImageDistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:ImageDistillationRunnerCfg",
        "rsl_rl_student_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ImageStudentPPORunnerCfg",
    },
)

gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-Future",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartFutureEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-Future-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartFutureStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_student_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentPPORunnerCfg",
    },
)
gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-PredFuture-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartPredictedFutureStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_student_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentPPORunnerCfg",
    },
)
gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-PredFutureOnly-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartPredictedFutureOnlyStudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
        "rsl_rl_student_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentPPORunnerCfg",
    },
)
for _s in ("A", "B", "C", "G", "I"):
    _kwargs = {
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartAttn{_s}StudentEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_attention_cfg:Attn{_s}DistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_attention_cfg:Attn{_s}DistillationRunnerCfg",
    }
    if _s not in ("C", "I"):  # stage 2 PPO (C: recurrent, I: rendering; distillation only for now)
        _kwargs["rsl_rl_attention_ppo_cfg_entry_point"] = f"{agents.__name__}.rsl_rl_attention_cfg:Attn{_s}PPORunnerCfg"
    gym.register(
        id=f"DroneGraspRl-Grasp-UR5-Stewart-Attn{_s}-Student",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=_kwargs,
    )
gym.register(
    id="DroneGraspRl-Grasp-UR5-Stewart-AttnTeacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:UR5GraspStewartAttnTeacherEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_attention_cfg:AttnTDistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_attention_cfg:AttnTDistillationRunnerCfg",
        "rsl_rl_attention_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_attention_cfg:AttnTPPORunnerCfg",
    },
)
