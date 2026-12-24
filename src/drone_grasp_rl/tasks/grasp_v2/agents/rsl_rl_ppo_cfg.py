# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class TeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """v2 teacher, first version: the v1 teacher's PPO values (try28s) with an asymmetric critic (design tex,
    teacher plan "7. 학습 방법"); tuned with the first runs."""

    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "drone_grasp_v2_rb10"
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        # 0.5 as v1; the gripper close threshold (-1.16) is set for this std
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        # 0.995: the success comes about 3.7 s (111 steps) after the close decision; 0.995^111 = 0.57 (0.99: 0.33)
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TeacherPPO25HzRunnerCfg(TeacherPPORunnerCfg):
    """:class:`TeacherPPORunnerCfg` for the 25 Hz task: the discount keeps its horizon in seconds."""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = 0.995 ** (30.0 / 25.0)
