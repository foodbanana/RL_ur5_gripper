# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 students (Step 2a, gate 2): online DAgger distillation from a v2 teacher (the student acts, the teacher labels
every visited state, used data is dropped; design: v1 = RSL-RL, 24 steps, 2 epochs, Huber). Start with
``--checkpoint <teacher model_*.pt>`` (a PPO checkpoint: only the teacher is loaded).

Every candidate gets the same image stem (3 strided convolutions, 8 x 8 pixel patches, 16 x 12 grid), the same query
input (the ``student`` group), the same MLP head and budget (design: "모든 후보에서 CNN, query 입력, 이력 요약, 출력
크기, 학습 예산을 똑같이"):

- :class:`StudentCnnRunnerCfg`, candidate 7 (CNN + MLP): the stem, global average pooling, concatenated with the
  normalized query input.
- :class:`StudentAttnRunnerCfg`, candidate 1 (state-image cross attention): the stem's 192 patch tokens with their
  image position (u, v) and mean depth are keys and values, the projected query input is the query (8 heads, width
  64), the head gets [query input, attention output] (``drone_grasp_rl.rl.models.TokenAttentionModel``).
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
)

from .rsl_rl_ppo_cfg import TeacherPPORunnerCfg

IMAGE_HW = (96, 128)
PATCH = 8
D_MODEL = 64


@configclass
class TokenAttentionModelCfg(RslRlMLPModelCfg):
    """``drone_grasp_rl.rl.models.TokenAttentionModel`` arguments."""

    class_name: str = "drone_grasp_rl.rl.models:TokenAttentionModel"
    query_groups: list[str] = ["student"]
    token_groups: dict = {}
    attention_blocks: list[list[str]] = []
    d_model: int = D_MODEL
    num_heads: int = 8


def _teacher() -> RslRlMLPModelCfg:
    t = TeacherPPORunnerCfg().actor
    return RslRlMLPModelCfg(
        hidden_dims=list(t.hidden_dims),
        activation=t.activation,
        obs_normalization=t.obs_normalization,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
    )


@configclass
class StudentCnnRunnerCfg(RslRlDistillationRunnerCfg):
    """Candidate 7: CNN + MLP."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "drone_grasp_v2_student"
    obs_groups = {"student": ["student", "student_image"], "teacher": ["policy"]}
    student = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[32, 64, D_MODEL - 3],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            padding="zeros",
            activation="elu",
            global_pool="avg",
        ),
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.05),
    )
    teacher = _teacher()
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        loss_type="huber",
    )


@configclass
class StudentAttnRunnerCfg(StudentCnnRunnerCfg):
    """Candidate 1: state-image cross attention."""

    student = TokenAttentionModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.05),
        query_groups=["student"],
        token_groups={
            "student_image": {
                "tokens": (IMAGE_HW[0] // PATCH) * (IMAGE_HW[1] // PATCH),
                "features": 4,
                "encoder": "patch",
                "image_size": list(IMAGE_HW),
                "patch": PATCH,
            }
        },
        attention_blocks=[["student_image"]],
    )
