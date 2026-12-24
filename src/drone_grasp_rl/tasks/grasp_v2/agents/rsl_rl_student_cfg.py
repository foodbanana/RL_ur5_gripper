# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""v2 students (Step 2a, gate 2): online DAgger distillation from a v2 teacher (the student acts, the teacher labels
every visited state, used data is dropped; design: v1 = RSL-RL, 24 steps, 2 epochs, Huber). Start with
``--checkpoint <teacher model_*.pt>`` (a PPO checkpoint: only the teacher is loaded).

All candidates are :class:`drone_grasp_rl.rl.student_models.StudentModel` with the same image stem (3 strided
convolutions, 8 x 8 pixel patches of the 128 x 96 image, 192 tokens with their image position (u, v) and mean
depth), the same query input (the ``student`` group plus the history summary, a 1D CNN over the last 0.5 s of
``student_history``), the same MLP head and budget (design: "모든 후보에서 CNN, query 입력, 이력 요약, 출력 크기,
학습 예산을 똑같이"):

- :class:`StudentCnnRunnerCfg`, candidate 7 (CNN + MLP): the image tokens' mean through a linear layer, no query.
- :class:`StudentAttnRunnerCfg`, candidate 1 (state-image cross attention): the query attends to the image tokens
  (8 heads, width 64); the head gets [query input, attention output].

With the predicted future (task ``-Stab-Yaw-StudentF``; the predicted base pose and the held flag are in the query
input, e(tau) for 16 times is the ``student_future`` group):

- :class:`StudentConcatFutureRunnerCfg`, candidate 2: candidate 1 with e(tau) appended to the query input.
- :class:`StudentGruFutureRunnerCfg`, candidate 2-R: candidate 1 with a GRU over [query input, e(tau)] whose state
  joins the query input (Ma et al. 2022).
- :class:`StudentTrajAttnRunnerCfg`, candidate 3: candidate 1 plus a second block where the query attends to the 16
  trajectory tokens [e(tau_j) encoded by a length-preserving 1D convolution; tau_j].
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg

from .rsl_rl_ppo_cfg import TeacherPPORunnerCfg

IMAGE_HW = (96, 128)
PATCH = 8
D_MODEL = 64
FUTURE_TAUS = [round(0.1 * k, 6) for k in range(16)]

IMAGE_TOKENS = {
    "student_image": {
        "tokens": (IMAGE_HW[0] // PATCH) * (IMAGE_HW[1] // PATCH),
        "features": 4,
        "encoder": "patch",
        "image_size": list(IMAGE_HW),
        "patch": PATCH,
    }
}
FUTURE_TOKENS = {"student_future": {"tokens": 16, "features": 3, "encoder": "conv", "kernel": 3, "tau": FUTURE_TAUS}}


@configclass
class StudentModelCfg(RslRlMLPModelCfg):
    """``drone_grasp_rl.rl.student_models.StudentModel`` arguments (the shared parts set here)."""

    class_name: str = "drone_grasp_rl.rl.student_models:StudentModel"
    hidden_dims: list[int] = [256, 128, 64]
    activation: str = "elu"
    obs_normalization: bool = True
    distribution_cfg: RslRlMLPModelCfg.DistributionCfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.05)
    query_groups: list[str] = ["student"]
    token_groups: dict = IMAGE_TOKENS
    attention_blocks: list[list[str]] = [["student_image"]]
    block_modes: list[str] = ["attn"]
    d_model: int = D_MODEL
    num_heads: int = 8
    history_group: str = "student_history"
    history_dim: int = 64
    gru_groups: list[str] = []
    gru_hidden: int = 64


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
    """Candidate 7: CNN + MLP (the image tokens pooled without a query)."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "drone_grasp_v2_student"
    obs_groups = {"student": ["student", "student_history", "student_image"], "teacher": ["policy"]}
    student = StudentModelCfg(block_modes=["pool"])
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

    student = StudentModelCfg()


_FUTURE_GROUPS = {"student": ["student", "student_history", "student_future", "student_image"], "teacher": ["policy"]}


@configclass
class StudentConcatFutureRunnerCfg(StudentCnnRunnerCfg):
    """Candidate 2: candidate 1 + e(tau) appended to the query input."""

    obs_groups = _FUTURE_GROUPS
    student = StudentModelCfg(query_groups=["student", "student_future"])


@configclass
class StudentGruFutureRunnerCfg(StudentCnnRunnerCfg):
    """Candidate 2-R: candidate 1 + a GRU over [query input, e(tau)] (its state joins the query input).
    ``gradient_length`` 8: the GRU is trained through 8 steps (the RSL-RL distillation update steps through the
    rollout in time order)."""

    obs_groups = _FUTURE_GROUPS
    student = StudentModelCfg(gru_groups=["student_future"])

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gradient_length = 8


@configclass
class StudentTrajAttnRunnerCfg(StudentCnnRunnerCfg):
    """Candidate 3: candidate 1 + state-trajectory cross attention over the e(tau) tokens."""

    obs_groups = _FUTURE_GROUPS
    student = StudentModelCfg(
        token_groups={**IMAGE_TOKENS, **FUTURE_TOKENS},
        attention_blocks=[["student_image"], ["student_future"]],
        block_modes=["attn", "attn"],
    )
