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

- :class:`StudentFrameAttnRunnerCfg`, candidate 9 (DQ-Net style): per frame the pooled image vector plus a state
  token, self-attention over the last 8 frames, their mean (``rl.student_models.FrameAttentionModel``).
- :class:`StudentCnnGruRunnerCfg`, candidate 7-R (DextrAH-G style): candidate 7's pooled image vector concatenated
  with the query input, a GRU over that, the head on [query input, GRU state] (``rl.student_models.CnnGruModel``).

+M (design candidate 10, 10-SQ): one more block where the query attends to the 9 grasp-candidate tokens
(``student_memory``, ``mdp.memory``): :class:`StudentAttnMRunnerCfg` (1+M), :class:`StudentGruFutureMRunnerCfg`
(2-R+M, Ours-C), :class:`StudentTrajAttnMRunnerCfg` (3+M, Ours-A).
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
MEMORY_TOKENS = {
    # tau: the candidate index scaled to [0, 1] (an identity, the tokens have no time)
    "student_memory": {"tokens": 9, "features": 7, "encoder": "linear", "tau": [round(i / 8, 6) for i in range(9)]}
}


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
    aux_block: int | None = None
    aux_dim: int = 3
    fixed_query: bool = False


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


def _recurrent(cfg: StudentCnnRunnerCfg) -> None:
    """Train a recurrent student through 8 steps (``gradient_length``: the RSL-RL distillation update steps through the
    rollout in time order and takes one optimizer step per 8 steps, 6 instead of 48 per iteration). To keep the
    learning speed of the others (updates x learning rate 12 x 3e-4 against 48 x 1e-4): 4 epochs, learning rate 3e-4.
    Desktop pilot (2-R+M, 256 envs, 150 iterations): behavior loss 0.0088 with the shared settings, 0.0036 with these,
    against 0.0023 for 3+M at 100 iterations; 9 % slower."""
    cfg.algorithm.gradient_length = 8
    cfg.algorithm.num_learning_epochs = 4
    cfg.algorithm.learning_rate = 3.0e-4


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
    """Candidate 2-R: candidate 1 + a GRU over [query input, e(tau)] (its state joins the query input), trained through
    8 steps (:func:`_recurrent`)."""

    obs_groups = _FUTURE_GROUPS
    student = StudentModelCfg(gru_groups=["student_future"])

    def __post_init__(self):
        super().__post_init__()
        _recurrent(self)


@configclass
class StudentTrajAttnRunnerCfg(StudentCnnRunnerCfg):
    """Candidate 3: candidate 1 + state-trajectory cross attention over the e(tau) tokens."""

    obs_groups = _FUTURE_GROUPS
    student = StudentModelCfg(
        token_groups={**IMAGE_TOKENS, **FUTURE_TOKENS},
        attention_blocks=[["student_image"], ["student_future"]],
        block_modes=["attn", "attn"],
    )


def _with_memory(cfg: StudentCnnRunnerCfg) -> None:
    """Add M: the ``student_memory`` group and an attention block over its tokens."""
    cfg.obs_groups = {**cfg.obs_groups, "student": cfg.obs_groups["student"] + ["student_memory"]}
    cfg.student.token_groups = {**cfg.student.token_groups, **MEMORY_TOKENS}
    cfg.student.attention_blocks = cfg.student.attention_blocks + [["student_memory"]]
    cfg.student.block_modes = cfg.student.block_modes + ["attn"]


@configclass
class StudentAttnMRunnerCfg(StudentAttnRunnerCfg):
    """Candidate 1 + M."""

    def __post_init__(self):
        super().__post_init__()
        _with_memory(self)


@configclass
class StudentGruFutureMRunnerCfg(StudentGruFutureRunnerCfg):
    """Candidate 2-R + M (Ours-C)."""

    def __post_init__(self):
        super().__post_init__()
        _with_memory(self)


@configclass
class StudentGruMNoImageRunnerCfg(StudentGruFutureMRunnerCfg):
    """Ablation "- image" (design candidate 8 + M): Ours-C without the image block; the drone is known from the marker
    estimate only (the camera still renders in the task, the student does not read it)."""

    def __post_init__(self):
        super().__post_init__()
        student = [g for g in self.obs_groups["student"] if g != "student_image"]
        self.obs_groups = {**self.obs_groups, "student": student}
        keep = [i for i, b in enumerate(self.student.attention_blocks) if b != ["student_image"]]
        self.student.token_groups = {k: v for k, v in self.student.token_groups.items() if k != "student_image"}
        self.student.attention_blocks = [self.student.attention_blocks[i] for i in keep]
        self.student.block_modes = [self.student.block_modes[i] for i in keep]


@configclass
class StudentGruMFixedQueryRunnerCfg(StudentGruFutureMRunnerCfg):
    """Ablation "- state conditioning" (design candidate 6 form): Ours-C with one learned constant query q* for the
    image and candidate blocks instead of the state query; the state, history summary and GRU state still go to the
    head."""

    def __post_init__(self):
        super().__post_init__()
        self.student.fixed_query = True


@configclass
class StudentTrajAttnMRunnerCfg(StudentTrajAttnRunnerCfg):
    """Candidate 3 + M (Ours-A)."""

    def __post_init__(self):
        super().__post_init__()
        _with_memory(self)


@configclass
class AuxDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    """:class:`drone_grasp_rl.rl.algorithms.AuxDistillation`: behavior cloning + the image auxiliary loss."""

    class_name: str = "drone_grasp_rl.rl.algorithms:AuxDistillation"
    aux_group: str = "student_aux"
    aux_weight: float = 0.1
    aux_scale: float = 0.1
    aux_dim: int = 3


def _with_image_aux(cfg: StudentCnnRunnerCfg, weight: float = 0.1) -> None:
    """Image auxiliary loss (design countermeasure to shortcut learning; DextrAH-G predicts the object position with
    weight 0.1): a decoder on the image block's tokens predicts the drone center in the camera frame (target group
    ``student_aux``, scaled by 0.1 m, only where the drone is in the image). The other algorithm settings stay."""
    a = cfg.algorithm
    cfg.algorithm = AuxDistillationAlgorithmCfg(
        num_learning_epochs=a.num_learning_epochs,
        learning_rate=a.learning_rate,
        gradient_length=a.gradient_length,
        max_grad_norm=a.max_grad_norm,
        optimizer=a.optimizer,
        loss_type=a.loss_type,
        aux_weight=weight,
    )
    cfg.student.aux_block = [b for b in cfg.student.attention_blocks].index(["student_image"])
    cfg.student.aux_dim = 3


@configclass
class StudentGruFutureMAuxRunnerCfg(StudentGruFutureMRunnerCfg):
    """Ours-C (2-R + M) with the image auxiliary loss (:func:`_with_image_aux`)."""

    def __post_init__(self):
        super().__post_init__()
        _with_image_aux(self)


@configclass
class FrameModelCfg(StudentModelCfg):
    """``drone_grasp_rl.rl.student_models.FrameAttentionModel`` arguments."""

    class_name: str = "drone_grasp_rl.rl.student_models:FrameAttentionModel"
    block_modes: list[str] = ["pool"]
    frames: int = 8
    frame_heads: int = 4


@configclass
class StudentFrameAttnRunnerCfg(StudentCnnRunnerCfg):
    """Candidate 9: DQ-Net-style frame vectors with temporal self-attention over the last 8 frames; trained through 8
    steps as the 2-R GRU (:func:`_recurrent`)."""

    student = FrameModelCfg()

    def __post_init__(self):
        super().__post_init__()
        _recurrent(self)


@configclass
class CnnGruModelCfg(StudentModelCfg):
    """``drone_grasp_rl.rl.student_models.CnnGruModel`` arguments."""

    class_name: str = "drone_grasp_rl.rl.student_models:CnnGruModel"
    block_modes: list[str] = ["pool"]
    rnn_hidden: int = 64


@configclass
class StudentCnnGruRunnerCfg(StudentCnnRunnerCfg):
    """Candidate 7-R: DextrAH-G-style CNN + GRU (candidate 7 with the GRU over [query input, image vector]); trained
    through 8 steps as the 2-R GRU (:func:`_recurrent`)."""

    student = CnnGruModelCfg()

    def __post_init__(self):
        super().__post_init__()
        _recurrent(self)
