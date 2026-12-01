# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runner configurations of the attention-based students (``docs/attention_grasp_structures.md``): structures A and B
(:class:`drone_grasp_rl.rl.models.TokenAttentionModel`) and C (:class:`drone_grasp_rl.rl.models.BeliefModel` with
:class:`drone_grasp_rl.rl.algorithms.BeliefDistillation`). Stage 0: distillation from the MLP teacher (``--checkpoint``
<PPO teacher>, e.g. ``try28s``); stage 2 (A, B): PPO fine-tuning of the distilled student (``*PPORunnerCfg``)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlMLPModelCfg

from drone_grasp_rl.tasks.grasp.mdp.base_motion import FUTURE_HORIZONS
from drone_grasp_rl.tasks.grasp.mdp.intercept import (
    CANDIDATE_FEATURES,
    CANDIDATE_TIMES,
    GRID_FEATURES,
    GRID_SIZE,
)

from ..env_cfg import ATTENTION_DRONE_TOKENS, ATTENTION_HISTORY
from .rsl_rl_distillation_cfg import DistillationRunnerCfg
from .rsl_rl_ppo_cfg import PPORunnerCfg

STEP = 1.0 / 30.0
"""Policy step [s] (the token time coordinates)."""


def _past(n: int) -> list[float]:
    """Time coordinates of an n-step history, oldest first: -(n - 1) * STEP ... 0."""
    return [round(-(n - 1 - i) * STEP, 4) for i in range(n)]


TOKENS_A = {
    "att_base": {"tokens": ATTENTION_HISTORY, "features": 18, "encoder": "conv", "kernel": 5, "tau": _past(60)},
    "att_future": {"tokens": len(FUTURE_HORIZONS), "features": 6, "encoder": "linear", "tau": list(FUTURE_HORIZONS)},
    "att_drone": {"tokens": ATTENTION_DRONE_TOKENS, "features": 8, "encoder": "linear", "tau": _past(10)},
}
TOKENS_B = {
    "att_catch": {
        "tokens": len(CANDIDATE_TIMES),
        "features": CANDIDATE_FEATURES,
        "encoder": "conv",
        "kernel": 3,
        "tau": list(CANDIDATE_TIMES),
    },
    "att_drone": TOKENS_A["att_drone"],
}
_GRID_POINTS = GRID_SIZE[0] * GRID_SIZE[1] * GRID_SIZE[2]
TOKENS_G = {
    # per-point encoder (the grid points' features are already geometric; the lattice is small), tau per point
    "att_grid": {
        "tokens": len(CANDIDATE_TIMES) * _GRID_POINTS,
        "features": GRID_FEATURES,
        "encoder": "linear",
        "tau": [t for t in CANDIDATE_TIMES for _ in range(_GRID_POINTS)],
    },
    "att_drone": TOKENS_A["att_drone"],
}


@configclass
class TokenAttentionModelCfg(RslRlMLPModelCfg):
    """:class:`drone_grasp_rl.rl.models.TokenAttentionModel` (structures A, B)."""

    class_name: str = "drone_grasp_rl.rl.models:TokenAttentionModel"
    hidden_dims: list[int] = [256, 128, 64]
    activation: str = "elu"
    obs_normalization: bool = True
    query_groups: list[str] = ["att_arm"]
    token_groups: dict = {}
    attention_blocks: list[list[str]] = []
    d_model: int = 64
    num_heads: int = 16


@configclass
class BeliefModelCfg(RslRlMLPModelCfg):
    """:class:`drone_grasp_rl.rl.models.BeliefModel` (structure C)."""

    class_name: str = "drone_grasp_rl.rl.models:BeliefModel"
    hidden_dims: list[int] = [256, 128, 64]
    activation: str = "elu"
    obs_normalization: bool = True
    arm_group: str = "bel_arm"
    base_group: str = "bel_base"
    drone_group: str = "bel_drone"
    rnn_hidden_dim: int = 256
    embed_dim: int = 64
    aux_drone_dim: int = 6
    aux_future_dim: int = 30


@configclass
class BeliefDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    """:class:`drone_grasp_rl.rl.algorithms.BeliefDistillation`: behavior cloning + auxiliary losses."""

    class_name: str = "drone_grasp_rl.rl.algorithms:BeliefDistillation"
    aux_group: str = "bel_targets"
    aux_drone_weight: float = 1.0
    aux_future_weight: float = 1.0
    aux_drone_dim: int = 6


_STUDENT_DIST = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.05)


@configclass
class AttnADistillationRunnerCfg(DistillationRunnerCfg):
    """Structure A: teacher (``policy``) -> state-query cross-attention student."""

    experiment_name = "drone_grasp_ur5_attention"
    obs_groups = {"student": ["att_arm", "att_base", "att_future", "att_drone"], "teacher": ["policy"]}
    student = TokenAttentionModelCfg(
        token_groups=TOKENS_A,
        attention_blocks=[["att_base", "att_future"], ["att_drone"]],
        distribution_cfg=_STUDENT_DIST,
    )


@configclass
class AttnBDistillationRunnerCfg(DistillationRunnerCfg):
    """Structure B: teacher (``policy``) -> intercept-candidate attention student (+ marker-reading tokens)."""

    experiment_name = "drone_grasp_ur5_attention"
    obs_groups = {"student": ["att_arm", "att_catch", "att_drone"], "teacher": ["policy"]}
    student = TokenAttentionModelCfg(
        token_groups=TOKENS_B,
        attention_blocks=[["att_catch"], ["att_drone"]],
        distribution_cfg=_STUDENT_DIST,
    )


@configclass
class AttnGDistillationRunnerCfg(DistillationRunnerCfg):
    """Structure G: teacher (``policy``) -> dense intercept-grid attention student (+ marker-reading tokens)."""

    experiment_name = "drone_grasp_ur5_attention"
    obs_groups = {"student": ["att_arm", "att_grid", "att_drone"], "teacher": ["policy"]}
    student = TokenAttentionModelCfg(
        token_groups=TOKENS_G,
        attention_blocks=[["att_grid"], ["att_drone"]],
        distribution_cfg=_STUDENT_DIST,
    )


@configclass
class AttnCDistillationRunnerCfg(DistillationRunnerCfg):
    """Structure C: teacher (``policy``) -> GRU belief student with auxiliary decoders (truncated BPTT over 6
    steps, loss averaged over the window). With BPTT the student takes ``2 * 24 / gradient_length`` gradient steps
    per learning epoch instead of 48 (A, B: ``gradient_length`` 1), so a higher rate and more epochs."""

    experiment_name = "drone_grasp_ur5_attention"
    obs_groups = {"student": ["bel_arm", "bel_base", "bel_drone"], "teacher": ["policy"]}
    student = BeliefModelCfg(distribution_cfg=_STUDENT_DIST)
    algorithm = BeliefDistillationAlgorithmCfg(
        num_learning_epochs=4,
        learning_rate=5.0e-4,
        gradient_length=6,
        max_grad_norm=1.0,
        loss_type="huber",
    )


@configclass
class AttnAPPORunnerCfg(PPORunnerCfg):
    """Structure A, stage 2: PPO fine-tuning of the attention actor (deployable groups), privileged MLP critic."""

    experiment_name = "drone_grasp_ur5_attention"
    obs_groups = {"actor": ["att_arm", "att_base", "att_future", "att_drone"], "critic": ["policy", "critic"]}
    actor = TokenAttentionModelCfg(
        token_groups=TOKENS_A,
        attention_blocks=[["att_base", "att_future"], ["att_drone"]],
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.0005
        self.algorithm.learning_rate = 3.0e-5


@configclass
class AttnBPPORunnerCfg(AttnAPPORunnerCfg):
    """Structure B, stage 2."""

    obs_groups = {"actor": ["att_arm", "att_catch", "att_drone"], "critic": ["policy", "critic"]}
    actor = TokenAttentionModelCfg(
        token_groups=TOKENS_B,
        attention_blocks=[["att_catch"], ["att_drone"]],
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )


@configclass
class AttnGPPORunnerCfg(AttnAPPORunnerCfg):
    """Structure G, stage 2."""

    obs_groups = {"actor": ["att_arm", "att_grid", "att_drone"], "critic": ["policy", "critic"]}
    actor = TokenAttentionModelCfg(
        token_groups=TOKENS_G,
        attention_blocks=[["att_grid"], ["att_drone"]],
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
