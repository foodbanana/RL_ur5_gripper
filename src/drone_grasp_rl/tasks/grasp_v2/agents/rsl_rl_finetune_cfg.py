"""PPO fine-tuning runners for the v2 students (design Step 3; v2_plan "Step 2b 전 결정").

Each runner takes a student's model as the PPO actor (same groups as its distillation) and the teacher's critic
(``policy`` + ``critic``), with :class:`drone_grasp_rl.rl.finetune.FinetunePPO`. Start from the distillation
checkpoint with ``agent.algorithm.teacher_checkpoint=<teacher model.pt>`` (or from a checkpoint of
``scripts/make_finetune_checkpoint.py``).
Recurrent students (2-R, 9) are not supported yet (the student model has no padded-batch path).
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .rsl_rl_ppo_cfg import TeacherPPORunnerCfg
from .rsl_rl_student_cfg import (
    StudentAttnMRunnerCfg,
    StudentAttnRunnerCfg,
    StudentCnnRunnerCfg,
    StudentTrajAttnMRunnerCfg,
)


@configclass
class FinetunePpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "drone_grasp_rl.rl.finetune:FinetunePPO"
    actor_freeze_updates: int = 20
    """Updates (iterations) with the actor fixed while the critic adapts to the student."""
    teacher_checkpoint: str | None = None
    """The teacher's PPO checkpoint (critic and action std) when starting from a distillation checkpoint."""


def _finetune_cfg(student_runner) -> dict:
    st = student_runner()
    t = TeacherPPORunnerCfg()
    return dict(
        obs_groups={"actor": list(st.obs_groups["student"]), "critic": ["policy", "critic"]},
        actor=st.student,
        critic=t.critic,
    )


def _algorithm() -> FinetunePpoAlgorithmCfg:
    t = TeacherPPORunnerCfg().algorithm
    return FinetunePpoAlgorithmCfg(
        value_loss_coef=t.value_loss_coef,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # keep the exploration of the start (the teacher's final std); no push to widen it
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        # small first steps: the start is already a good policy. The adaptive schedule then follows the teacher's KL
        # target (desktop pilot with 0.005: the rate fell to the 1e-5 floor within 50 iterations, no collapse, +1.6
        # points seen at 32 episodes per cell)
        learning_rate=3.0e-5,
        schedule="adaptive",
        gamma=t.gamma,
        lam=t.lam,
        desired_kl=t.desired_kl,
        max_grad_norm=1.0,
        actor_freeze_updates=20,
    )


@configclass
class FinetuneBaseCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 300
    save_interval = 25
    experiment_name = "drone_grasp_v2_finetune"
    algorithm = _algorithm()


@configclass
class FinetuneTrajAttnMRunnerCfg(FinetuneBaseCfg):
    """3+M (Ours-A)."""

    obs_groups = _finetune_cfg(StudentTrajAttnMRunnerCfg)["obs_groups"]
    actor = _finetune_cfg(StudentTrajAttnMRunnerCfg)["actor"]
    critic = _finetune_cfg(StudentTrajAttnMRunnerCfg)["critic"]


@configclass
class FinetuneAttnMRunnerCfg(FinetuneBaseCfg):
    """1+M."""

    obs_groups = _finetune_cfg(StudentAttnMRunnerCfg)["obs_groups"]
    actor = _finetune_cfg(StudentAttnMRunnerCfg)["actor"]
    critic = _finetune_cfg(StudentAttnMRunnerCfg)["critic"]


@configclass
class FinetuneAttnRunnerCfg(FinetuneBaseCfg):
    """Candidate 1."""

    obs_groups = _finetune_cfg(StudentAttnRunnerCfg)["obs_groups"]
    actor = _finetune_cfg(StudentAttnRunnerCfg)["actor"]
    critic = _finetune_cfg(StudentAttnRunnerCfg)["critic"]


@configclass
class FinetuneCnnRunnerCfg(FinetuneBaseCfg):
    """Candidate 7."""

    obs_groups = _finetune_cfg(StudentCnnRunnerCfg)["obs_groups"]
    actor = _finetune_cfg(StudentCnnRunnerCfg)["actor"]
    critic = _finetune_cfg(StudentCnnRunnerCfg)["critic"]
