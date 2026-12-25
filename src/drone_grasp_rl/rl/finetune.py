"""PPO fine-tuning of a distilled student (v2 design, Step 3: "짧은 PPO 미세조정(비대칭 critic)").

The actor starts from the student's weights and the critic from the teacher's critic (it reads the same ``policy`` +
``critic`` groups and already values the teacher's behaviour, which the student imitates), with the teacher's final
action std (the distilled student's std only matters for PPO). :class:`FinetunePPO`

- takes the distillation checkpoint itself (``--checkpoint <student model.pt>``) with ``teacher_checkpoint`` set to
  the teacher's PPO checkpoint, or a checkpoint of ``scripts/make_finetune_checkpoint.py``; either way without
  optimizer state (fresh Adam moments), starting at iteration 0;
- keeps the actor fixed for the first ``actor_freeze_updates`` updates, so the critic adapts to the student first (the
  design: "미세조정 직전에 actor를 고정하고 critic만 먼저 몇 iteration 학습"). The learning-rate schedule is held
  fixed meanwhile (with a still actor the KL is zero and the adaptive schedule would only raise it).
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO


class FinetunePPO(PPO):
    def __init__(self, *args, actor_freeze_updates: int = 0, teacher_checkpoint: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.actor_freeze_updates = actor_freeze_updates
        self.teacher_checkpoint = teacher_checkpoint
        self._num_updates = 0

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if "student_state_dict" in loaded_dict:  # a distillation checkpoint: add the teacher's critic and std
            assert self.teacher_checkpoint, "a distillation checkpoint needs algorithm.teacher_checkpoint"
            te = torch.load(self.teacher_checkpoint, map_location=self.device, weights_only=False)
            actor = dict(loaded_dict["student_state_dict"])
            actor["distribution.std_param"] = te["actor_state_dict"]["distribution.std_param"].clone()
            print(
                f"[FinetunePPO] actor: student weights, std {actor['distribution.std_param'].tolist()}; critic: "
                f"{self.teacher_checkpoint}"
            )
            loaded_dict = {"actor_state_dict": actor, "critic_state_dict": te["critic_state_dict"]}
            load_cfg = {"actor": True, "critic": True}
        elif load_cfg is None and "optimizer_state_dict" not in loaded_dict:
            load_cfg = {"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False}
        return super().load(loaded_dict, load_cfg, strict)

    def update(self) -> dict[str, float]:
        frozen = self._num_updates < self.actor_freeze_updates
        if frozen:
            schedule, self.schedule = self.schedule, "fixed"
            for p in self.actor.parameters():
                p.requires_grad_(False)
        try:
            out = super().update()
        finally:
            if frozen:
                self.schedule = schedule
                for p in self.actor.parameters():
                    p.requires_grad_(True)
        self._num_updates += 1
        out["actor_frozen"] = float(frozen)
        return out
