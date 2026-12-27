"""Distillation with auxiliary losses.

:class:`AuxDistillation` (v2 students, ``class_name = "drone_grasp_rl.rl.algorithms:AuxDistillation"``): RSL-RL's
behavior cloning plus the image auxiliary loss of :class:`drone_grasp_rl.rl.student_models.StudentModel`
(``aux_block``).

:class:`BeliefDistillation` (v1 :class:`drone_grasp_rl.rl.models.BeliefModel`, structure C):

``class_name = "drone_grasp_rl.rl.algorithms:BeliefDistillation"``. Besides the behavior-cloning loss of RSL-RL's
:class:`rsl_rl.algorithms.Distillation`, the student's auxiliary decoders (``student.aux_out``) are fit to privileged
targets of the observation group ``aux_group`` (not an input of the student): the drone's true relative position and
velocity (first ``aux_drone_dim`` entries) and the exact future base motion (the rest).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms import Distillation


class AuxDistillation(Distillation):
    """:meth:`Distillation.update` of RSL-RL 5.5 unchanged (summed loss over ``gradient_length`` steps, same batches,
    clipping and resets) plus ``aux_weight`` times the student's image auxiliary loss: the mean squared error of
    ``student.aux_out`` against the first ``aux_dim`` entries of the observation group ``aux_group`` divided by
    ``aux_scale`` [m], over the samples whose last entry (the in-image flag) is 1 (the image cannot show a drone out
    of view)."""

    def __init__(
        self,
        *args,
        aux_group: str = "student_aux",
        aux_weight: float = 0.1,
        aux_scale: float = 0.1,
        aux_dim: int = 3,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.aux_group = aux_group
        self.aux_weight = aux_weight
        self.aux_scale = aux_scale
        self.aux_dim = aux_dim

    def _aux_loss(self, obs) -> torch.Tensor:
        target = obs[self.aux_group]
        mask = target[..., -1:]
        err = (self._raw_student.aux_out - target[..., : self.aux_dim] / self.aux_scale).square() * mask
        return err.sum() / (mask.sum() * self.aux_dim).clamp(min=1.0)

    def update(self) -> dict[str, float]:
        self.num_updates += 1
        sums = {"behavior": 0.0, "aux_drone": 0.0, "aux_seen": 0.0}
        loss = 0
        cnt = 0
        for _ in range(self.num_learning_epochs):
            self.student.reset(hidden_state=self.last_hidden_states[0])
            self.teacher.reset(hidden_state=self.last_hidden_states[1])
            self.student.detach_hidden_state()
            for batch in self.storage.generator():
                with torch.amp.autocast(  # type: ignore
                    device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
                ):
                    actions = self.student(batch.observations)
                    behavior = self.loss_fn(actions, batch.privileged_actions)
                    aux = self._aux_loss(batch.observations)
                loss = loss + behavior + self.aux_weight * aux
                sums["behavior"] += behavior.item()
                sums["aux_drone"] += aux.item()
                sums["aux_seen"] += batch.observations[self.aux_group][..., -1].float().mean().item()
                cnt += 1
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.student.detach_hidden_state()
                    loss = 0
                self.student.reset(batch.dones.view(-1))
                self.teacher.reset(batch.dones.view(-1))
                self.student.detach_hidden_state(batch.dones.view(-1))
        self.last_hidden_states = (self.student.get_hidden_state(), self.teacher.get_hidden_state())
        self.student.detach_hidden_state()
        self.student.update_normalization(self.storage.observations.flatten(0, 1))  # type: ignore
        self.storage.clear()
        return {k: v / max(cnt, 1) for k, v in sums.items()}


class BeliefDistillation(Distillation):
    def __init__(
        self,
        *args,
        aux_group: str = "bel_targets",
        aux_drone_weight: float = 1.0,
        aux_future_weight: float = 1.0,
        aux_drone_dim: int = 6,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.aux_group = aux_group
        self.aux_weights = (aux_drone_weight, aux_future_weight)
        self.aux_drone_dim = aux_drone_dim

    def update(self) -> dict[str, float]:
        """:meth:`Distillation.update` plus the auxiliary losses (same batches and gradient steps). Unlike RSL-RL, the
        loss of a truncated BPTT window is averaged, not summed: summed over 12 steps it was clipped by
        ``max_grad_norm`` on every step and the student barely learned (first structure C run, success 0)."""
        self.num_updates += 1
        sums = {"behavior": 0.0, "aux_drone": 0.0, "aux_future": 0.0}
        loss = 0
        cnt = 0
        w_drone, w_future = self.aux_weights
        for _ in range(self.num_learning_epochs):
            self.student.reset(hidden_state=self.last_hidden_states[0])
            self.teacher.reset(hidden_state=self.last_hidden_states[1])
            self.student.detach_hidden_state()
            for batch in self.storage.generator():
                actions = self.student(batch.observations)
                behavior = self.loss_fn(actions, batch.privileged_actions)
                target = batch.observations[self.aux_group]
                aux = self._raw_student.aux_out
                aux_drone = nn.functional.mse_loss(aux["drone"], target[..., : self.aux_drone_dim])
                aux_future = nn.functional.mse_loss(aux["future"], target[..., self.aux_drone_dim :])
                loss = loss + behavior + w_drone * aux_drone + w_future * aux_future
                sums["behavior"] += behavior.item()
                sums["aux_drone"] += aux_drone.item()
                sums["aux_future"] += aux_future.item()
                cnt += 1
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    (loss / self.gradient_length).backward()  # mean over the truncated BPTT window
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.student.detach_hidden_state()
                    loss = 0
                self.student.reset(batch.dones.view(-1))
                self.teacher.reset(batch.dones.view(-1))
                self.student.detach_hidden_state(batch.dones.view(-1))
        self.last_hidden_states = (self.student.get_hidden_state(), self.teacher.get_hidden_state())
        self.student.detach_hidden_state()
        self.student.update_normalization(self.storage.observations.flatten(0, 1))  # type: ignore
        self.storage.clear()
        return {k: v / max(cnt, 1) for k, v in sums.items()}
