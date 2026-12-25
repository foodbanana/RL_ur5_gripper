"""Control inputs for the actor-input pilots (v2_plan Step 1, study_v2_reading proposal 2026-12-25): does a teacher
learn slower because of what an added input says, or because an input is added at all?

Both are observation modifiers (``ObsTerm(..., modifiers=[ModifierCfg(func=...)])``), so the term itself still runs
and keeps its usual statistics:

- :class:`shuffle_envs`: each env gets the term's value of another env, drawn at its reset and kept through the
  episode. The marginal statistics and the smoothness over time are those of the real input, but it says nothing
  about this env.
- :func:`gaussian_like`: i.i.d. standard normal noise of the term's size, new every step.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.utils.modifiers import ModifierBase, ModifierCfg


class shuffle_envs(ModifierBase):
    """The term's value of another env (source drawn per env at its reset, never itself)."""

    def __init__(self, cfg: ModifierCfg, data_dim: tuple[int, ...], device: str) -> None:
        super().__init__(cfg, data_dim, device)
        self._n = data_dim[0]
        self.src = torch.arange(self._n, device=device)
        self.reset()

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self._n, device=self._device)[env_ids if isinstance(env_ids, slice) else slice(None)]
        else:
            ids = torch.as_tensor(env_ids, device=self._device)
        if self._n < 2 or ids.numel() == 0:
            return
        # a random other env: offset 1 .. n-1 from itself
        off = torch.randint(1, self._n, (ids.numel(),), device=self._device)
        self.src[ids] = (ids + off) % self._n

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        return data[self.src]


def gaussian_like(data: torch.Tensor) -> torch.Tensor:
    """i.i.d. standard normal noise of the term's size."""
    return torch.randn_like(data)
