"""v2 student models for RSL-RL 5.5 (``class_name = "drone_grasp_rl.rl.student_models:StudentModel"``).

One class for the gate 2 candidates (design: "모든 후보에서 CNN, query 입력, 이력 요약, 출력 크기, 학습 예산을
똑같이"), built on :class:`drone_grasp_rl.rl.models.TokenAttentionModel` (normalized 1D query groups, token groups
with their encoders, one block per list of token groups, MLP head on [query input, block outputs]):

- History summary (all candidates): the ``history_group`` observation (N, T, F), the last T steps of the arm, base
  and drone readings with the marker's valid flag and age, is normalized per feature and summarized by a 1D CNN
  along time; the summary joins the query input (it shapes the query and goes to the head).
- ``block_modes`` per block: ``"attn"`` (the query attends to the block's tokens, candidates 1, 2, 3) or ``"pool"``
  (the tokens' mean through a linear layer, no query: candidate 7, CNN + MLP with the same image stem).
- ``gru_groups`` (candidate 2-R, Ma et al. 2022): a GRU runs over [query groups, history summary, these groups] at
  every step and its hidden state joins the query input instead of the raw groups. Distillation only for now (the
  RSL-RL distillation update steps through time without padded batches; PPO fine-tuning would need the unpadding).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import RNN, EmpiricalNormalization, HiddenState
from tensordict import TensorDict

from .models import TokenAttentionModel


class _HistoryEncoder(nn.Module):
    """(B, T, F) -> per-feature normalization -> Conv1d(F, 32, 3) ELU Conv1d(32, 32, 3, stride 2) ELU -> Linear."""

    def __init__(self, steps: int, features: int, out_dim: int):
        super().__init__()
        self.steps, self.features = steps, features
        self.normalizer = EmpiricalNormalization(features)
        self.net = nn.Sequential(
            nn.Conv1d(features, 32, 3, padding=1),
            nn.ELU(),
            nn.Conv1d(32, 32, 3, stride=2, padding=1),
            nn.ELU(),
        )
        self.out = nn.Sequential(nn.Linear(32 * ((steps + 1) // 2), out_dim), nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.normalizer(x.reshape(-1, self.features)).reshape(b, self.steps, self.features)
        return self.out(self.net(x.transpose(1, 2)).flatten(1))


class StudentModel(TokenAttentionModel):
    """See the module docstring.

    Args (besides :class:`TokenAttentionModel`'s):
        history_group: (N, T, F) observation group of the history summary, or None.
        history_dim: width of the summary.
        block_modes: per attention block, ``"attn"`` or ``"pool"`` (default all ``"attn"``).
        gru_groups: 1D groups filtered by the GRU (candidate 2-R), or None.
        gru_hidden: GRU width.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict | None = None,
        query_groups: list[str] | None = None,
        token_groups: dict | None = None,
        attention_blocks: list[list[str]] | None = None,
        d_model: int = 64,
        num_heads: int = 8,
        history_group: str | None = None,
        history_dim: int = 64,
        block_modes: list[str] | None = None,
        gru_groups: list[str] | None = None,
        gru_hidden: int = 64,
    ) -> None:
        self.history_group = history_group
        self.history_dim = history_dim if history_group else 0
        self.gru_groups = list(gru_groups or [])
        self.gru_hidden = gru_hidden if self.gru_groups else 0
        self.is_recurrent = bool(self.gru_groups)
        for g in ([history_group] if history_group else []) + self.gru_groups:
            assert g in obs_groups[obs_set], f"group {g} is not in the {obs_set} observation set {obs_groups[obs_set]}"
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
            query_groups=query_groups,
            token_groups=token_groups,
            attention_blocks=attention_blocks,
            d_model=d_model,
            num_heads=num_heads,
        )
        self.block_modes = list(block_modes or ["attn"] * len(self.blocks))
        assert len(self.block_modes) == len(self.blocks) and set(self.block_modes) <= {"attn", "pool"}
        self.pools = nn.ModuleList(
            [nn.Linear(d_model, d_model) if m == "pool" else nn.Identity() for m in self.block_modes]
        )
        if history_group:
            h = obs[history_group]
            assert h.dim() == 3, f"history group {history_group} must be (N, T, F), got {tuple(h.shape)}"
            self.history = _HistoryEncoder(h.shape[1], h.shape[2], history_dim)
        if self.gru_groups:
            self.gru_dims = [obs[g].shape[-1] for g in self.gru_groups]
            self.gru_normalizer = EmpiricalNormalization(sum(self.gru_dims))
            self.rnn = RNN(self.obs_dim + self.history_dim + sum(self.gru_dims), gru_hidden, 1, "gru")
        q_dim = self.obs_dim + self.history_dim + self.gru_hidden
        self.query = nn.Sequential(nn.Linear(q_dim, d_model), nn.LayerNorm(d_model))

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.history_dim + self.gru_hidden + self.d_model * len(self.blocks)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        if masks is not None:
            raise NotImplementedError("StudentModel: padded (recurrent PPO) batches are not supported yet")
        q_in = MLPModel.get_latent(self, obs)  # normalized query groups (N, Dq)
        parts = [q_in]
        if self.history_group:
            parts.append(self.history(obs[self.history_group]))
        if self.gru_groups:
            g = self.gru_normalizer(torch.cat([obs[k] for k in self.gru_groups], dim=-1))
            parts.append(self.rnn(torch.cat(parts + [g], dim=-1), None, hidden_state).squeeze(0))
        qi = torch.cat(parts, dim=-1)
        q = self.query(qi).unsqueeze(1)
        outs, weights = [qi], []
        layers = zip(
            self.blocks,
            self.self_attentions,
            self.token_norms,
            self.attentions,
            self.block_modes,
            self.pools,
            strict=True,
        )
        for block, sa, norm, mha, mode, pool in layers:
            tokens = norm(sa(torch.cat([self.encoders[k](obs[k]) for k in block], dim=1)))
            if mode == "attn":
                z, w = mha(q, tokens, tokens, need_weights=True, average_attn_weights=True)
                outs.append(z.squeeze(1))
                weights.append(w.squeeze(1).detach())
            else:
                outs.append(pool(tokens.mean(dim=1)))
        self.last_attention = weights
        return torch.cat(outs, dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        super().update_normalization(obs)
        if self.obs_normalization:
            if self.history_group:
                self.history.normalizer.update(obs[self.history_group].reshape(-1, self.history.features))
            if self.gru_groups:
                self.gru_normalizer.update(torch.cat([obs[k] for k in self.gru_groups], dim=-1))

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        if self.gru_groups:
            self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return self.rnn.hidden_state if self.gru_groups else None  # type: ignore

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        if self.gru_groups:
            self.rnn.detach_hidden_state(dones)
