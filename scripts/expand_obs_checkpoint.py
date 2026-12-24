"""Widen a PPO checkpoint's input layers for observation terms added after training, with zero weights.

Used to give a trained teacher the predictor slot late (v2_plan Step 1: the slot slows PPO from scratch; does it add
anything once the policy is trained?). The new columns of the actor's and critic's first layers are zero, so the
widened policy acts exactly as the source at first; their normalizer statistics come from ``--ref``, a checkpoint
trained with the wider layout (same task with the slot), so the new inputs enter at their usual scale.

    uv run --no-sync python scripts/expand_obs_checkpoint.py --src <no-slot model.pt> --ref <slot model.pt> \
        --out <dir>/model_2999.pt --actor 47:85 --critic 47:85 186:84

``--actor`` / ``--critic``: ``start:length`` of each inserted block in the *new* layout (columns of the
concatenated groups; for the v2 teacher: the policy group's ``future`` at 47 (85 wide), and in the critic, which reads
``policy`` then ``critic``, the same block plus ``true_future`` at 141 + 45 = 186 (84 wide)). The optimizer state is
widened the same way (Adam moments zero in the new columns), since the train command loads it as well.
"""

from __future__ import annotations

import argparse
import os

import torch


def _blocks(spec: list[str]) -> list[tuple[int, int]]:
    out = []
    for s in spec:
        a, b = s.split(":")
        out.append((int(a), int(b)))
    return sorted(out)


def _old_index(new_dim: int, blocks: list[tuple[int, int]]) -> torch.Tensor:
    """For each new column, its old column, or -1 for an inserted one."""
    inserted = torch.zeros(new_dim, dtype=torch.bool)
    for start, length in blocks:
        inserted[start : start + length] = True
    idx = torch.full((new_dim,), -1, dtype=torch.long)
    idx[~inserted] = torch.arange(int((~inserted).sum()))
    return idx


def _widen_cols(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    keep = idx >= 0
    w = torch.zeros(t.shape[0], idx.numel(), dtype=t.dtype)
    w[:, keep] = t[:, idx[keep]]
    return w


def widen(src: dict, ref: dict, blocks: list[tuple[int, int]]) -> tuple[dict, tuple[int, ...], torch.Tensor]:
    """The widened state dict, the old first-layer shape and the column map (for the optimizer moments)."""
    w_old = src["mlp.0.weight"]
    new_dim = w_old.shape[1] + sum(length for _, length in blocks)
    assert ref["mlp.0.weight"].shape[1] == new_dim, (ref["mlp.0.weight"].shape, new_dim)
    idx = _old_index(new_dim, blocks)
    keep = idx >= 0
    out = dict(src)
    out["mlp.0.weight"] = _widen_cols(w_old, idx)
    for k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        if k in src:
            t = ref[k].clone()
            t[:, keep] = src[k][:, idx[keep]]
            out[k] = t
    return out, tuple(w_old.shape), idx


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--actor", nargs="+", required=True)
    ap.add_argument("--critic", nargs="+", required=True)
    args = ap.parse_args()
    src = torch.load(args.src, map_location="cpu", weights_only=False)
    ref = torch.load(args.ref, map_location="cpu", weights_only=False)
    out = dict(src)
    out["actor_state_dict"], a_shape, a_idx = widen(
        src["actor_state_dict"], ref["actor_state_dict"], _blocks(args.actor)
    )
    out["critic_state_dict"], c_shape, c_idx = widen(
        src["critic_state_dict"], ref["critic_state_dict"], _blocks(args.critic)
    )
    # Adam moments of the two first layers (the only parameters with these shapes): zero for the new columns, as a
    # parameter that has not moved yet. The train command loads the optimizer state too
    assert a_shape != c_shape
    n = 0
    for st in out["optimizer_state_dict"]["state"].values():
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st and tuple(st[k].shape) in (a_shape, c_shape):
                st[k] = _widen_cols(st[k].cpu(), a_idx if tuple(st[k].shape) == a_shape else c_idx)
                n += 1
    assert n == 4, n
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(out, args.out)
    for part in ("actor_state_dict", "critic_state_dict"):
        print(part, tuple(src[part]["mlp.0.weight"].shape), "->", tuple(out[part]["mlp.0.weight"].shape))
    print("saved", args.out, "iter", out.get("iter"))


if __name__ == "__main__":
    main()
