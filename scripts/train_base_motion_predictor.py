"""Train the Stewart base-motion predictor (``mdp.BaseMotionPredictor``) on ``collect_base_motion.py`` data.

Supervised: the last ``--history`` steps of FK pose / rates and base IMU -> the commanded platform pose deltas at
0.1 / 0.2 / 0.3 / 0.5 / 1.0 s (x5 units). Windows that cross a reset are padded with the episode's first reading,
like the in-env term ``mdp.stewart_predicted_future``. Reports the error per horizon on held-out environments next to
simple baselines (zero motion, constant velocity from the FK rate).

Usage (from the repository root, no simulator needed):

    uv run --no-sync python scripts/train_base_motion_predictor.py --data outputs/base_motion/train.pt \\
        --out outputs/base_motion/predictor_h60.pt --history 60
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--history", type=int, default=60, help="Policy steps of input (30 Hz): 60 = 2 s.")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--val_frac", type=float, default=0.1)
args = ap.parse_args()

HORIZONS = (0.1, 0.2, 0.3, 0.5, 1.0)


def windows(feats, start_index, idx_env, idx_t, history):
    """(B, history, F) windows ending at (env, t), padded with the episode's first reading before a reset."""
    t = idx_t[:, None] - torch.arange(history - 1, -1, -1, device=idx_t.device)[None, :]  # oldest first
    start = start_index[idx_env, idx_t]  # the step that began this episode
    t = torch.maximum(t, start[:, None])
    return feats[idx_env[:, None], t]


def rmse(err):
    """RMS of the position [mm] and angle [deg] parts of x5-scaled pose errors (B, 6)."""
    e = err / 5.0
    return (e[:, :3].pow(2).sum(1).mean().sqrt() * 1000).item(), (e[:, 3:].pow(2).sum(1).mean().sqrt() * 57.2958).item()


def main():
    from drone_grasp_rl.tasks.grasp.mdp.base_motion import BaseMotionPredictor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.load(args.data)
    feats, targets, fresh = d["features"].to(dev), d["targets"].to(dev), d["fresh"].to(dev)
    n, steps, nf = feats.shape
    # first step of the episode each step belongs to; fresh[k] marks that step k is a new episode's first reading
    marks = fresh.clone()
    marks[:, 0] = True
    ar = torch.arange(steps, device=dev).expand(n, steps)
    start_index = torch.cummax(torch.where(marks, ar, torch.zeros_like(ar)), dim=1).values
    # the targets are the episode's commanded motion; drop the last second of each episode (the platform resets there)
    horizon = round(max(HORIZONS) / d["step_dt"])
    next_reset = torch.full((n, steps), steps, device=dev, dtype=torch.long)
    nr = torch.full((n,), steps, device=dev, dtype=torch.long)
    for k in range(steps - 1, -1, -1):
        next_reset[:, k] = nr
        nr = torch.where(marks[:, k], torch.full_like(nr, k), nr)
    usable = (next_reset - ar > horizon) & (ar - start_index >= 2)  # rates valid
    n_val = max(1, int(n * args.val_frac))
    env_ids, t_ids = usable.nonzero(as_tuple=True)
    train = env_ids >= n_val
    tr_e, tr_t, va_e, va_t = env_ids[train], t_ids[train], env_ids[~train], t_ids[~train]
    print(f"[pred] {n} envs x {steps} steps, train {tr_e.numel()} / val {va_e.numel()} samples, history {args.history}")

    model = BaseMotionPredictor(history=args.history, features=nf).to(dev)
    model.in_mean.copy_(feats.reshape(-1, nf).mean(0))
    model.in_std.copy_(feats.reshape(-1, nf).std(0).clamp_min(1e-4))
    cv_all = feats[..., 6:12].repeat(1, 1, len(HORIZONS)) * model.horizons  # constant-velocity part
    model.out_std.copy_((targets - cv_all)[usable].std(0).clamp_min(1e-4))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    def evaluate(e, t):
        out, errs = [], []
        with torch.no_grad():
            for i in range(0, e.numel(), 16384):
                ee, tt = e[i : i + 16384], t[i : i + 16384]
                out.append(model(windows(feats, start_index, ee, tt, args.history)))
                errs.append(targets[ee, tt])
        return torch.cat(out), torch.cat(errs)

    for epoch in range(args.epochs):
        perm = torch.randperm(tr_e.numel(), device=dev)
        model.train()
        total = 0.0
        for i in range(0, perm.numel(), args.batch):
            b = perm[i : i + args.batch]
            pred = model(windows(feats, start_index, tr_e[b], tr_t[b], args.history))
            loss = (((pred - targets[tr_e[b], tr_t[b]]) / model.out_std) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * b.numel()
        sched.step()
        model.eval()
        pred, tgt = evaluate(va_e, va_t)
        val = (((pred - tgt) / model.out_std) ** 2).mean().item()
        print(f"[pred] epoch {epoch + 1}/{args.epochs} train {total / perm.numel():.4f} val {val:.4f}", flush=True)

    # per-horizon error in physical units (targets are x5): position mm, angle deg
    pred, tgt = evaluate(va_e, va_t)
    fk_rate = feats[va_e, va_t, 6:12] / 5.0  # per second, unscaled
    print("[pred] validation RMSE per horizon: position [mm] / angle [deg]  (model | constant velocity | no motion)")
    for j, h in enumerate(HORIZONS):
        sl = slice(6 * j, 6 * j + 6)
        cv = 5.0 * fk_rate * h
        m, c, z = rmse(pred[:, sl] - tgt[:, sl]), rmse(cv - tgt[:, sl]), rmse(tgt[:, sl])
        print(
            f"[pred]   {h:.1f} s: model {m[0]:6.1f} / {m[1]:5.2f} | const vel {c[0]:6.1f} / {c[1]:5.2f}"
            f" | none {z[0]:6.1f} / {z[1]:5.2f}"
        )
    cfg = {"history": args.history, "features": nf, "outputs": 30}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "model": model.state_dict()}, args.out)
    print(f"[pred] wrote {args.out}")


if __name__ == "__main__":
    main()
