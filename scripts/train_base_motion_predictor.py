"""Train the Stewart base-motion predictor (``mdp.BaseMotionPredictor``) on ``collect_base_motion.py`` data.

Supervised: the last ``--history`` steps of FK pose / rates and base IMU -> the commanded platform pose deltas at
0.1 / 0.2 / 0.3 / 0.5 / 1.0 s (x5 units). Windows that cross a reset are padded with the episode's first reading,
like the in-env term ``mdp.stewart_predicted_future``. Reports the error per horizon on held-out environments next to
simple baselines (zero motion, constant velocity from the FK rate).

Usage (from the repository root, no simulator needed):

    uv run --no-sync python scripts/train_base_motion_predictor.py --data outputs/base_motion/train.pt \\
        --out outputs/base_motion/predictor_h60.pt --history 60 [--test_data <held-out data>.pt]
    uv run --no-sync python scripts/train_base_motion_predictor.py --eval_model <predictor>.pt --test_data <data>.pt
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument(
    "--data",
    nargs="*",
    default=None,
    help="Training data (collect_base_motion.py, same steps); omit with --eval_model.",
)
ap.add_argument("--seed", type=int, default=0, help="Initialization / shuffling seed (ensemble members).")
ap.add_argument("--out", default=None)
ap.add_argument("--test_data", nargs="*", default=[], help="Held-out data files to report on (e.g. another split).")
ap.add_argument("--eval_model", default=None, help="Only evaluate this trained predictor on --test_data.")
ap.add_argument("--history", type=int, default=60, help="Policy steps of input (30 Hz): 60 = 2 s.")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--val_frac", type=float, default=0.1)
args = ap.parse_args()

HORIZONS = (0.1, 0.2, 0.3, 0.5, 1.0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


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


def load(path):
    """Features, targets, episode start index per step and the usable samples (env, t) of data files (a path or a
    list, concatenated along the environments; all with the same number of steps)."""
    ds = [torch.load(p) for p in ([path] if isinstance(path, str) else path)]
    d = {"step_dt": ds[0]["step_dt"]}
    for key in ("features", "targets", "fresh"):
        d[key] = torch.cat([x[key] for x in ds], dim=0)
    feats, targets, fresh = d["features"].to(DEV), d["targets"].to(DEV), d["fresh"].to(DEV)
    n, steps, _ = feats.shape
    # fresh[k] marks that step k is a new episode's first reading
    marks = fresh.clone()
    marks[:, 0] = True
    ar = torch.arange(steps, device=DEV).expand(n, steps)
    start_index = torch.cummax(torch.where(marks, ar, torch.zeros_like(ar)), dim=1).values
    # the targets are the episode's commanded motion; drop the last second of each episode (the platform resets there)
    horizon = round(max(HORIZONS) / d["step_dt"])
    next_reset = torch.full((n, steps), steps, device=DEV, dtype=torch.long)
    nr = torch.full((n,), steps, device=DEV, dtype=torch.long)
    for k in range(steps - 1, -1, -1):
        next_reset[:, k] = nr
        nr = torch.where(marks[:, k], torch.full_like(nr, k), nr)
    usable = (next_reset - ar > horizon) & (ar - start_index >= 2)  # rates valid
    return feats, targets, start_index, usable


def predict(model, feats, start_index, e, t):
    out = []
    with torch.no_grad():
        for i in range(0, e.numel(), 16384):
            out.append(model(windows(feats, start_index, e[i : i + 16384], t[i : i + 16384], model.history)))
    return torch.cat(out)


def report(name, model, feats, targets, start_index, e, t):
    """Per-horizon RMSE (position mm / angle deg) vs constant velocity and no motion, and the per-axis angle RMSE
    and skill (1 - RMSE / RMSE of no motion, i.e. persistence) of roll, pitch, yaw."""
    pred, tgt = predict(model, feats, start_index, e, t), targets[e, t]
    fk_rate = feats[e, t, 6:12] / 5.0  # per second, unscaled
    print(f"[pred] {name}: {e.numel()} samples. RMSE position [mm] / angle [deg] (model | constant velocity | none)")
    for j, h in enumerate(HORIZONS):
        sl = slice(6 * j, 6 * j + 6)
        cv = 5.0 * fk_rate * h
        m, c, z = rmse(pred[:, sl] - tgt[:, sl]), rmse(cv - tgt[:, sl]), rmse(tgt[:, sl])
        print(
            f"[pred]   {h:.1f} s: model {m[0]:6.1f} / {m[1]:5.2f} | const vel {c[0]:6.1f} / {c[1]:5.2f}"
            f" | none {z[0]:6.1f} / {z[1]:5.2f}"
        )
    print(f"[pred] {name}: per axis RMSE [deg] model / const vel / none, skill model (const vel)")
    for j, h in enumerate(HORIZONS):
        parts = []
        for a, axis in enumerate(("roll", "pitch", "yaw")):
            k = 6 * j + 3 + a
            em = ((pred[:, k] - tgt[:, k]) / 5.0).pow(2).mean().sqrt() * 57.2958
            ec = ((5.0 * fk_rate[:, 3 + a] * h - tgt[:, k]) / 5.0).pow(2).mean().sqrt() * 57.2958
            ez = (tgt[:, k] / 5.0).pow(2).mean().sqrt() * 57.2958
            parts.append(f"{axis} {em:.3f}/{ec:.3f}/{ez:.3f} skill {1 - em / ez:.2f} ({1 - ec / ez:.2f})")
        print(f"[pred]   {h:.1f} s: " + " | ".join(parts))


def main():
    from drone_grasp_rl.tasks.grasp.mdp.base_motion import BaseMotionPredictor

    if args.eval_model is not None:
        state = torch.load(args.eval_model, map_location=DEV, weights_only=False)
        model = BaseMotionPredictor(**state["config"]).to(DEV)
        model.load_state_dict(state["model"])
        model.eval()
    else:
        torch.manual_seed(args.seed)
        feats, targets, start_index, usable = load(args.data)
        n, steps, nf = feats.shape
        env_ids, t_ids = usable.nonzero(as_tuple=True)
        # validation: every 1 / val_frac-th environment (each data file contributes)
        val_every = max(2, round(1.0 / args.val_frac))
        train = env_ids % val_every != 0
        tr_e, tr_t, va_e, va_t = env_ids[train], t_ids[train], env_ids[~train], t_ids[~train]
        print(f"[pred] {n} envs x {steps} steps, train {tr_e.numel()} / val {va_e.numel()}, history {args.history}")
        model = BaseMotionPredictor(history=args.history, features=nf).to(DEV)
        model.in_mean.copy_(feats.reshape(-1, nf).mean(0))
        model.in_std.copy_(feats.reshape(-1, nf).std(0).clamp_min(1e-4))
        cv_all = feats[..., 6:12].repeat(1, 1, len(HORIZONS)) * model.horizons  # constant-velocity part
        model.out_std.copy_((targets - cv_all)[usable].std(0).clamp_min(1e-4))
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        for epoch in range(args.epochs):
            perm = torch.randperm(tr_e.numel(), device=DEV)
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
            val = (((predict(model, feats, start_index, va_e, va_t) - targets[va_e, va_t]) / model.out_std) ** 2).mean()
            print(f"[pred] epoch {epoch + 1}/{args.epochs} train {total / perm.numel():.4f} val {val:.4f}", flush=True)
        report("validation", model, feats, targets, start_index, va_e, va_t)
        cfg = {"history": args.history, "features": nf, "outputs": 30}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg, "model": model.state_dict()}, args.out)
        print(f"[pred] wrote {args.out}")
    for path in args.test_data:
        feats, targets, start_index, usable = load(path)
        e, t = usable.nonzero(as_tuple=True)
        report(f"test {Path(path).name}", model, feats, targets, start_index, e, t)


if __name__ == "__main__":
    main()
