"""Compare base-motion predictor candidates (``docs/attention_grasp_structures.md`` 7, stage 1: accuracy, no RL).

All candidates predict the same thing as the in-env predictor (``mdp.BaseMotionPredictor``): the commanded platform
pose at +0.1 / 0.2 / 0.3 / 0.5 / 1.0 s relative to the FK pose now (x5 units), from data of
``scripts/collect_base_motion.py`` (FK pose / rates and base IMU while the grasp policy runs). Candidates:

- no learning: persistence (zero change), constant velocity / acceleration of the FK rate, sliding-window AR
  (refit every step), recursive least squares AR (forgetting factor), adaptive harmonic fit (FFT peaks + least squares)
- learned on the training files (the same environments held out as the ensemble's validation): NLinear, DLinear,
  linear / MLP / GRU / TCN / Transformer residual on constant velocity, hybrid AR + linear / GRU residual
- the trained MLP predictors already in use (ensemble mean and spread, single members)

Metrics per test set, lead and axis (like the user's ``moving_base_prediction``): RMSE [deg], skill
(1 - RMSE / RMSE of persistence), p99 absolute error, amplitude ratio (std of prediction / std of truth), sign
error rate (|truth| > 0.1 std) and the GPU time of one prediction for 1024 environments. Episodes are short (the
platform restarts with the grasp episode), so samples need ``--min_history`` steps since the reset (all candidates
see the same samples) and the AR / harmonic window is at most ``--ar_window`` steps of the episode.

``--amplify`` adds amplified copies of the Pohang test set (features and targets scaled; the Pohang roll / pitch are
small): a linear approximation of a rougher sea (IMU and FK scale linearly for small angles).

Usage (from the repository root, no simulator):

    uv run --no-sync python scripts/compare_base_predictors.py --out outputs/base_motion/compare
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--train", nargs="*", default=["outputs/base_motion/train.pt", "outputs/base_motion/pohang00_train.pt"])
ap.add_argument("--test", nargs="*", default=["pohang_test=outputs/base_motion/pohang00_test.pt"])
ap.add_argument("--amplify", nargs="*", type=float, default=[3.0])
ap.add_argument("--ensemble", nargs="*", default=[f"outputs/base_motion/ens/mix_s{i}.pt" for i in range(5)])
ap.add_argument(
    "--extra_mlp",
    nargs="*",
    default=[
        "sine_only=outputs/base_motion/predictor_h60.pt",
        "pohang_only=outputs/base_motion/predictor_pohang00_h60.pt",
    ],
)
ap.add_argument("--models", nargs="*", default=None, help="Subset of candidate names (default: all).")
ap.add_argument("--history", type=int, default=60)
ap.add_argument("--min_history", type=int, default=60)
ap.add_argument(
    "--test_min_history",
    type=int,
    default=None,
    help="Steps since the motion start for the test samples (default --min_history); e.g. 300 on continuous-platform "
    "data (``StewartMotionCfg.continuous``) to compare long AR windows while training keeps the short-episode samples.",
)
ap.add_argument("--ar_window", type=int, default=150)
ap.add_argument("--ar_order", type=int, default=15)
ap.add_argument("--rls_forget", type=float, default=0.99)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--train_stride", type=int, default=3)
ap.add_argument("--test_stride", type=int, default=5)
ap.add_argument("--val_every", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="outputs/base_motion/compare")
args = ap.parse_args()

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HORIZONS = (0.1, 0.2, 0.3, 0.5, 1.0)
DT = 1.0 / 30.0
STEPS = tuple(round(h / DT) for h in HORIZONS)
AXES = ("roll", "pitch", "yaw")
H_REP = torch.tensor(HORIZONS, device=DEV).repeat_interleave(6)


# ---------------------------------------------------------------- data


def load(paths, min_history=None):
    """Features (N, T, 18), targets (N, T, 30), episode start index (N, T) and samples usable for every candidate."""
    ds = [torch.load(p) for p in paths]
    feats = torch.cat([d["features"] for d in ds]).to(DEV)
    targets = torch.cat([d["targets"] for d in ds]).to(DEV)
    fresh = torch.cat([d["fresh"] for d in ds]).to(DEV)
    n, steps, _ = feats.shape
    marks = fresh.clone()
    marks[:, 0] = True
    ar = torch.arange(steps, device=DEV).expand(n, steps)
    start = torch.cummax(torch.where(marks, ar, torch.zeros_like(ar)), dim=1).values
    nxt = torch.full((n, steps), steps, device=DEV, dtype=torch.long)
    nr = torch.full((n,), steps, device=DEV, dtype=torch.long)
    for k in range(steps - 1, -1, -1):
        nxt[:, k] = nr
        nr = torch.where(marks[:, k], torch.full_like(nr, k), nr)
    usable = (nxt - ar > max(STEPS)) & (ar - start >= (min_history or args.min_history))
    return {"feats": feats, "targets": targets, "start": start, "usable": usable, "fresh": marks}


def subset(d, env_mask):
    return {k: v[env_mask] for k, v in d.items()}


def scaled(d, gain):
    out = dict(d)
    out["feats"], out["targets"] = d["feats"] * gain, d["targets"] * gain
    return out


def samples(d, stride):
    u = d["usable"].clone()
    u[:, torch.arange(u.shape[1], device=DEV) % stride != 0] = False
    return u.nonzero(as_tuple=True)


def windows(d, e, t, length):
    """(B, length, 18) windows ending at (e, t), oldest first, padded with the episode's first reading, and the
    mask of real (not padded) steps."""
    tt = t[:, None] - torch.arange(length - 1, -1, -1, device=DEV)[None]
    s = d["start"][e, t][:, None]
    valid = tt >= s
    return d["feats"][e[:, None], torch.maximum(tt, s)], valid


# ---------------------------------------------------------------- non-learned candidates (all return (B, 30), x5)


def persistence(w, valid):
    return torch.zeros(w.shape[0], 30, device=DEV)


def const_vel(w, valid):
    return w[:, -1, 6:12].repeat(1, len(HORIZONS)) * H_REP


def const_acc(w, valid):
    rate = w[:, -1, 6:12]
    acc = (rate - w[:, -4, 6:12]) / (3 * DT)
    return rate.repeat(1, 5) * H_REP + 0.5 * acc.repeat(1, 5) * H_REP**2


def _pose(w):
    return w[..., 0:6] / 5.0


def _deltas(path, now):
    """(B, S, C) predicted future values -> (B, 30) x5 deltas at the horizons."""
    return torch.cat([5.0 * (path[:, s - 1] - now) for s in STEPS], dim=-1)


def sliding_ar(w, valid, p=None):
    """AR(p) refit by ridge least squares on the episode's last ``ar_window`` steps (padding excluded), per channel,
    iterated to 1 s."""
    p = p or args.ar_order
    y = _pose(w)  # (B, W, 6)
    vf = valid.float()[..., None]
    mean = (y * vf).sum(1) / vf.sum(1).clamp_min(1)
    yc = (y - mean[:, None]) * vf
    xs = yc.unfold(1, p, 1)[:, :-1]  # (B, W - p, 6, p): rows predicting yc[:, i + p]
    tgt = yc[:, p:]
    rw = valid[:, : xs.shape[1]].float()  # oldest regressor real -> whole row real
    xs = xs.permute(0, 2, 1, 3)  # (B, 6, R, p)
    xw = xs * rw[:, None, :, None]
    xtx = xw.transpose(-1, -2) @ xs
    xty = (xw.transpose(-1, -2) @ tgt.permute(0, 2, 1)[..., None])[..., 0]
    tr = xtx.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
    eye = torch.eye(p, device=DEV)
    coef = torch.linalg.solve(xtx + (1e-3 * tr / p + 1e-12)[..., None, None] * eye, xty[..., None])[..., 0]
    hist = yc[:, -p:]  # (B, p, 6)
    path = []
    for _ in range(max(STEPS)):
        nxt = torch.einsum("bcp,bpc->bc", coef, hist)
        hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
        path.append(nxt)
    path = torch.stack(path, 1) + mean[:, None]
    return _deltas(path, y[:, -1])


def harmonic(w, valid, k=2):
    """Adaptive multi-sine: the ``k`` largest FFT peaks of the episode window, then weighted least squares of
    offset, trend and the sines, extrapolated."""
    y = _pose(w)
    b, n, c = y.shape
    vf = valid.float()
    mean = (y * vf[..., None]).sum(1) / vf.sum(1, keepdim=True).clamp_min(1)
    yc = (y - mean[:, None]) * vf[..., None]
    nfft = 1024
    spec = torch.fft.rfft(yc, n=nfft, dim=1).abs()  # (B, F, C)
    spec[:, :2] = 0
    peak = (spec[:, 1:-1] > spec[:, :-2]) & (spec[:, 1:-1] >= spec[:, 2:])
    spec[:, 1:-1] *= peak
    freqs = torch.topk(spec, k, dim=1).indices.float() / (nfft * DT)  # (B, k, C) [Hz]
    t = torch.arange(n, device=DEV).float() * DT
    tf = torch.arange(n, n + max(STEPS), device=DEV).float() * DT

    def basis(tt):
        ang = 2 * math.pi * freqs[:, None] * tt[None, :, None, None]  # (B, T, k, C)
        ones = torch.ones(b, tt.numel(), 1, c, device=DEV)
        return torch.cat([ones, (tt[None, :, None, None] - t[-1]).expand(b, -1, 1, c), ang.sin(), ang.cos()], dim=2)

    a = basis(t)  # (B, n, m, C)
    m = a.shape[2]
    ap_ = a.permute(0, 3, 1, 2)  # (B, C, n, m)
    aw = ap_ * vf[:, None, :, None]
    ata = aw.transpose(-1, -2) @ ap_
    aty = (aw.transpose(-1, -2) @ y.permute(0, 2, 1)[..., None])[..., 0]
    tr = ata.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
    coef = torch.linalg.solve(ata + (1e-4 * tr / m)[..., None, None] * torch.eye(m, device=DEV), aty[..., None])[..., 0]
    path = torch.einsum("bnmc,bcm->bnc", basis(tf), coef)
    now = torch.einsum("bmc,bcm->bc", a[:, -1], coef)  # fitted value now (the fit's own offset)
    return _deltas(path, now)


def rls_forecasts(d, envs, steps_mask, p=None, lam=None):
    """Recursive least squares AR(p) with intercept, run along each environment's time line (reset at each
    episode start), forecasting at the masked steps. Returns (N_env, T, 30) (zeros where not forecast)."""
    p = p or args.ar_order
    lam = lam or args.rls_forget
    y = _pose(d["feats"][envs])  # (E, T, 6)
    fresh = d["fresh"][envs]
    e_n, steps, c = y.shape
    q = p + 1
    out = torch.zeros(e_n, steps, 30, device=DEV)
    coef = torch.zeros(e_n, c, q, device=DEV)
    pm = torch.eye(q, device=DEV).expand(e_n, c, q, q).clone() * 100.0
    hist = torch.zeros(e_n, p, c, device=DEV)
    for k in range(steps):
        f = fresh[:, k]
        if f.any():
            coef[f] = 0
            pm[f] = torch.eye(q, device=DEV) * 100.0
            hist[f] = y[f, k][:, None].expand(-1, p, -1)
        x = torch.cat([hist.permute(0, 2, 1), torch.ones(e_n, c, 1, device=DEV)], dim=-1)  # (E, C, q)
        err = y[:, k] - (coef * x).sum(-1)
        px = torch.einsum("ecij,ecj->eci", pm, x)
        gain = px / (lam + (x * px).sum(-1, keepdim=True))
        coef = coef + gain * err[..., None]
        pm = (pm - torch.einsum("eci,ecj->ecij", gain, px)) / lam
        hist = torch.cat([hist[:, 1:], y[:, k][:, None]], dim=1)
        if steps_mask[:, k].any():
            h = hist.clone()
            path = []
            for _ in range(max(STEPS)):
                xx = torch.cat([h.permute(0, 2, 1), torch.ones(e_n, c, 1, device=DEV)], dim=-1)
                nxt = (coef * xx).sum(-1)
                h = torch.cat([h[:, 1:], nxt[:, None]], dim=1)
                path.append(nxt)
            out[:, k] = _deltas(torch.stack(path, 1), y[:, k])
    return out


# ---------------------------------------------------------------- learned candidates


class Net(nn.Module):
    """Residual on a base forecast (constant velocity or AR, given as input too): ``body`` over the normalized
    window -> head -> base + out_std * head. NLinear / DLinear map each pose channel's window (minus its last
    value) linearly to its future deltas (no base)."""

    def __init__(self, body, history, feats=18, base="cv"):
        super().__init__()
        self.body_name, self.base = body, base
        self.register_buffer("in_mean", torch.zeros(feats))
        self.register_buffer("in_std", torch.ones(feats))
        self.register_buffer("out_std", torch.ones(30))
        if body in ("nlinear", "dlinear"):
            self.lin = nn.ModuleList([nn.Linear(history, 5) for _ in range(6)])
            if body == "dlinear":
                self.lin_t = nn.ModuleList([nn.Linear(history, 5) for _ in range(6)])
            return
        if body in ("linear", "mlp"):
            self.body, dim = nn.Flatten(), history * feats
        elif body == "gru":
            self.body, dim = nn.GRU(feats, 128, num_layers=2, batch_first=True), 128
        elif body == "tcn":
            layers, ch = [], feats
            for dil in (1, 2, 4, 8):
                layers += [nn.Conv1d(ch, 64, 3, padding=dil, dilation=dil), nn.ELU()]
                ch = 64
            self.body, dim = nn.Sequential(*layers), 64
        elif body == "transformer":
            self.patch = 6
            self.embed = nn.Linear(self.patch * feats, 64)
            self.pos = nn.Parameter(torch.zeros(history // self.patch, 64))
            layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True, norm_first=True)
            self.body, dim = nn.TransformerEncoder(layer, 2), 64 * (history // self.patch)
        dim += 30
        if body == "mlp":
            self.head = nn.Sequential(nn.Linear(dim, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 30))
        elif body == "linear":
            self.head = nn.Linear(dim, 30)
        else:
            self.head = nn.Sequential(nn.Linear(dim, 128), nn.ELU(), nn.Linear(128, 30))

    def forward(self, w, base):
        if self.body_name in ("nlinear", "dlinear"):
            x = w[..., 0:6] - w[:, -1:, 0:6]  # (B, H, 6), x5 units
            out = []
            if self.body_name == "dlinear":
                k = 13
                pad = torch.cat([x[:, :1].expand(-1, k // 2, -1), x, x[:, -1:].expand(-1, k // 2, -1)], dim=1)
                trend = pad.unfold(1, k, 1).mean(-1)
                season = x - trend
            for c in range(6):
                if self.body_name == "dlinear":
                    out.append(self.lin[c](season[..., c]) + self.lin_t[c](trend[..., c]))
                else:
                    out.append(self.lin[c](x[..., c]))
            return torch.stack(out, -1).reshape(w.shape[0], 30)  # (B, 5, 6) -> horizon-major
        x = (w - self.in_mean) / self.in_std
        if self.body_name == "gru":
            z = self.body(x)[0][:, -1]
        elif self.body_name == "tcn":
            z = self.body(x.transpose(1, 2))[..., -1]
        elif self.body_name == "transformer":
            b, h, f = x.shape
            tok = self.embed(x.reshape(b, h // self.patch, self.patch * f)) + self.pos
            z = self.body(tok).flatten(1)
        else:
            z = self.body(x)
        return base + self.head(torch.cat([z, base / self.out_std], -1)) * self.out_std


LEARNED = {
    "nlinear": ("nlinear", "none"),
    "dlinear": ("dlinear", "none"),
    "cv+linear": ("linear", "cv"),
    "cv+gru": ("gru", "cv"),
    "cv+tcn": ("tcn", "cv"),
    "cv+transformer": ("transformer", "cv"),
    "hybrid_ar+linear": ("linear", "ar"),
    "hybrid_ar+gru": ("gru", "ar"),
    "hybrid_ar+mlp": ("mlp", "ar"),
}


def base_of(kind, w_long, valid):
    if kind == "cv":
        return const_vel(w_long, valid)
    if kind == "ar":
        return sliding_ar(w_long, valid)
    return torch.zeros(w_long.shape[0], 30, device=DEV)


def batched(fn, d, e, t, length, chunk=1024):
    out = []
    with torch.no_grad():
        for i in range(0, e.numel(), chunk):
            w, v = windows(d, e[i : i + chunk], t[i : i + chunk], length)
            out.append(fn(w, v))
    return torch.cat(out)


def train_net(name, body, base, tr, va, train_envs):
    """Train on the environments ``train_envs`` (bool mask) of ``tr``, validate on the samples ``va``."""
    torch.manual_seed(args.seed)
    model = Net(body, args.history, base=base).to(DEV)
    e, t = samples(tr, args.train_stride)
    keep = train_envs[e]
    e, t = e[keep], t[keep]
    ve, vt = va
    long = max(args.history, args.ar_window)
    print(f"[cmp] {name}: precompute base ({base}) for {e.numel()} train samples", flush=True)
    b_tr = batched(lambda w, v: base_of(base, w, v), tr, e, t, long)
    b_va = batched(lambda w, v: base_of(base, w, v), tr, ve, vt, long)
    y_tr = tr["targets"][e, t]
    f = tr["feats"][tr["usable"] & train_envs[:, None]]
    model.in_mean.copy_(f.mean(0))
    model.in_std.copy_(f.std(0).clamp_min(1e-4))
    model.out_std.copy_((y_tr - b_tr).std(0).clamp_min(1e-4))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(e.numel(), device=DEV)
        tot = 0.0
        for i in range(0, perm.numel(), 1024):
            bi = perm[i : i + 1024]
            w, _ = windows(tr, e[bi], t[bi], args.history)
            loss = (((model(w, b_tr[bi]) - y_tr[bi]) / model.out_std) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * bi.numel()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, ve.numel(), 2048):
                w, _ = windows(tr, ve[i : i + 2048], vt[i : i + 2048], args.history)
                p = model(w, b_va[i : i + 2048])
                vl += (((p - tr["targets"][ve[i : i + 2048], vt[i : i + 2048]]) / model.out_std) ** 2).sum().item()
        print(
            f"[cmp] {name} epoch {ep + 1}/{args.epochs} train {tot / perm.numel():.4f} val {vl / ve.numel() / 30:.4f}",
            flush=True,
        )
    model.eval()

    def fn(w_long, valid):
        return model(w_long[:, -args.history :], base_of(base, w_long, valid))

    return fn


def mlp_fn(paths):
    from drone_grasp_rl.tasks.grasp.mdp.base_motion import BaseMotionPredictor

    models = []
    for p in paths:
        state = torch.load(p, map_location=DEV, weights_only=False)
        m = BaseMotionPredictor(**state["config"]).to(DEV)
        m.load_state_dict(state["model"])
        m.eval()
        models.append(m)
    hist = models[0].history

    def fn(w_long, valid, std_out=None):
        outs = torch.stack([m(w_long[:, -hist:]) for m in models])
        if std_out is not None:
            std_out.append(outs.std(0) if len(models) > 1 else torch.zeros_like(outs[0]))
        return outs.mean(0)

    return fn


# ---------------------------------------------------------------- metrics


def metrics(pred, tgt):
    """Per lead and axis (roll, pitch, yaw), and position RMSE [mm] per lead."""
    res = {}
    for j, h in enumerate(HORIZONS):
        for a, ax in enumerate(AXES):
            k = 6 * j + 3 + a
            p, y = pred[:, k] / 5.0 * 57.2958, tgt[:, k] / 5.0 * 57.2958
            err = p - y
            rmse = err.pow(2).mean().sqrt().item()
            rz = y.pow(2).mean().sqrt().item()
            big = y.abs() > 0.1 * y.std()
            res[f"{ax}@{h}"] = {
                "rmse_deg": rmse,
                "skill": 1 - rmse / max(rz, 1e-12),
                "p99_deg": torch.quantile(err.abs()[:200000], 0.99).item(),
                "amp_ratio": (p.std() / y.std().clamp_min(1e-12)).item(),
                "sign_err": (torch.sign(p[big]) != torch.sign(y[big])).float().mean().item() if big.any() else 0.0,
            }
        e = (pred[:, 6 * j : 6 * j + 3] - tgt[:, 6 * j : 6 * j + 3]) / 5.0
        res[f"pos@{h}"] = {"rmse_mm": e.pow(2).sum(1).mean().sqrt().item() * 1000}
    return res


def gpu_time(fn, d, n=1024, reps=20):
    e, t = samples(d, 1)
    idx = torch.randperm(e.numel(), device=DEV)[:n]
    w, v = windows(d, e[idx], t[idx], max(args.history, args.ar_window))
    with torch.no_grad():
        for _ in range(3):
            fn(w, v)
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(w, v)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    return sorted(ts)[reps // 2] * 1000


def main():
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    full = load(args.train)
    n = full["feats"].shape[0]
    env_ids = torch.arange(n, device=DEV)
    val_mask = env_ids % args.val_every == 0
    n_sine = torch.load(args.train[0])["features"].shape[0]
    tests = {"sine_test": subset(full, val_mask & (env_ids < n_sine))}
    for spec in args.test:
        name, path = spec.split("=")
        tests[name] = load([path], args.test_min_history)
        for g in args.amplify:
            tests[f"{name}_x{g:g}"] = scaled(tests[name], g)
    long = max(args.history, args.ar_window)
    names = [
        "persistence",
        "const_vel",
        "const_acc",
        "sliding_ar",
        "rls_ar",
        "harmonic",
        *LEARNED,
        "mlp_ensemble",
        "mlp_single",
        *[s.split("=")[0] for s in args.extra_mlp],
    ]
    if args.models:
        names = [m for m in names if m in args.models]
    fns = {
        "persistence": persistence,
        "const_vel": const_vel,
        "const_acc": const_acc,
        "sliding_ar": sliding_ar,
        "harmonic": harmonic,
    }
    if "mlp_ensemble" in names:
        fns["mlp_ensemble"] = mlp_fn(args.ensemble)
    if "mlp_single" in names:
        fns["mlp_single"] = mlp_fn(args.ensemble[:1])
    for s in args.extra_mlp:
        k, p = s.split("=")
        if k in names and Path(p).exists():
            fns[k] = mlp_fn([p])
    for name in LEARNED:
        if name in names:
            body, base = LEARNED[name]
            ve, vt = samples(full, args.test_stride)
            keep = val_mask[ve]
            fns[name] = train_net(name, body, base, full, (ve[keep], vt[keep]), ~val_mask)
    results, timing = {}, {}
    for tname, d in tests.items():
        e, t = samples(d, args.test_stride)
        tgt = d["targets"][e, t]
        print(f"[cmp] test {tname}: {e.numel()} samples", flush=True)
        results[tname] = {}
        for name in names:
            if name == "rls_ar":
                envs = torch.unique(e)
                mask = torch.zeros_like(d["usable"])
                mask[e, t] = True
                fc = rls_forecasts(d, envs, mask[envs])
                remap = torch.full((d["feats"].shape[0],), -1, dtype=torch.long, device=DEV)
                remap[envs] = torch.arange(envs.numel(), device=DEV)
                pred = fc[remap[e], t]
            elif name in fns:
                if name == "mlp_ensemble":
                    stds = []
                    pred = batched(lambda w, v, s=stds, f=fns[name]: f(w, v, s), d, e, t, long)
                    std = torch.cat(stds)
                    err = (pred - tgt).abs()
                    results[tname]["ensemble_spread"] = {
                        f"{h}": {
                            "mean_std_deg": (std[:, 6 * j + 3 : 6 * j + 6] / 5 * 57.2958).mean().item(),
                            "rmse_deg": (err[:, 6 * j + 3 : 6 * j + 6] / 5 * 57.2958).pow(2).mean().sqrt().item(),
                            "within_2std": (err[:, 6 * j + 3 : 6 * j + 6] < 2 * std[:, 6 * j + 3 : 6 * j + 6])
                            .float()
                            .mean()
                            .item(),
                            # spread scale that puts 95 % of the errors within 2 (scaled) std
                            "scale_for_95": (
                                (err[:, 6 * j + 3 : 6 * j + 6] / std[:, 6 * j + 3 : 6 * j + 6].clamp_min(1e-9))
                                .flatten()
                                .quantile(0.95)
                                / 2
                            ).item(),
                        }
                        for j, h in enumerate(HORIZONS)
                    }
                else:
                    pred = batched(fns[name], d, e, t, long)
            else:
                continue
            results[tname][name] = metrics(pred, tgt)
            r = results[tname][name]
            print(
                f"[cmp]   {name:18s} skill roll/pitch/yaw @0.3 s "
                f"{r['roll@0.3']['skill']:+.2f} {r['pitch@0.3']['skill']:+.2f} {r['yaw@0.3']['skill']:+.2f}"
                f" | @1.0 s {r['roll@1.0']['skill']:+.2f} {r['pitch@1.0']['skill']:+.2f} {r['yaw@1.0']['skill']:+.2f}",
                flush=True,
            )
    d = tests["sine_test"]
    for name in names:
        if name == "rls_ar":
            # one RLS step (update + 1 s forecast) for 1024 envs, measured as the per-step loop body
            dd = tests[list(tests)[1]] if len(tests) > 1 else d
            envs = torch.arange(min(1024, dd["feats"].shape[0]), device=DEV)
            mask = torch.zeros(envs.numel(), 40, dtype=torch.bool, device=DEV)
            mask[:, -1] = True
            sub = {k: v[envs][:, :40] for k, v in dd.items()}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rls_forecasts(sub, torch.arange(envs.numel(), device=DEV), mask)
            torch.cuda.synchronize()
            timing[name] = (time.perf_counter() - t0) * 1000 / 40
        elif name in fns:
            timing[name] = gpu_time(fns[name], d)
    results["gpu_ms_1024_envs"] = timing
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    print(f"[cmp] wrote {out_dir / 'results.json'}")
    write_summary(results, names, out_dir / "summary.md")


def write_summary(results, names, path):
    lines = ["# Base-motion predictor comparison", ""]
    lines.append("Skill = 1 - RMSE / RMSE(persistence) per axis (higher is better, 0 = no better than holding still).")
    lines.append("GPU time: one prediction for 1024 environments [ms] (measured while RL training shared the GPU).")
    lines.append("")
    for tname, res in results.items():
        if tname == "gpu_ms_1024_envs":
            continue
        lines += [
            f"## {tname}",
            "",
            "| model | "
            + " | ".join(f"{a} {h}s" for h in (0.3, 1.0) for a in AXES)
            + " | mean skill (all leads, roll+pitch) | amp ratio roll@1.0 | sign err roll@0.3 | GPU ms |",
            "|---|" + "---|" * 10,
        ]
        for name in names:
            if name not in res:
                continue
            r = res[name]
            mean_skill = sum(r[f"{a}@{h}"]["skill"] for a in ("roll", "pitch") for h in HORIZONS) / (2 * len(HORIZONS))
            cells = [f"{r[f'{a}@{h}']['skill']:+.2f}" for h in (0.3, 1.0) for a in AXES]
            gm = results.get("gpu_ms_1024_envs", {}).get(name)
            gms = f"{gm:.2f}" if gm is not None else "-"
            lines.append(
                f"| {name} | " + " | ".join(cells) + f" | {mean_skill:+.3f} | {r['roll@1.0']['amp_ratio']:.2f}"
                f" | {r['roll@0.3']['sign_err']:.2f} | {gms} |"
            )
        if "ensemble_spread" in res:
            lines += [
                "",
                "Ensemble spread (angles): "
                + ", ".join(
                    f"{h} s: std {v['mean_std_deg']:.3f} deg vs RMSE {v['rmse_deg']:.3f} deg,"
                    f" within 2 std {v['within_2std']:.2f}, scale for 95 % {v.get('scale_for_95', float('nan')):.1f}"
                    for h, v in res["ensemble_spread"].items()
                ),
            ]
        lines.append("")
    path.write_text("\n".join(lines))
    print(f"[cmp] wrote {path}")


if __name__ == "__main__":
    main()
