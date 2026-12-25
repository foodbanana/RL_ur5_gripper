# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the grasp quality network Q of M (``tasks/grasp_v2/quality.py``) on recorded close moments.

Data: ``eval_v2 --controller mpc_grasp_explore --record_close <dir>/s<seed>.npz`` (one file per seed). The last
``--test_seeds`` files are held out; of the rest, 10 % of the samples are the validation set for early stopping.
Reports the held-out AUC and Brier score of Q next to single-number scores a hand rule would use (the distance now,
the predicted distance when the fingers arrive), the calibration in ten bins, and the AUC per close mode of the data
(the (3+) rule / random moments). No simulator.

Usage:

    uv run --no-sync python scripts/train_grasp_quality.py --data outputs/grasp_quality/v2 \
        --out src/drone_grasp_rl/tasks/grasp_v2/data/grasp_quality_v2.pt

v2 data (2026-12-25): ``eval_v2 --controller mpc_grasp_explore --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --grid train
--envs_per_cell 192 --seed 101..112 --record_close outputs/grasp_quality/v2/s<seed>.npz`` (option (a) on, as the
students run; v1 had ``--arm stabilize=False``).
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

import drone_grasp_rl.tasks.grasp_v2.mdp  # noqa: F401  (first: mdp -> memory -> quality, else a circular import)
from drone_grasp_rl.tasks.grasp_v2.quality import FEATURE_NAMES, N_FEATURES, QualityNet

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--data", required=True, help="folder of s<seed>.npz files")
parser.add_argument("--out", required=True, help="checkpoint path (.pt)")
parser.add_argument("--test_seeds", type=int, default=2)
parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
parser.add_argument("--epochs", type=int, default=300)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--batch", type=int, default=512)
parser.add_argument("--patience", type=int, default=30)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

T_ARRIVE = 1.1
"""[s] the fingers rest on the waist about this long after the close command (problem setup)."""


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties averaged)."""
    pos, neg = y > 0.5, y <= 0.5
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = score.argsort(kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def load(files):
    xs, ys, modes = [], [], []
    for f in files:
        d = np.load(f)
        xs.append(d["features"])
        ys.append(d["success"])
        modes.append(d["rand_mode"] if "rand_mode" in d.files else np.zeros(len(d["success"])))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32), np.concatenate(modes)


def main():
    files = sorted(glob.glob(os.path.join(args.data, "s*.npz")), key=lambda f: int(os.path.basename(f)[1:-4]))
    if len(files) <= args.test_seeds:
        raise SystemExit(f"need more than {args.test_seeds} seed files in {args.data}")
    x_tr, y_tr, _ = load(files[: -args.test_seeds])
    x_te, y_te, m_te = load(files[-args.test_seeds :])
    if x_tr.shape[1] != N_FEATURES:
        raise SystemExit(f"data has {x_tr.shape[1]} features, quality.py {N_FEATURES}")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(y_tr))
    n_val = len(y_tr) // 10
    va, tr = perm[:n_val], perm[n_val:]
    torch.manual_seed(args.seed)
    net = QualityNet(N_FEATURES, tuple(args.hidden))
    xt = torch.from_numpy(x_tr[tr])
    net.mean.copy_(xt.mean(0))
    net.std.copy_(xt.std(0).clamp(min=1e-4))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lossf = torch.nn.BCEWithLogitsLoss()
    yt = torch.from_numpy(y_tr[tr])
    xv, yv = torch.from_numpy(x_tr[va]), torch.from_numpy(y_tr[va])
    best, best_state, wait, epochs = float("inf"), None, 0, 0
    for _ep in range(args.epochs):
        epochs += 1
        net.train()
        idx = torch.randperm(len(yt))
        for i in range(0, len(idx), args.batch):
            b = idx[i : i + args.batch]
            opt.zero_grad()
            loss = lossf(net(xt[b]), yt[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lv = float(lossf(net(xv), yv))
        if lv < best - 1e-4:
            best, best_state, wait = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        p = net.prob(torch.from_numpy(x_te)).numpy()
    # single-number scores a hand rule would use (higher = more likely to succeed)
    f = {name: i for i, name in enumerate(FEATURE_NAMES)}
    e_now = np.linalg.norm(x_te[:, [f["e_x"], f["e_y"], f["e_z"]]], axis=1)
    k = int(round(T_ARRIVE / 0.1))
    e_arr = np.linalg.norm(x_te[:, [f[f"pred_{k}_{c}"] for c in "xyz"]], axis=1)
    lag = np.linalg.norm(x_te[:, [f["lag_x"], f["lag_y"], f["lag_z"]]], axis=1)
    e_arr_tcp = np.linalg.norm(
        x_te[:, [f[f"pred_{k}_{c}"] for c in "xyz"]] - x_te[:, [f["lag_x"], f["lag_y"], f["lag_z"]]], axis=1
    )
    res = {
        "train_samples": int(len(tr)),
        "val_samples": int(n_val),
        "test_samples": int(len(y_te)),
        "test_files": [os.path.basename(x) for x in files[-args.test_seeds :]],
        "test_success_rate": float(y_te.mean()),
        "epochs": epochs,
        "val_bce": best,
        "auc_q": auc(p, y_te),
        "brier_q": float(np.mean((p - y_te) ** 2)),
        "brier_const": float(np.mean((y_te.mean() - y_te) ** 2)),
        "auc_dist_now": auc(-e_now, y_te),
        "auc_dist_arrival": auc(-e_arr, y_te),
        "auc_dist_arrival_target": auc(-e_arr_tcp, y_te),
        "auc_lag": auc(-lag, y_te),
        "auc_q_rule_mode": auc(p[m_te < 0.5], y_te[m_te < 0.5]),
        "auc_q_random_mode": auc(p[m_te > 0.5], y_te[m_te > 0.5]),
    }
    bins = np.clip((p * 10).astype(int), 0, 9)
    res["calibration"] = [
        {
            "bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}",
            "n": int((bins == b).sum()),
            "success": float(y_te[bins == b].mean()),
        }
        for b in range(10)
        if (bins == b).sum() > 0
    ]
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "n_in": N_FEATURES,
            "hidden": list(args.hidden),
            "state_dict": net.state_dict(),
            "feature_names": FEATURE_NAMES,
            "metrics": res,
            "data": os.path.relpath(args.data),
        },
        args.out,
    )
    with open(os.path.splitext(args.out)[0] + "_metrics.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
