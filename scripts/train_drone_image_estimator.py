"""Train the image drone estimator (``image_estimator.DroneImageEstimator``) on frames from
``eval_policy.py --collect_images``: wrist RGB-D -> grasp point in the camera frame, its std, drone in view.

Supervised, with the image student's camera noise (``camera.augment_rgbd``) at a random level in [0, 1] per batch
(``--clean_fraction`` of the batches without noise).
Loss: Gaussian negative log likelihood of the position (frames with the grasp point in the image) + binary cross
entropy of "grasp point in the image". Reports the position error by distance on the held-out files.

Usage (from the repository root, no simulator needed):

    uv run --extra isaacsim python scripts/train_drone_image_estimator.py \\
        --data outputs/drone_image/train/*.npz --val outputs/drone_image/val/*.npz --out outputs/drone_image/est.pt
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_grasp_rl.tasks.grasp.config.ur5.camera import (  # noqa: E402
    IMAGE_DEPTH_MAX,
    IMAGE_STUDENT_HEIGHT,
    IMAGE_STUDENT_WIDTH,
    WRIST_CAMERA_INTRINSICS,
    augment_rgbd,
)
from drone_grasp_rl.tasks.grasp.config.ur5.image_estimator import DroneImageEstimator  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--val", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--max_noise", type=float, default=1.0, help="Largest camera noise level sampled per batch.")
ap.add_argument("--clean_fraction", type=float, default=0.3, help="Fraction of batches without camera noise.")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

DEV = "cuda"
SCALE = IMAGE_STUDENT_WIDTH / 640.0  # the student image is the 640x480 view downsampled


def load(files):
    rgb, depth, label = [], [], []
    for f in files:
        d = np.load(f)
        rgb.append(d["rgb"])
        depth.append(d["depth"])
        label.append(d["label"])
    return (
        torch.from_numpy(np.concatenate(rgb)),
        torch.from_numpy(np.concatenate(depth)),
        torch.from_numpy(np.concatenate(label)),
    )


def in_view(p):
    """Grasp point (N, 3) in front of the camera and inside the image."""
    k = WRIST_CAMERA_INTRINSICS
    z = p[:, 2].clamp(min=1e-3)
    u = (k["fx"] * p[:, 0] / z + k["cx"]) * SCALE
    v = (k["fy"] * p[:, 1] / z + k["cy"]) * SCALE
    return (p[:, 2] > 0.02) & (u >= 0) & (u < IMAGE_STUDENT_WIDTH) & (v >= 0) & (v < IMAGE_STUDENT_HEIGHT)


def batch_images(rgb, depth, idx, level):
    img = torch.cat(
        [rgb[idx].to(DEV).float() / 255.0, (depth[idx].to(DEV).float() / 1000.0 / IMAGE_DEPTH_MAX)[:, None]], dim=1
    )
    if level > 0.0:
        n = len(idx)
        photo = 1.0 + torch.empty(n, 4, device=DEV).uniform_(-0.3, 0.3) * level
        gain = 1.0 + torch.empty(n, 3, device=DEV).uniform_(-0.1, 0.1) * level
        img = augment_rgbd(img, photo, gain, level)
    return img


def main():
    torch.manual_seed(args.seed)
    rgb, depth, label = load(args.data)
    vrgb, vdepth, vlabel = load(args.val)
    print(f"[est] train {len(label)} frames, val {len(vlabel)} frames")
    vis = in_view(label[:, :3])
    print(f"[est] grasp point in view: train {100 * vis.float().mean():.1f}%")
    model = DroneImageEstimator().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(label) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(label))
        tot = 0.0
        for b in range(len(label) // args.batch):
            idx = perm[b * args.batch : (b + 1) * args.batch]
            # clean frames too (the image student runs at noise level 0 until its curriculum raises it)
            level = 0.0 if float(torch.rand(())) < args.clean_fraction else float(torch.rand(()) * args.max_noise)
            img = batch_images(rgb, depth, idx, level)
            y = label[idx].to(DEV)
            target, view = y[:, :3], in_view(y[:, :3])
            pos, std, logit = model(img)
            nll = (((pos - target) / std) ** 2 / 2 + std.log()).sum(-1)
            loss = (nll * view).sum() / view.sum().clamp(min=1) + F.binary_cross_entropy_with_logits(
                logit, view.float()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"[est] epoch {epoch} loss {tot / (b + 1):.3f} ({time.time() - t0:.0f} s)")
        evaluate(model, vrgb, vdepth, vlabel)
    torch.save({"model": model.state_dict()}, args.out)
    print(f"[est] saved {args.out}")
    for level in (0.5, 1.0):
        print(f"[est] val at camera noise level {level}:")
        evaluate(model, vrgb, vdepth, vlabel, level)


@torch.no_grad()
def evaluate(model, rgb, depth, label, level=0.0):
    model.eval()
    out = []
    for b in range(0, len(label), 512):
        idx = torch.arange(b, min(b + 512, len(label)))
        pos, std, logit = model(batch_images(rgb, depth, idx, level))
        out.append(torch.cat([pos, std, logit[:, None]], -1).cpu())
    out = torch.cat(out)
    target, view, dist, phase = label[:, :3], in_view(label[:, :3]), label[:, 9], label[:, 10]
    err = (out[:, :3] - target).norm(dim=-1)
    pred_view = out[:, 6] > 0
    print(
        f"[est]   in-view accuracy {100 * (pred_view == view).float().mean():.1f}% "
        f"(in view {100 * view.float().mean():.1f}%)"
    )
    approach = phase == 0
    for name, sel in (
        ("approach >30 cm", approach & (dist >= 0.30)),
        ("approach 15-30 cm", approach & (dist >= 0.15) & (dist < 0.30)),
        ("approach 5-15 cm", approach & (dist >= 0.05) & (dist < 0.15)),
        ("approach <5 cm", approach & (dist < 0.05)),
        ("holding", phase != 0),
    ):
        sel = sel & view
        if sel.any():
            e, s = err[sel], out[sel, 3:6].norm(dim=-1)
            print(
                f"[est]   {name:18s} ({int(sel.sum()):6d}): error median {1000 * e.median():5.1f} mm, 90th "
                f"{1000 * e.quantile(0.9):5.1f} mm; predicted std median {1000 * s.median():5.1f} mm"
            )


if __name__ == "__main__":
    main()
