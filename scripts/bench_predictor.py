"""Offline benchmark of the v2 base predictor slot (design tex, "베이스 예측기 슬롯": pick by an offline benchmark).

No simulator: the base follows the task's own motion generator (``mdp/base_motion.py``, no ramp, as with the warm
start), measured as the L1 motion-capture model of ``mdp/sensors.py`` (delay U(5, 25) ms, position noise
U(0.2, 1) mm and rotation noise U(0.02, 0.1) deg per env, white). For each env the history ends at a random time
``t0``; every method predicts the base pose at ``t0 + tau`` and we score the error of the quantity the policy uses,
a hovering drone point (0.55, 0, 0.75) m in the zero-pose base frame expressed in the predicted base frame
(decomposed prediction with the drone held: the drone part is exact here, so this is the base part alone).

Methods: hold (the newest measurement), constant velocity (last interval), and online AR (``mdp/predictor.py``) over
a grid of interval, order and window. The newest measurement is ``delay`` old; all methods read the future at
``tau + 15 ms`` (the nominal latency). Motion sets: training levels C1-C3 (2-3 sines per axis in the level band) and
single-sine evaluation cells. Prints RMSE [mm] per tau and the fit time for 4096 envs x 6 channels.

    uv run --no-sync python scripts/bench_predictor.py [--envs 2048] [--device cuda]
"""

import argparse
import itertools
import math
import time

import torch

from drone_grasp_rl.tasks.grasp_v2.mdp import curriculum as cur
from drone_grasp_rl.tasks.grasp_v2.mdp.base_motion import LevelSineMotion
from drone_grasp_rl.tasks.grasp_v2.mdp.predictor import OnlineAR, at_offsets

DT = 1.0 / 30.0
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
LAG_NOMINAL = 0.015
DRONE = (0.55, 0.0, 0.75)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--envs", type=int, default=2048)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--strides", type=int, nargs="+", default=[2, 3, 4], help="policy steps per predictor sample")
parser.add_argument("--orders", type=int, nargs="+", default=[6, 8, 12])
parser.add_argument("--windows", type=float, nargs="+", default=[2.0, 3.0, 5.0], help="fit window [s]")
parser.add_argument(
    "--clamp",
    type=float,
    default=None,
    help="OnlineAR clamp (the predictor slot uses 0.5 from 2026-12-25); default off",
)
args = parser.parse_args()
STRIDES, ORDERS, WINDOWS_S = tuple(args.strides), tuple(args.orders), tuple(args.windows)


def rot_zyx(rpy: torch.Tensor) -> torch.Tensor:
    """(..., 3) roll, pitch, yaw -> (..., 3, 3) = Rz(yaw) Ry(pitch) Rx(roll) (the sim platform's joint order)."""
    r, p, y = rpy.unbind(-1)
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    return torch.stack(
        [
            torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
            torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
            torch.stack([-sp, cp * sr, cp * cr], -1),
        ],
        -2,
    )


def drone_in_base(pose: torch.Tensor) -> torch.Tensor:
    """(..., 6) base pose -> (..., 3) drone point in that base frame."""
    d = torch.tensor(DRONE, device=pose.device)
    return (rot_zyx(pose[..., 3:]).transpose(-1, -2) @ (d - pose[..., :3])[..., None])[..., 0]


def motion_set(name: str, n: int, dev) -> LevelSineMotion:
    m = LevelSineMotion(n, dev, ramp_time=0.0)
    ids = torch.arange(n, device=dev)
    if name.startswith("C"):
        m.reset(ids, torch.full((n,), int(name[1]), dtype=torch.long, device=dev), ramp_in=False)
        return m
    amp_name, f = name.split("@")
    level = {"small": 1, "mid": 2, "big": 3}[amp_name]
    m.a.zero_()
    m.a[:, :, 0] = torch.tensor(cur.BASE_AMPLITUDE[level], device=dev)
    m.w.zero_()
    m.w[:, :, 0] = 2.0 * math.pi * float(f)
    m.phase[:, :, 0] = 2.0 * math.pi * torch.rand(n, 6, device=dev)
    return m


def main():
    torch.manual_seed(args.seed)
    dev, n = args.device, args.envs
    max_len = (max(int(round(w / (s * DT))) for w in WINDOWS_S for s in STRIDES) - 1) * max(STRIDES) + 1
    sets = ["C1", "C2", "C3", "small@1.0", "mid@0.5", "mid@1.0", "big@0.5", "big@1.0", "mid@2.0"]
    taus = torch.tensor(TAUS, device=dev)
    for name in sets:
        m = motion_set(name, n, dev)
        t0 = 5.0 + 20.0 * torch.rand(n, device=dev)
        delay = 0.005 + 0.020 * torch.rand(n, device=dev)
        s_pos = 0.0002 + 0.0008 * torch.rand(n, device=dev)
        s_rot = math.radians(0.02) + math.radians(0.08) * torch.rand(n, device=dev)
        # measured history at the policy rate, oldest first: (n, max_len, 6)
        k = torch.arange(max_len - 1, -1, -1, device=dev, dtype=torch.float32)
        hist = torch.stack([m.pose(t0 - kk * DT - delay) for kk in k], dim=1)
        noise = torch.randn_like(hist)
        noise[..., :3] *= s_pos[:, None, None]
        noise[..., 3:] *= s_rot[:, None, None]
        hist = hist + noise
        truth = drone_in_base(torch.stack([m.pose(t0 + tau) for tau in taus], dim=1))  # (n, J, 3)

        def score(pred_pose, truth=truth):  # (n, J, 6) -> RMSE per tau [mm]
            err = (drone_in_base(pred_pose) - truth).norm(dim=-1)
            return (err.square().mean(0).sqrt() * 1000).tolist()

        rows = [("hold", score(hist[:, -1:, :].expand(-1, len(TAUS), -1)))]
        for stride in STRIDES:
            vel = (hist[:, -1] - hist[:, -1 - stride]) / (stride * DT)
            pred = hist[:, -1:, :] + vel[:, None, :] * (taus[None, :, None] + LAG_NOMINAL)
            rows.append((f"const vel ({stride * DT * 1000:.0f} ms)", score(pred)))
        best = None
        for stride, order, win_s in itertools.product(STRIDES, ORDERS, WINDOWS_S):
            window = int(round(win_s / (stride * DT)))
            if window <= order + 4:
                continue
            ar = OnlineAR(n * 6, order, window, stride, device=dev, clamp=args.clamp)
            seq_hist = hist[:, -ar.length :, :].permute(0, 2, 1).reshape(n * 6, ar.length)
            ar.reset(torch.arange(n * 6, device=dev), seq_hist)
            steps = int(math.ceil((max(TAUS) + LAG_NOMINAL) / (stride * DT))) + 1
            seq = ar.predict(steps)
            pred = at_offsets(seq, (taus + LAG_NOMINAL) / (stride * DT)).reshape(n, 6, -1).permute(0, 2, 1)
            r = score(pred)
            label = f"AR({order}) {1 / (stride * DT):.1f} Hz {win_s:.0f} s"
            rows.append((label, r))
            if best is None or r[4] < best[1][4]:
                best = (label, r)
        print(f"\n== {name}: drone point error in the predicted base frame, RMSE [mm] at tau [s]")
        print(f"{'method':26s}" + "".join(f"{t:>8.2f}" for t in TAUS))
        for label, r in rows:
            mark = " <" if best is not None and label == best[0] else ""
            print(f"{label:26s}" + "".join(f"{x:8.1f}" for x in r) + mark)

    # fit + roll-out time at the training size (one call per policy step)
    s = 4096 * 6
    ar = OnlineAR(s, 8, 30, 3, device=dev)
    ar.reset(torch.arange(s, device=dev), torch.randn(s, ar.length, device=dev))
    for _ in range(3):
        ar.predict(16)
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        ar.predict(16)
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 20 * 1000
    print(f"\nfit + 16-step roll-out, 4096 envs x 6 channels, AR(8) window 30: {ms:.2f} ms")


if __name__ == "__main__":
    main()
