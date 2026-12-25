# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Side-by-side table of ``scripts/eval_v2.py`` results (gate 1: teacher vs (3), (3+), (3R); ablations).

Each argument is ``label=folder`` (an ``outputs/eval/<name>`` folder with ``cells.csv``) or a folder alone (its name is
the label). Columns: success on the still cell, the mean over the seen moving cells, over the slow cells (0.2 and
0.5 Hz, which the arm can follow at every amplitude), over the fast seen cells (1.0 and 1.5 Hz), and over the unseen
2 Hz cells; e_close [cm]: the distance when the closing ends (``close_end_error_mm``, median per cell) averaged over
the cells the arm can follow (``--joint_acc``: at 9 rad/s^2, the main setting, the nine cells 0.2 and 0.5 Hz at every
amplitude, small 1.0 and 1.5 Hz, mid 1.0 Hz; at 6 rad/s^2 the seven without small 1.5 and mid 1.0 Hz; from the hold map
of ``scripts/hold_feasibility.py``, at least 50 % of the time within 12 mm; failed closings in the other cells end
0.2-0.3 m away and would swamp it); then per amplitude the 0.2 / 0.5 / 1.0 / 1.5 / 2.0 Hz rates, and the three most
frequent failure ends.
``--markdown`` prints a Markdown table (for the plan and the paper notes). No simulator.

    uv run --no-sync python scripts/compare_evals.py \
        "(3+)=outputs/eval/tune/mpc_grasp_stab-yaw/confirm_best_s2*" "teacher f=outputs/eval/v2_teacher_f"
"""

import argparse
import csv
import glob
import json
import os

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("runs", nargs="+", help="label=folder or folder (glob allowed in the folder)")
parser.add_argument("--markdown", action="store_true")
parser.add_argument(
    "--joint_acc", type=float, default=9.0, choices=(6.0, 9.0), help="joint acceleration limit [rad/s^2] of the runs"
)
args = parser.parse_args()

SLOW, FAST, UNSEEN = (0.2, 0.5), (1.0, 1.5), (2.0,)
FOLLOWABLE = {("small", 0.2), ("small", 0.5), ("small", 1.0), ("mid", 0.2), ("mid", 0.5), ("big", 0.2), ("big", 0.5)}
if args.joint_acc == 9.0:
    FOLLOWABLE |= {("small", 1.5), ("mid", 1.0)}


def load(folder: str) -> list[dict]:
    hits = sorted(glob.glob(folder))
    if not hits:
        raise SystemExit(f"no folder {folder}")
    with open(os.path.join(hits[0], "cells.csv")) as fh:
        return list(csv.DictReader(fh))


def mean(rows, freqs) -> float:
    sel = [float(r["success_rate"]) for r in rows if r["amplitude"] != "still" and float(r["freq_hz"]) in freqs]
    return sum(sel) / len(sel) * 100 if sel else float("nan")


def e_close(rows) -> float:
    sel = [float(r["close_end_error_mm"]) for r in rows if (r["amplitude"], float(r["freq_hz"])) in FOLLOWABLE]
    sel = [v for v in sel if v == v]  # cells without a closed episode give nan
    return sum(sel) / len(sel) / 10 if sel else float("nan")


def main():
    table = []
    for spec in args.runs:
        label, folder = spec.split("=", 1) if "=" in spec else (os.path.basename(spec.rstrip("/")), spec)
        rows = load(folder)
        still = [float(r["success_rate"]) * 100 for r in rows if r["amplitude"] == "still"]
        ends: dict[str, int] = {}
        for r in rows:
            for k, v in json.loads(r["ends"]).items():
                ends[k] = ends.get(k, 0) + v
        top = ", ".join(f"{k} {v}" for k, v in sorted(ends.items(), key=lambda x: -x[1])[:3])
        per_amp = {}
        for a in ("small", "mid", "big"):
            per_amp[a] = " / ".join(f"{float(r['success_rate']) * 100:.0f}" for r in rows if r["amplitude"] == a)
        table.append(
            {
                "label": label,
                "still": still[0] if still else float("nan"),
                "seen": mean(rows, SLOW + FAST),
                "slow": mean(rows, SLOW),
                "fast": mean(rows, FAST),
                "unseen": mean(rows, UNSEEN),
                "e_close": e_close(rows),
                **per_amp,
                "ends": top,
            }
        )
    cols = ("label", "still", "seen", "slow", "fast", "unseen", "e_close", "small", "mid", "big", "ends")
    if args.markdown:
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for t in table:
            print(
                "| "
                + " | ".join(
                    f"{t[c]:.2f}" if c == "e_close" else f"{t[c]:.1f}" if isinstance(t[c], float) else str(t[c])
                    for c in cols
                )
                + " |"
            )
        return
    print(
        f"{'':16s} {'still':>6s} {'seen':>6s} {'slow':>6s} {'fast':>6s} {'2 Hz':>6s} {'e_cl cm':>7s}"
        "   small / mid / big (0.2-2.0 Hz)"
    )
    for t in table:
        print(
            f"{t['label'][:16]:16s} {t['still']:6.1f} {t['seen']:6.1f} {t['slow']:6.1f} {t['fast']:6.1f} "
            f"{t['unseen']:6.1f} {t['e_close']:7.2f}   {t['small']} | {t['mid']} | {t['big']}   ({t['ends']})"
        )


if __name__ == "__main__":
    main()
