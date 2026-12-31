"""Draw the two v2 overview figures as the system stands after training (2026-12-31).

Writes next to this file, leaving the 12-21 drafts (``v2_whole_structure.png``,
``whole_training_pipeline_example_v2.png``) untouched:

- ``v2_whole_structure_final.png``: one episode, step by step, and what happens inside every policy step
- ``whole_training_pipeline_v2_final.png``: inputs, teacher, predictor slot, student distillation, evaluation

Usage (any Python with matplotlib): ``python docs/pipeline_block_diagram/v2/draw_v2_final.py``
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Sans"

INK = "#1f2547"
MUTED = "#5d6382"
PANEL = "#e8eaf4"
EDGE = "#a9aed1"
BG = "#f4f5fa"
RED = "#d04a43"
GREEN = "#2f8f3a"
BLUE = "#3b78c8"
PURPLE = "#7b68d0"
TEAL = "#1f7a6d"
ORANGE = "#d9822b"
GREY = "#8c93a8"


# ---------------------------------------------------------------- helpers
def box(ax, x, y, w, h, fc=PANEL, ec=EDGE, lw=2.0, ls="-", r=0.18, z=1):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    )


def text(ax, x, y, s, size=10, color=INK, weight="normal", ha="center", va="center", style="normal", z=5, ls=1.35):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, style=style, zorder=z, linespacing=ls)


def arrow(ax, x0, y0, x1, y1, color=INK, lw=2.2, ms=16, ls="-", z=4):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=ms,
            color=color,
            lw=lw,
            ls=ls,
            zorder=z,
            shrinkA=0,
            shrinkB=0,
        )
    )


def badge(ax, x, y, n, color, r=0.17):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=6))
    text(ax, x, y, str(n), size=10, color="white", weight="bold", z=7)


def bracket(ax, x0, x1, y, label, color, size=10.5):
    ax.plot([x0, x0, x1, x1], [y - 0.12, y, y, y - 0.12], color=color, lw=2.4, solid_capstyle="butt", zorder=3)
    text(ax, (x0 + x1) / 2, y + 0.2, label, size=size, color=color, weight="bold")


# ---------------------------------------------------------------- icons
def drone(ax, cx, cy, s=0.22, color=RED, lw=2.2):
    for dx, dy in ((-1, 1), (1, 1), (-1, -1), (1, -1)):
        ax.add_patch(Circle((cx + dx * s, cy + dy * s), s * 0.72, fc="none", ec=color, lw=lw, zorder=5))
    ax.add_patch(Rectangle((cx - s * 0.45, cy - s * 0.45), s * 0.9, s * 0.9, fc="#fbe3e1", ec=color, lw=lw, zorder=6))


def gripper(ax, cx, cy, w=0.42, h=0.42, color=GREEN, lw=2.6, open_=1.0):
    half = w / 2 * open_
    ax.plot([cx - half, cx - half], [cy, cy + h], color=color, lw=lw, zorder=5)
    ax.plot([cx + half, cx + half], [cy, cy + h], color=color, lw=lw, zorder=5)
    ax.add_patch(Rectangle((cx - w / 2 - 0.04, cy - 0.1), w + 0.08, 0.1, fc="#e5f3e6", ec=color, lw=lw, zorder=5))
    ax.plot([cx, cx], [cy - 0.1, cy - 0.3], color=color, lw=lw, zorder=5)


def arm(ax, x, y, s=1.0, color=GREEN, lw=2.6):
    pts = [(x, y), (x, y + 0.22 * s), (x + 0.16 * s, y + 0.42 * s), (x + 0.3 * s, y + 0.5 * s)]
    ax.plot(*zip(*pts, strict=True), color=color, lw=lw, zorder=5, solid_capstyle="round")
    ax.add_patch(Rectangle((x - 0.13 * s, y - 0.05 * s), 0.26 * s, 0.06 * s, fc="#e5f3e6", ec=color, lw=lw, zorder=5))
    for px, py in pts[1:3]:
        ax.add_patch(Circle((px, py), 0.03 * s, fc="white", ec=color, lw=lw * 0.7, zorder=6))
    gx, gy = pts[-1]
    ax.plot([gx - 0.05 * s, gx - 0.05 * s], [gy, gy + 0.08 * s], color=color, lw=lw, zorder=5)
    ax.plot([gx + 0.05 * s, gx + 0.05 * s], [gy, gy + 0.08 * s], color=color, lw=lw, zorder=5)
    ax.plot([gx - 0.05 * s, gx + 0.05 * s], [gy, gy], color=color, lw=lw, zorder=5)


def wave(ax, x0, x1, y, amp=0.04, n=3, color=BLUE, lw=2.2):
    xs = [x0 + (x1 - x0) * i / 200 for i in range(201)]
    ys = [y + amp * math.sin(2 * math.pi * n * (xx - x0) / (x1 - x0)) for xx in xs]
    ax.plot(xs, ys, color=color, lw=lw, zorder=5)


def check_icon(ax, cx, cy, r=0.4, color=GREEN):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=3.2, zorder=5))
    ax.plot(
        [cx - r * 0.45, cx - r * 0.1, cx + r * 0.5],
        [cy, cy - r * 0.35, cy + r * 0.4],
        color=color,
        lw=3.6,
        zorder=6,
        solid_capstyle="round",
    )


def play_icon(ax, cx, cy, r=0.4):
    ax.add_patch(Circle((cx, cy), r, fc="#f1f1f4", ec=GREY, lw=3.2, zorder=5))
    ax.add_patch(
        Polygon(
            [(cx - r * 0.3, cy - r * 0.42), (cx - r * 0.3, cy + r * 0.42), (cx + r * 0.48, cy)],
            fc=GREY,
            ec="none",
            zorder=6,
        )
    )


def net_icon(ax, cx, cy, s=0.32, color=INK):
    cols = [(-1, (-0.6, 0.6)), (0, (-1, 0, 1)), (1, (-0.6, 0.6))]
    nodes = [(cx + c * s, cy + y * s * 0.8) for c, ys in cols for y in ys]
    for x0, y0 in nodes:
        for x1, y1 in nodes:
            if 0 < x1 - x0 <= s * 1.01:
                ax.plot([x0, x1], [y0, y1], color=color, lw=1.0, alpha=0.7, zorder=5)
    for x, y in nodes:
        ax.add_patch(Circle((x, y), s * 0.17, fc="white", ec=color, lw=2.0, zorder=6))


def lock(ax, x, y, color=GREEN, s=0.07):
    ax.add_patch(Rectangle((x - s, y - s), 2 * s, 1.4 * s, fc=color, ec="none", zorder=6))
    ax.add_patch(Arc((x, y + 0.4 * s), 1.3 * s, 1.7 * s, theta1=0, theta2=180, ec=color, lw=1.8, zorder=6))


# ================================================================ figure 1
def episode_figure(path):
    fig = plt.figure(figsize=(16, 9.6), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 25.6)
    ax.set_ylim(0, 15.36)
    ax.axis("off")

    text(
        ax,
        0.55,
        14.75,
        "v2 (final, 2026-12-31): one episode, step by step (left to right)",
        size=17,
        weight="bold",
        ha="left",
    )
    box(ax, 19.6, 14.55, 0.45, 0.35, fc="white", ec=INK, lw=1.6, ls=(0, (3, 2)), r=0.06)
    text(ax, 20.15, 14.72, "dashed = not in the trained system / pending", size=9.5, color=MUTED, ha="left")

    top, h, w, gap = 7.45, 5.4, 3.18, 0.42
    xs = [0.55 + i * (w + gap) for i in range(7)]
    bracket(ax, xs[0] + 0.1, xs[1] + w - 0.1, 13.55, "drone side · not learned by the arm policy", RED)
    bracket(ax, xs[2] + 0.1, xs[2] + w - 0.1, 13.55, "start", GREY)
    bracket(ax, xs[3] + 0.1, xs[6] + w - 0.1, 13.55, "student policy runs (30 Hz)", INK)
    box(ax, xs[3] - 0.15, 3.45, 4 * w + 3 * gap + 0.3, 9.65, fc="#f5f6fb", ec="#cfd2e6", lw=1.6, r=0.25, z=0)

    titles = [
        "Hover near the base",
        "Start region",
        "Episode start",
        "Approach & track",
        "Close the gripper",
        "Grasp check (judge)",
        "Hold → success",
    ]
    colors = [RED, RED, GREY, INK, INK, INK, GREEN]
    bodies = [
        "geometric controller holds\na hover target fixed in\nthe world + slow drift\n(0.05–0.5 Hz, ≤ 5 cm),\n"
        "air disturbance, gusts;\nheading uniform, ±90°\nGazebo: PX4 SITL\nreal: hovered by hand",
        "grasp point in a box\n0.45–0.65 m ahead,\n±0.20 m to the side,\n0.70–0.80 m above\nthe arm base; reachable\n"
        "91 % of the time under\nthe big base motion",
        "sim: the base is already\nmoving (warm start inside\nthe motion, so the\npredictor has a history)\n"
        "real: manual trigger",
        "TCP increments ≤ 1.5 cm\nfrom the marker estimate\nand the image; target held\nin the base rest frame\n"
        "between steps; gripper\nturned to the drone\nheading (rule, mod 180°)",
        "latched close command\n(one command closes\nfully); fingers rest on\n"
        "the waist about 1.1 s\nlater; the arm keeps\n"
        "tracking",
        "gripper angle within\n[0.50, 0.70] rad for 0.5 s\n→ confirmed; reads only\nthe gripper angle (no\n"
        "contact sensor); training\nalso needs |θ̇| < 0.05",
        "drone motors stop;\nthe grasp point stays\nwithin 1 cm in the TCP\n"
        "frame for 1 s while the\nbase keeps moving\n"
        "→ episode success",
    ]
    for i, x in enumerate(xs):
        ec = GREEN if i == 6 else EDGE
        box(ax, x, top, w, h, ec=ec, lw=2.6 if i == 6 else 2.0)
        badge(ax, x + w / 2, top + h - 0.38, i + 1, colors[i])
        text(ax, x + w / 2, top + h - 0.9, titles[i], size=11.8, weight="bold")
        text(ax, x + w / 2, top + 1.6, bodies[i], size=8.9, va="center")
        if i < 6:
            arrow(ax, x + w + 0.04, top + h / 2 + 0.7, x + w + gap - 0.04, top + h / 2 + 0.7)
    # icons
    cy = top + h - 1.85
    drone(ax, xs[0] + w / 2 - 0.15, cy, s=0.24)
    ax.plot([xs[0] + w / 2 + 0.45, xs[0] + w / 2 + 0.85], [cy - 0.3, cy - 0.3], color=RED, lw=2.4, ls="--", zorder=5)
    ax.add_patch(Arc((xs[1] + w / 2, cy - 0.4), 2.0, 1.6, theta1=0, theta2=180, ec=GREEN, lw=2.2, ls="--", zorder=4))
    ax.plot([xs[1] + w / 2 - 1.1, xs[1] + w / 2 + 1.1], [cy - 0.4, cy - 0.4], color=EDGE, lw=2.4, zorder=4)
    arm(ax, xs[1] + w / 2 - 0.25, cy - 0.37, s=0.9)
    drone(ax, xs[1] + w / 2 + 0.3, cy + 0.15, s=0.1, lw=1.8)
    play_icon(ax, xs[2] + w / 2, cy, r=0.42)
    drone(ax, xs[3] + w / 2, cy + 0.28, s=0.12, lw=1.8)
    arm(ax, xs[3] + w / 2 - 0.25, cy - 0.45, s=0.95)
    for dx in (-0.8, 0.8):
        arrow(ax, xs[3] + w / 2 + dx, cy - 0.2, xs[3] + w / 2 + dx, cy + 0.25, color=PURPLE, lw=2, ms=11)
        arrow(ax, xs[3] + w / 2 + dx, cy - 0.2, xs[3] + w / 2 + dx, cy - 0.6, color=PURPLE, lw=2, ms=11)
    wave(ax, xs[3] + w / 2 - 1.0, xs[3] + w / 2 + 1.0, cy - 0.62, amp=0.05)
    drone(ax, xs[4] + w / 2, cy + 0.42, s=0.12, lw=1.8)
    gripper(ax, xs[4] + w / 2, cy - 0.35, w=0.6, h=0.5)
    arrow(ax, xs[4] + w / 2 - 0.65, cy, xs[4] + w / 2 - 0.38, cy, color=PURPLE, lw=2, ms=11)
    arrow(ax, xs[4] + w / 2 + 0.65, cy, xs[4] + w / 2 + 0.38, cy, color=PURPLE, lw=2, ms=11)
    drone(ax, xs[5] + w / 2, cy + 0.42, s=0.12, lw=1.8)
    gripper(ax, xs[5] + w / 2, cy - 0.35, w=0.4, h=0.5)
    ax.add_patch(Rectangle((xs[5] + w / 2 - 0.16, cy - 0.15), 0.32, 0.3, fc="#fbe3e1", ec=RED, lw=2, zorder=6))
    ax.add_patch(Arc((xs[5] + w / 2 + 0.2, cy - 0.25), 0.4, 0.4, theta1=10, theta2=90, ec=PURPLE, lw=2, zorder=6))
    check_icon(ax, xs[6] + w / 2, cy, r=0.45)

    # failures: the episode ends (no recovery in v2)
    fx, fw = xs[3], 3 * w + 2 * gap
    box(ax, fx, 3.65, fw, 3.25, fc="#fdf3ea", ec=ORANGE, lw=2.2)
    for xi in (xs[3] + w / 2, xs[5] + w / 2):
        arrow(ax, xi, top - 0.02, xi, 6.93, color=ORANGE, lw=2, ms=13)
    text(ax, fx + 0.3, 6.5, "Failure → the episode ends", size=12.5, weight="bold", ha="left")
    text(ax, fx + 4.6, 6.5, "no recovery or retry in v2", size=9.4, color=MUTED, style="italic", ha="left")
    fails = [
        (
            "before the close",
            "· contact before the close\n  command\n· fingertip or camera in a\n  propeller disc\n"
            "· leaving the drone after\n  reaching it\n· safety stop (TCP leaves\n  the workspace)",
        ),
        (
            "closing",
            "· miss: the gripper closes\n  fully\n· closing not settled\n  within 3.5 s\n"
            "· push: drone > 8 cm from\n  its hover target while in\n  contact, before the\n  fingers rest",
        ),
        ("hold", "· slip > 1 cm or opening\n  during the 1 s hold"),
    ]
    for k, (head, body) in enumerate(fails):
        x0 = fx + 0.3 + k * 3.55
        text(ax, x0, 5.95, head, size=10.5, weight="bold", ha="left", color=ORANGE)
        text(ax, x0, 5.7, body, size=8.4, ha="left", va="top", ls=1.25)
    box(ax, xs[6], 3.65, w, 3.25, fc="white", ec=EDGE)
    text(ax, xs[6] + w / 2, 5.9, "Timeout", size=13, weight="bold")
    text(ax, xs[6] + w / 2, 4.85, "10 s time limit:\nthe episode ends,\nno grasp", size=9.6)

    # what changed from the 12-21 draft
    box(ax, 0.55, 3.65, 3 * w + 2 * gap, 3.25, fc="white", ec=EDGE, lw=1.8)
    text(ax, 0.85, 6.5, "Changed from the 12-21 draft", size=12, weight="bold", ha="left")
    text(
        ax,
        0.85,
        6.1,
        "· drone high level is a world-fixed hover with drift in every phase\n"
        "  (no MPC or joystick drone in training or evaluation)\n"
        "· the policy rate is 30 Hz; a rule turns the gripper toward the drone\n"
        "· the predictor is an AR model refit online, not a trained network\n"
        "· the student structure is fixed: Ours-C (query, image tokens,\n"
        "  grasp-candidate memory, GRU over the forecast)\n"
        "· failures end the episode (no recovery or retry)\n"
        "· evaluation drops the stall condition for every method",
        size=8.6,
        ha="left",
        va="top",
        ls=1.3,
    )

    # inside every policy step
    box(ax, 0.55, 0.35, 24.5, 2.85, fc=BG, ec=EDGE, lw=2, ls=(0, (5, 3)), r=0.25, z=0)
    text(
        ax,
        0.9,
        2.88,
        "Inside every policy step (steps 4–7, 30 Hz; the action rules also run at 120 Hz in between)",
        size=11,
        weight="bold",
        ha="left",
    )
    steps = [
        (
            "Observe",
            "wrist RGB-D 128×96 · ArUco marker\nestimate (33–80 ms old, losses held)\n"
            "base L1 mocap / L2 IMU-AHRS · arm",
            BLUE,
            "#e4eefa",
        ),
        (
            "Predict",
            "AR model refit every step:\nbase forecast + held drone point\n→ ê(τ) at 16 times up to 1.5 s",
            PURPLE,
            "#ece9fa",
        ),
        (
            "Student policy (Ours-C)",
            "state query attends to image tokens\n(where) and 9 grasp candidates (which);\n"
            "GRU over ê(τ) (when); MLP head",
            INK,
            "white",
        ),
        (
            "Action rules",
            "workspace box · propeller spheres ·\n5 cm leash · IK · joint limits 1.5 rad/s,\n"
            "9 rad/s² · target held in the base frame",
            TEAL,
            "#dff1ee",
        ),
        ("Robot", "RB10-1300E arm\n+ RH-P12-RN 1-DoF gripper\n(latched close, yaw rule)", GREEN, "#e5f3e6"),
    ]
    bw, bg = 4.3, 0.6
    for k, (head, body, ec, fc) in enumerate(steps):
        x0 = 0.95 + k * (bw + bg)
        box(ax, x0, 0.95, bw, 1.6, fc=fc, ec=ec, lw=2.4, r=0.12)
        text(ax, x0 + bw / 2, 2.3, head, size=11, weight="bold")
        text(ax, x0 + bw / 2, 1.5, body, size=8.4, ls=1.3)
        if k < 4:
            arrow(ax, x0 + bw + 0.03, 1.75, x0 + bw + bg - 0.03, 1.75)
    text(
        ax,
        0.95 + bw + bg + bw / 2,
        0.68,
        "student only; the teacher has no forecast, and no policy reads it (prediction-error sweeps stay flat)",
        size=8.2,
        color=MUTED,
        style="italic",
    )
    ax.plot(
        [0.95 + 4 * (bw + bg) + bw / 2, 0.95 + 4 * (bw + bg) + bw / 2, 0.95 + bw / 2],
        [0.95, 0.5, 0.5],
        color=INK,
        lw=2,
        zorder=3,
    )
    arrow(ax, 0.95 + bw / 2, 0.5, 0.95 + bw / 2, 0.93, ms=13)
    text(ax, 0.95 + 4 * (bw + bg) + bw / 2 - 2.6, 0.62, "next policy step", size=8.8, color=MUTED, style="italic")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


# ================================================================ figure 2
def node(ax, x, y, w, h, s, fc="white", ec=EDGE, size=8.0, weight="normal", lw=1.6):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=0.1, z=2)
    text(ax, x + w / 2, y + h / 2, s, size=size, weight=weight, ls=1.28)


def path(ax, pts, color=INK, lw=1.8, ms=12):
    """Polyline through ``pts`` with an arrowhead on the last segment."""
    if len(pts) > 2:
        ax.plot(*zip(*pts[:-1], strict=True), color=color, lw=lw, zorder=4, solid_joinstyle="miter")
    arrow(ax, *pts[-2], *pts[-1], color=color, lw=lw, ms=ms)


def student_structure(ax):
    """The Ours-C student network (``rl.student_models.StudentModel``, ``StudentGruFutureMRunnerCfg``): inputs,
    encoders, GRU over the forecast, query, two cross-attention blocks, MLP head (y from -1.35 to 4.25)."""
    box(ax, 4.5, -1.35, 19.7, 5.6, fc=BG, ec=INK, lw=2.0, r=0.22, z=0)
    text(ax, 4.8, 3.9, "Student policy structure (Ours-C, trained in Step 2)", size=11.5, weight="bold", ha="left")
    text(
        ax,
        23.95,
        3.9,
        "every candidate shares the CNN stem, query input, history summary and head · one pass per step (30 Hz)",
        size=7.8,
        color=MUTED,
        style="italic",
        ha="right",
    )
    # inputs
    xi, wi, hi = 4.8, 3.4, 0.7
    rows = {"img": 3.05, "state": 2.15, "hist": 1.35, "fut": 0.45, "mem": -0.6}
    node(ax, xi, rows["img"] - hi / 2, wi, hi, "Wrist RGB-D image\n4 × 96 × 128", fc="#e4eefa", ec=BLUE)
    node(ax, xi, rows["state"] - hi / 2, wi, hi, "State: marker estimate, base\nL1/L2, arm, forecast base pose")
    node(ax, xi, rows["hist"] - hi / 2, wi, hi, "History, last 0.5 s\n15 steps × 37", fc="#fbe8d5", ec=ORANGE)
    node(
        ax,
        xi,
        rows["fut"] - hi / 2,
        wi,
        hi,
        "Forecast ê(τ), AR predictor\n16 times × 3, τ ≤ 1.5 s",
        fc="#f1f0fb",
        ec=PURPLE,
    )
    node(ax, xi, rows["mem"] - hi / 2, wi, hi, "Grasp candidates M\n9 waist points × 7", fc="#e5f3e6", ec=GREEN)
    # encoders
    xb, wb = 8.6, 3.1
    node(
        ax,
        xb,
        2.6,
        wb,
        0.9,
        "CNN stem: 3 convs, stride 2\n→ 192 tokens (8×8 px each)\n+ position (u, v), depth",
        fc=PANEL,
    )
    node(ax, xb, 1.05, wb, 0.6, "1D CNN over time\n→ summary, 64", fc=PANEL)
    node(ax, xb, -0.9, wb, 0.6, "linear → one 64-d token\nper candidate", fc=PANEL)
    for k in ("img", "hist", "mem"):
        arrow(ax, xi + wi, rows[k], xb, rows[k], lw=1.8, ms=12)
    # GRU over the forecast (when)
    node(ax, 12.1, -0.15, 2.5, 1.15, "GRU, 64  (when)\ninput: state,\nhistory summary, ê(τ)", fc="#f1f0fb", ec=PURPLE)
    arrow(ax, xi + wi, rows["fut"], 12.1, rows["fut"], color=PURPLE, lw=1.8, ms=12)
    # query
    node(
        ax,
        15.0,
        0.2,
        2.35,
        2.3,
        "query input q_in =\n[state, history\nsummary, GRU state]\n\n→ Linear + LayerNorm\n→ query, 64-d",
        fc="white",
        ec=INK,
    )
    arrow(ax, xi + wi, rows["state"], 15.0, rows["state"], lw=1.8, ms=12)
    arrow(ax, xb + wb, rows["hist"], 15.0, rows["hist"], lw=1.8, ms=12)
    arrow(ax, 14.6, rows["fut"], 15.0, rows["fut"], color=PURPLE, lw=1.8, ms=12)
    # cross-attention blocks
    node(
        ax,
        17.8,
        2.55,
        2.65,
        1.0,
        "cross-attention 1\n8 heads, width 64\nquery → image tokens\n(where)",
        fc="#dff1ee",
        ec=TEAL,
    )
    node(
        ax,
        17.8,
        -1.1,
        2.65,
        1.1,
        "cross-attention 2\n8 heads, width 64\nquery → candidate\ntokens (which)",
        fc="#dff1ee",
        ec=TEAL,
    )
    arrow(ax, xb + wb, rows["img"], 17.8, rows["img"], color=BLUE, lw=1.8, ms=12)
    text(ax, 14.75, rows["img"] + 0.17, "192 tokens × 64", size=7.6, color=MUTED, style="italic")
    arrow(ax, xb + wb, rows["mem"], 17.8, rows["mem"], color=GREEN, lw=1.8, ms=12)
    text(ax, 13.4, rows["mem"] - 0.17, "9 tokens × 64", size=7.6, color=MUTED, style="italic")
    path(ax, [(17.35, 2.3), (19.12, 2.3), (19.12, 2.55)])
    path(ax, [(17.35, 0.4), (19.12, 0.4), (19.12, 0.0)])
    # head and output
    node(ax, 21.0, 0.75, 2.9, 1.3, "MLP head\n256-128-64, ELU\non [q_in, z_img, z_mem]", fc="white", ec=INK, size=8.3)
    arrow(ax, 17.35, 1.35, 21.0, 1.35, lw=1.8, ms=12)
    path(ax, [(20.45, rows["img"]), (22.45, rows["img"]), (22.45, 2.05)])
    text(ax, 21.45, rows["img"] + 0.17, "z_img", size=7.8, color=MUTED, style="italic")
    path(ax, [(20.45, -0.55), (20.75, -0.55), (20.75, 0.95), (21.0, 0.95)])
    text(ax, 20.6, 0.25, "z_mem", size=7.8, color=MUTED, style="italic", ha="right")
    node(
        ax,
        21.0,
        -1.1,
        2.9,
        1.3,
        "action, 4-d:\nTCP increment (3)\n+ close (1)\n→ action rules → robot",
        fc="#e5f3e6",
        ec=GREEN,
    )
    arrow(ax, 22.45, 0.75, 22.45, 0.2, lw=1.8, ms=12)


def pipeline_figure(path):
    H = 5.9  # the student-structure panel's band; the evaluation strip moves down by H
    fig = plt.figure(figsize=(16, (16.96 + H) * 0.625), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 25.6)
    ax.set_ylim(-H, 16.96)
    ax.axis("off")

    text(ax, 0.5, 16.45, "v2 training pipeline (final, 2026-12-31)", size=17, weight="bold", ha="left")
    lock(ax, 0.62, 15.88)
    text(ax, 0.85, 15.9, "= privileged (simulation only, critic)", size=9.5, color=GREEN, style="italic", ha="left")

    # inputs: icon, title and body left-aligned; a bus feeds the teacher and the student
    ins = [
        (15.0, "Manipulator & gripper", "RB10-1300E (6-DoF)\n+ RH-P12-RN gripper\n(1-DoF)", None),
        (13.05, "Drone", "SPRY+ (Iris: v1 only)", "exact pose & velocity"),
        (
            11.1,
            "Moving base",
            "Stewart v2: sine curriculum\nC0–C3, ship replay (Pohang);\nunseen: narrow band, 2 Hz",
            "exact base state, true future",
        ),
        (8.95, "Base sensing", "L1 mocap-level pose /\nL2 IMU-AHRS (tilt, heave,\nyaw estimates)", None),
        (
            7.0,
            "Marker estimate",
            "ArUco under the drone; noise,\ncalibration offset, 33–80 ms\ndelay, losses (both policies)",
            None,
        ),
        (5.05, "Wrist camera (D456)", "RGB-D 128×96,\nstudent only", None),
    ]
    tx = 0.95
    for y, head, body, priv in ins:
        text(ax, tx, y + 0.45, head, size=10.5, weight="bold", ha="left")
        text(ax, tx, y + 0.18, body, size=8.4, ha="left", va="top", ls=1.3)
        if priv:
            nl = body.count("\n") + 1
            yy = y + 0.18 - 0.27 * nl - 0.2
            lock(ax, tx + 0.08, yy)
            text(ax, tx + 0.28, yy + 0.02, priv, size=8.4, color=GREEN, ha="left")
    # input icons left of the titles
    arm(ax, 0.32, 15.2, s=0.75)
    drone(ax, 0.48, 13.5, s=0.1, lw=1.6)
    ax.add_patch(Rectangle((0.2, 11.38), 0.52, 0.06, fc=PURPLE, ec="none"))
    ax.add_patch(Rectangle((0.2, 11.72), 0.52, 0.06, fc=PURPLE, ec="none"))
    for xx in (0.25, 0.4, 0.55):
        ax.plot([xx, xx + 0.1], [11.44, 11.72], color=PURPLE, lw=1.6)
    ax.add_patch(Rectangle((0.25, 9.25), 0.44, 0.36, fc="#fbe8d5", ec=ORANGE, lw=1.6))
    text(ax, 0.47, 9.43, "IMU", size=5.5, color=ORANGE, weight="bold")
    ax.add_patch(Rectangle((0.28, 7.28), 0.38, 0.38, fc="white", ec=INK, lw=1.6))
    ax.add_patch(Rectangle((0.37, 7.37), 0.2, 0.2, fc=INK, ec="none"))
    ax.add_patch(
        FancyBboxPatch((0.2, 5.35), 0.54, 0.3, boxstyle="round,pad=0,rounding_size=0.06", fc="#e4eefa", ec=BLUE, lw=1.6)
    )
    # bus to the teacher and the student
    bx = 4.15
    ax.plot([bx, bx], [7.45, 15.45], color=INK, lw=2.2)
    for y, *_ in ins[:5]:
        ax.plot([4.0, bx], [y + 0.45, y + 0.45], color=INK, lw=2.2)
    arrow(ax, bx, 13.2, 4.47, 13.2)
    arrow(ax, bx, 8.0, 10.65, 8.0)
    ax.plot([bx, bx], [7.45, 8.0], color=INK, lw=2.2)
    ax.plot([4.0, 10.0], [5.5, 5.5], color=INK, lw=2.2)
    arrow(ax, 10.0, 5.5, 10.65, 5.5)

    # step 1: teacher
    box(ax, 4.5, 11.0, 5.4, 4.55)
    text(ax, 7.2, 15.05, "Step 1: Teacher (PPO)", size=13, weight="bold")
    text(ax, 7.2, 14.6, "4096 envs · 3000 iterations", size=9.2, color=MUTED, style="italic")
    net_icon(ax, 5.35, 13.0, s=0.3)
    text(
        ax,
        6.05,
        12.75,
        "actor: the measured inputs only\n(marker estimate, base L1/L2, arm),\nno image, no forecast, no history\n"
        "critic (privileged): true state\n+ true future\n"
        "reward: potential-shaped approach\nand alignment, grasp quality,\n"
        "success, penalties\nper-env curriculum C0–C3",
        size=8.6,
        ha="left",
    )
    arrow(ax, 9.9, 13.2, 10.65, 13.2)
    net_icon(ax, 11.25, 13.35, s=0.28)
    text(ax, 11.25, 12.6, "Frozen teacher", size=10, weight="bold")
    text(ax, 11.25, 12.25, "actor = labels", size=8.6)
    ax.plot([11.75, 12.9], [13.35, 13.35], color=INK, lw=2.2)
    arrow(ax, 12.9, 13.35, 12.9, 11.97)

    # step 2a: predictor slot
    box(ax, 4.5, 8.95, 5.4, 1.75, fc="#f1f0fb", ec=PURPLE)
    text(ax, 7.2, 10.35, "Predictor slot (no training)", size=11.5, weight="bold")
    text(
        ax,
        7.2,
        9.5,
        "AR model refit by least squares every step;\nforecast base + held drone point → ê(τ);\n"
        "feeds the student and the MPC baselines",
        size=8.5,
    )
    ax.plot([9.9, 10.3, 10.3], [9.8, 9.8, 8.65], color=PURPLE, lw=2.2)
    arrow(ax, 10.3, 8.65, 10.65, 8.65, color=PURPLE)

    # step 2b: student distillation
    box(ax, 10.7, 4.55, 6.3, 7.4)
    text(ax, 13.85, 11.45, "Step 2: Student distillation", size=13, weight="bold")
    text(
        ax, 13.85, 11.0, "on-policy DAgger, no aggregation · 1024 envs · 1500 it", size=8.8, color=MUTED, style="italic"
    )
    text(
        ax,
        13.85,
        9.85,
        "Ours-C (structure in the panel below):\none state query reads\n• image tokens (where)\n"
        "• 9 grasp-candidate tokens, memory M (which)\n• GRU over the forecast ê(τ) (when)",
        size=9.0,
    )
    text(ax, 13.85, 7.75, "loss: Huber on the teacher's mean action\n(TCP increment + close output)", size=9.0)
    text(
        ax,
        13.85,
        6.45,
        "recipe: image augmentation (unseen\nbackgrounds, color, noise, occlusion)\n"
        "+ marker losses for the student only\n(beyond 10 cm, p ~ U(0.02, 0.06) per step)",
        size=8.6,
    )
    text(
        ax,
        13.85,
        4.95,
        "realistic marker view for the student only (ii);\nthe student acts, the teacher only labels",
        size=8.4,
        color=MUTED,
        style="italic",
    )

    # step 3: PPO fine-tuning, not adopted
    box(ax, 17.55, 9.15, 3.5, 2.8, fc="#f3f3f5", ec=GREY, lw=1.8, ls=(0, (5, 3)))
    text(ax, 19.3, 11.45, "Step 3: PPO fine-tuning", size=10.5, weight="bold", color=GREY)
    text(
        ax,
        19.3,
        10.25,
        "tried: 300 iterations with the\nteacher's critic; success 56.0\n→ 53.2 %, not adopted.\n"
        "All students are distilled only.",
        size=8.5,
        color=GREY,
    )

    # deployable policy
    arrow(ax, 17.0, 8.0, 18.6, 8.0)
    net_icon(ax, 19.35, 8.05, s=0.3)
    check_icon(ax, 19.85, 7.6, r=0.2)
    text(ax, 19.3, 7.05, "Deployable policy", size=10.5, weight="bold")
    text(ax, 19.3, 6.25, "student + AR predictor\n+ action rules\nonboard sensors only, 30 Hz", size=8.6)
    ax.plot([21.3, 24.6], [8.0, 8.0], color=INK, lw=2.2)
    arrow(ax, 24.6, 8.0, 24.6, 4.35 - H)
    text(ax, 24.45, 6.3, "evaluated in", size=8.6, color=MUTED, style="italic", ha="right")

    # baselines
    box(ax, 21.4, 11.45, 3.75, 4.1, fc="white", ec=EDGE)
    text(ax, 23.27, 15.05, "Compared on the same grid", size=10, weight="bold")
    text(
        ax,
        21.65,
        14.6,
        "(1) reactive PID\n(3) predictive MPC + close rule\n(3⁺) grasp-aware MPC\n(3R) residual MPC\n"
        "(S) static training + kinematic\n     compensation\nteacher = learned reactive (1′)\n"
        "DQ-Net-style student\nDextrAH-G-style student\n\nMPCs tuned with the same\nbudget and draws, retuned\n"
        "for the evaluation judge",
        size=8.4,
        ha="left",
        va="top",
    )

    # evaluation
    student_structure(ax)

    box(ax, 4.5, 0.35 - H, 20.65, 3.95, fc=BG, ec=EDGE, lw=2, ls=(0, (5, 3)), r=0.25, z=0)
    evs = [
        (
            "Isaac Lab · PhysX",
            PURPLE,
            "#ece9fa",
            "-",
            "grid: still + 15 cells (3 amplitudes ×\n0.2–2 Hz), unseen narrow band, ship\n"
            "replay, delay / loss / forecast sweeps;\n"
            "judge without the stall condition",
        ),
        (
            "Isaac Lab · MuJoCo Warp",
            TEAL,
            "#dff1ee",
            "-",
            "Newton framework, 64 substeps:\nphysics-only sim2sim,\nsame policies, no retraining",
        ),
        (
            "Gazebo (vrx)",
            BLUE,
            "#e4eefa",
            (0, (5, 3)),
            "SPRY+ with PX4 SITL on a boat:\nfull-pipeline sim2sim\n(in progress)",
        ),
        (
            "Real robot",
            GREEN,
            "#e5f3e6",
            (0, (5, 3)),
            "RB10 (2021 N version) + SPRY+\nhovering by hand\n(pending: arm access)",
        ),
    ]
    ew = [5.6, 4.6, 4.6, 4.6]
    x0 = 4.8
    for (head, ec, fc, ls, body), wdt in zip(evs, ew, strict=True):
        box(ax, x0, 1.05 - H, wdt, 2.55, fc=fc, ec=ec, lw=2.3, ls=ls, r=0.12)
        text(ax, x0 + wdt / 2, 3.25 - H, head, size=10.5, weight="bold")
        text(ax, x0 + wdt / 2, 2.1 - H, body, size=8.4)
        x0 += wdt + 0.3
    text(
        ax,
        4.8,
        0.65 - H,
        "Evaluation: the same deployable policy in simulation, two sim2sim checks, and on the real "
        "robot · v2 results use one arm × one drone (RB10-1300E + SPRY+)",
        size=9.6,
        weight="bold",
        ha="left",
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    episode_figure(OUT / "v2_whole_structure_final.png")
    pipeline_figure(OUT / "whole_training_pipeline_v2_final.png")
    print("wrote", OUT / "v2_whole_structure_final.png", "and", OUT / "whole_training_pipeline_v2_final.png")
