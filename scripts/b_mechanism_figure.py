#!/usr/bin/env python3
"""Fig. B1: schematic of closed-loop vs open-loop (Poisson) load.

No data: a drawing for the report. Output: report/figures/b1_mechanism.pdf (+ .png).
Usage: python scripts/b_mechanism_figure.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

INK, INK2 = "#222222", "#666666"
QUEUE, ROUND = "#c9c9c9", ["#2f6fdb", "#4f8be6", "#7aa8ef"]
MISS = "#d9480f"


def job(ax, y, start, queue, rounds, slo=None, h=0.32):
    """Draw one job: optional queueing, then three dependent rounds."""
    x = start
    if queue > 0:
        ax.add_patch(Rectangle((x, y - h / 2), queue, h, color=QUEUE, lw=0, hatch="////", fill=True))
        x += queue
    for i, r in enumerate(rounds):
        ax.add_patch(Rectangle((x, y - h / 2), r, h, color=ROUND[i], lw=0))
        x += r
    ax.plot([start], [y], marker="v", color=INK, ms=4, zorder=5)
    if slo is not None:
        late = x - start > slo
        ax.plot([start + slo] * 2, [y - h / 2 - 0.06, y + h / 2 + 0.06], color=MISS if late else INK2,
                lw=1.0, ls="-" if late else ":")
        if late:
            ax.text(x + 0.15, y, "misses SLO", va="center", fontsize=6.5, color=MISS)
    return x


def main(out="report/figures/b1_mechanism.pdf"):
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.7), sharex=True)
    rounds = [1.6, 1.4, 1.5]
    # Closed loop: 2 jobs in flight; a new job starts only when one finishes.
    ax = axes[0]
    t = [0.0, 0.3]
    for k in range(4):
        slot = k % 2
        end = job(ax, 1 - slot, t[slot], 0, rounds)
        t[slot] = end
    ax.set_title("Closed loop: next job starts when one finishes", fontsize=7.5, loc="left", color=INK)
    # Open loop: Poisson arrivals, queueing grows when arrivals bunch up.
    ax = axes[1]
    arrivals = [0.0, 1.2, 1.7, 2.3, 5.6]
    queues = [0.0, 0.0, 0.9, 2.2, 0.3]
    for k, (a, q) in enumerate(zip(arrivals, queues)):
        job(ax, 4 - k, a, q, rounds, slo=6.0)
    ax.set_title("Open loop: Poisson arrivals, queueing counts", fontsize=7.5, loc="left", color=INK)
    for ax in axes:
        ax.set_yticks([])
        for s in ("left", "right", "top"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", labelsize=6.5, colors=INK2)
    axes[0].set_ylim(-0.5, 1.5)
    axes[1].set_ylim(-0.5, 4.5)
    axes[1].set_xlim(-0.2, 12.2)
    axes[1].set_xlabel("time", fontsize=7, color=INK2)
    handles = [Patch(color=QUEUE, hatch="////", label="queueing"),
               Patch(color=ROUND[0], label="round 1"), Patch(color=ROUND[1], label="round 2"),
               Patch(color=ROUND[2], label="round 3")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handlelength=1.2, columnspacing=0.8)
    fig.text(0.99, 0.13, "▼ arrival   ┆ SLO deadline", ha="right", fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
