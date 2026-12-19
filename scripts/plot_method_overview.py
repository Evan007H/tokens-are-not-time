"""Generate the methodology and optimization stack overview figure.

Run from the repository root:
    python3 scripts/plot_method_overview.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Restrained academic palette aligned with the report figures
BLUE = "#2a78d6"
BLUE_LIGHT = "#edf4fc"
BLUE_MID = "#9bc1ee"

TEAL = "#138a72"
TEAL_LIGHT = "#e8f5f1"
TEAL_DARK = "#0f6b58"

ORANGE = "#d96528"
ORANGE_LIGHT = "#fdf2eb"
ORANGE_MID = "#f0b491"

DARK = "#1f2429"
MUTED = "#5c646c"
BORDER = "#d3d9e0"
CARD_BG = "#fbfcfd"
GRAY_BAR = "#bcc4cc"
GRAY_LIGHT = "#d4dae0"
DIVERGE_1 = "#c87a6e"
DIVERGE_2 = "#b7695e"
DIVERGE_3 = "#d69287"
RED_ACC = "#c44536"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    fig, ax = plt.subplots(figsize=(7.16, 2.18), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 31.0)
    ax.axis("off")

    def rbox(x, y, w, h, fc="white", ec=BORDER, lw=0.75, rad=0.75, ls="-", zorder=2):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(p)
        return p

    def draw_panel(x, y, w, h, tag, title, subtitle, accent, tint):
        rbox(x, y, w, h, fc=CARD_BG, ec=BORDER, lw=0.8, rad=0.9, zorder=1)
        hh = 4.5
        rbox(x, y + h - hh, w, hh, fc=tint, ec="none", lw=0, rad=0.9, zorder=2)
        ax.add_patch(Rectangle((x, y + h - hh), w, 1.2, facecolor=tint, edgecolor="none", zorder=2))
        ax.plot([x, x + w], [y + h - hh, y + h - hh], color=BORDER, lw=0.55, zorder=3)
        ax.text(x + 1.4, y + h - 1.65, tag, fontsize=7.6, fontweight="bold", color=accent, va="center", zorder=5)
        ax.text(x + 4.8, y + h - 1.65, title, fontsize=7.6, fontweight="bold", color=DARK, va="center", zorder=5)
        ax.text(x + 1.4, y + h - 3.45, subtitle, fontsize=5.85, color=MUTED, va="center", zorder=5)

    py, ph = 4.6, 25.8
    p1_x, p1_w = 0.4, 29.4
    p2_x, p2_w = 34.0, 32.8
    p3_x, p3_w = 71.0, 28.6

    draw_panel(p1_x, py, p1_w, ph, "(a)", "Client: T1 Dispatch",
               "SC, Dense/Sparse MAD, MoA DAGs", BLUE, BLUE_LIGHT)
    draw_panel(p2_x, py, p2_w, ph, "(b)", "Prompt: T2 Prefix Layout",
               "Same replies, reordered for vLLM APC", TEAL, TEAL_LIGHT)
    draw_panel(p3_x, py, p3_w, ph, "(c)", "Engine: T3 Serving (vLLM)",
               "BF16 Qwen3-4B · A100 (full/11G) & L4", ORANGE, ORANGE_LIGHT)

    def connect(x1, x2, y, label):
        arr = FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>,head_length=3.8,head_width=2.3",
                              color=MUTED, lw=1.05, zorder=6)
        ax.add_patch(arr)
        ax.text((x1 + x2) / 2, y + 1.0, label, fontsize=5.15, color=MUTED,
                ha="center", va="bottom", linespacing=1.15, zorder=6)

    connect(p1_x + p1_w + 0.65, p2_x - 0.65, 16.5, "ready\ncalls")
    connect(p2_x + p2_w + 0.65, p3_x - 0.65, 16.5, "prefix\nprompts")

    # Panel (a): T1 Sequential vs Dependency-Aware Parallel Dispatch
    ax.text(p1_x + 1.4, 24.3, "Baseline: sequential (1 call active)", fontsize=6.2,
            fontweight="bold", color=MUTED, va="center", zorder=5)

    bx0 = p1_x + 3.8
    bw = 3.35
    for idx, ry in enumerate([21.6, 19.7, 17.8]):
        ax.text(p1_x + 1.4, ry + 0.6, f"A{idx+1}", fontsize=5.8, color=MUTED, va="center")
        rbox(bx0 + idx * (bw + 0.35), ry, bw, 1.25, fc=GRAY_BAR, ec="#8e97a1", lw=0.45, rad=0.25, zorder=4)
        rbox(bx0 + (idx + 3) * (bw + 0.35) + 0.6, ry, bw, 1.25, fc=GRAY_LIGHT, ec="#8e97a1", lw=0.45, rad=0.25, zorder=4)

    ax.text(bx0 + 5.1, 16.45, "Round 1", fontsize=5.5, color=MUTED, ha="center", va="center")
    ax.text(bx0 + 16.6, 16.45, "Round 2", fontsize=5.5, color=MUTED, ha="center", va="center")
    seq_end = bx0 + 5 * (bw + 0.35) + 0.6 + bw
    ax.plot([seq_end, seq_end], [17.4, 23.1], color=RED_ACC, lw=0.9, ls="--", zorder=5)
    ax.text(seq_end, 16.45, "JCT", fontsize=5.6, color=RED_ACC, ha="center", va="center", fontweight="bold")

    ax.plot([p1_x + 1.4, p1_x + p1_w - 1.4], [15.1, 15.1], color="#e5e9ee", lw=0.7, zorder=3)

    ax.text(p1_x + 1.4, 13.7, "T1: batch all dependency-ready calls", fontsize=6.2,
            fontweight="bold", color=BLUE, va="center", zorder=5)

    t1_w1 = [4.0, 3.1, 4.7]
    t1_w2 = [3.7, 4.4, 3.3]
    r2_start = bx0 + max(t1_w1) + 0.9
    for idx, ry in enumerate([11.3, 9.4, 7.5]):
        ax.text(p1_x + 1.4, ry + 0.6, f"A{idx+1}", fontsize=5.8, color=DARK, va="center")
        rbox(bx0, ry, t1_w1[idx], 1.25, fc=BLUE, ec="none", rad=0.25, zorder=4)
        rbox(r2_start, ry, t1_w2[idx], 1.25, fc=BLUE_MID, ec=BLUE, lw=0.45, rad=0.25, zorder=4)

    ax.plot([r2_start - 0.45, r2_start - 0.45], [7.1, 12.8], color=BLUE, lw=0.75, ls=":", zorder=5)
    t1_end = r2_start + max(t1_w2)
    ax.plot([t1_end, t1_end], [7.1, 12.8], color=TEAL, lw=0.95, ls="--", zorder=5)

    cx = (t1_end + 1.0 + p1_x + p1_w - 1.0) / 2
    ax.text(cx, 11.5, "~4× faster", fontsize=7.2, fontweight="bold", color=BLUE, ha="center", va="center", zorder=5)
    ax.text(cx, 9.05, "concurrent decode\n+ sparse overlap\n+ k-of-N quorum", fontsize=5.45, color=MUTED,
            ha="center", va="center", linespacing=1.28, zorder=5)

    ax.text(p1_x + p1_w / 2, py + 1.35, "Eliminates idle single-request decoding",
            fontsize=5.65, color=DARK, ha="center", va="center", zorder=5)

    # Panel (b): T2 Prompt Layout
    ax.text(p2_x + 1.4, 24.3, "Baseline: per-agent histories diverge early", fontsize=6.2,
            fontweight="bold", color=MUTED, va="center", zorder=5)

    px0 = p2_x + 3.85
    b_rows = [
        ("A1", [("Q", 2.3, "#7f8c9a"), ("own A1", 5.2, DIVERGE_1), ("peers A2..A6", 11.7, GRAY_BAR)]),
        ("A2", [("Q", 2.3, "#7f8c9a"), ("own A2", 5.9, DIVERGE_2), ("peers A1,A3..6", 11.0, "#c6cdd5")]),
        ("A3", [("Q", 2.3, "#7f8c9a"), ("own A3", 4.6, DIVERGE_3), ("peers A1,2,4..6", 12.3, "#b5bec8")]),
    ]
    for i, (aname, segs) in enumerate(b_rows):
        ry = 21.6 - i * 1.95
        ax.text(p2_x + 1.4, ry + 0.62, aname, fontsize=5.8, color=MUTED, va="center")
        cur = px0
        for lbl, sw, col in segs:
            rbox(cur, ry, sw, 1.25, fc=col, ec="white", lw=0.45, rad=0.22, zorder=4)
            ax.text(cur + sw / 2, ry + 0.62, lbl, fontsize=5.1, color="white", ha="center", va="center", zorder=5)
            cur += sw + 0.25

    ax.text(px0 + 20.4, 20.1, "diverges\nafter Q\n(low hit)", fontsize=5.5, color=RED_ACC,
            ha="left", va="center", fontweight="bold", linespacing=1.2, zorder=5)

    ax.plot([p2_x + 1.4, p2_x + p2_w - 1.4], [16.2, 16.2], color="#e5e9ee", lw=0.7, zorder=3)

    ax.text(p2_x + 1.4, 14.8, "T2: canonical shared prefix + short suffix", fontsize=6.2,
            fontweight="bold", color=TEAL, va="center", zorder=5)

    pref_w = 21.0
    rbox(px0 - 0.35, 7.6, pref_w + 0.7, 5.9, fc=TEAL_LIGHT, ec=TEAL, lw=0.8, ls="--", rad=0.45, zorder=3)
    for i, aname in enumerate(["A1", "A2", "A3"]):
        ry = 11.85 - i * 1.9
        ax.text(p2_x + 1.4, ry + 0.62, aname, fontsize=5.8, color=DARK, va="center")
        rbox(px0, ry, 2.3, 1.25, fc=TEAL_DARK, ec="white", lw=0.35, rad=0.22, zorder=4)
        ax.text(px0 + 1.15, ry + 0.62, "Q", fontsize=5.3, color="white", ha="center", va="center", fontweight="bold", zorder=5)
        rbox(px0 + 2.5, ry, pref_w - 2.5, 1.25, fc=TEAL, ec="white", lw=0.35, rad=0.22, zorder=4)
        ax.text(px0 + 2.5 + (pref_w - 2.5) / 2, ry + 0.62, "Fixed-order R1 replies (A1..A6)",
                fontsize=5.35, color="white", ha="center", va="center", zorder=5)
        sx = px0 + pref_w + 0.7
        rbox(sx, ry, 5.1, 1.25, fc=ORANGE_MID, ec=ORANGE, lw=0.45, rad=0.22, zorder=4)
        ax.text(sx + 2.55, ry + 0.62, f"role {aname}", fontsize=5.1, color=DARK, ha="center", va="center", fontweight="bold", zorder=5)

    ax.text(p2_x + p2_w / 2, py + 1.35, "APC reuses KV blocks (80–85% hit) → lower GPU-s/q",
            fontsize=5.65, color=DARK, ha="center", va="center", zorder=5)

    # Panel (c): T3 Serving Engine
    ax.text(p3_x + 1.4, 24.3, "Attention backend (BF16 KV)", fontsize=6.2,
            fontweight="bold", color=DARK, va="center", zorder=5)

    cx0 = p3_x + 1.4
    bar_x = cx0 + 7.2
    ax.text(cx0, 22.1, "FA2", fontsize=5.8, color=MUTED, va="center", fontweight="bold")
    rbox(bar_x, 21.35, 7.45, 1.5, fc=BLUE, ec="white", lw=0.35, rad=0.25, zorder=4)
    ax.text(bar_x + 3.72, 22.1, "Attn 55%", fontsize=5.3, color="white", ha="center", va="center", fontweight="bold", zorder=5)
    rbox(bar_x + 7.55, 21.35, 5.85, 1.5, fc=ORANGE_MID, ec="white", lw=0.35, rad=0.25, zorder=4)
    ax.text(bar_x + 7.55 + 2.92, 22.1, "GEMM+", fontsize=5.0, color=DARK, ha="center", va="center", zorder=5)
    ax.text(bar_x + 14.0, 22.1, "99 s", fontsize=5.5, color=MUTED, va="center")

    ax.text(cx0, 19.6, "FlashInfer", fontsize=5.75, color=BLUE, va="center", fontweight="bold")
    rbox(bar_x, 18.85, 5.55, 1.5, fc=BLUE, ec="white", lw=0.35, rad=0.25, zorder=4)
    ax.text(bar_x + 2.77, 19.6, "Attn 49%", fontsize=5.05, color="white", ha="center", va="center", fontweight="bold", zorder=5)
    rbox(bar_x + 5.65, 18.85, 5.6, 1.5, fc=ORANGE_MID, ec="white", lw=0.35, rad=0.25, zorder=4)
    ax.text(bar_x + 5.65 + 2.8, 19.6, "GEMM+", fontsize=5.0, color=DARK, ha="center", va="center", zorder=5)
    ax.text(bar_x + 11.8, 19.6, "83 s (−16%)", fontsize=5.35, color=TEAL, va="center", fontweight="bold")

    ax.plot([p3_x + 1.4, p3_x + p3_w - 1.4], [17.45, 17.45], color="#e5e9ee", lw=0.7, zorder=3)

    ax.text(p3_x + 1.4, 16.05, "KV cache precision (FlashInfer)", fontsize=6.2,
            fontweight="bold", color=DARK, va="center", zorder=5)

    mx1 = p3_x + 1.5
    mw = 11.0
    my = 7.7
    mh = 6.9
    rbox(mx1, my, mw, mh, fc="white", ec=BORDER, lw=0.75, rad=0.5, zorder=3)
    ax.text(mx1 + mw / 2, my + 5.65, "BF16 KV", fontsize=6.2, fontweight="bold", color=DARK, ha="center", va="center", zorder=5)
    for k in range(4):
        rbox(mx1 + 0.9 + k * 2.35, my + 2.85, 2.0, 1.55, fc=GRAY_BAR, ec="none", rad=0.2, zorder=4)
    ax.text(mx1 + mw / 2, my + 1.25, "1× pool (~80k tok)", fontsize=5.15, color=MUTED, ha="center", va="center", zorder=5)

    arr_kv = FancyArrowPatch((mx1 + mw + 0.4, my + mh / 2), (mx1 + mw + 3.2, my + mh / 2),
                             arrowstyle="-|>,head_length=3.4,head_width=2.1", color=ORANGE, lw=1.1, zorder=5)
    ax.add_patch(arr_kv)
    ax.text(mx1 + mw + 1.8, my + mh / 2 + 1.45, "2×", fontsize=6.3, fontweight="bold", color=ORANGE, ha="center")

    mx2 = mx1 + mw + 3.6
    rbox(mx2, my, mw, mh, fc=ORANGE_LIGHT, ec=ORANGE, lw=0.8, rad=0.5, zorder=3)
    ax.text(mx2 + mw / 2, my + 5.65, "FP8 KV", fontsize=6.2, fontweight="bold", color=ORANGE, ha="center", va="center", zorder=5)
    for r in range(2):
        for k in range(4):
            rbox(mx2 + 0.9 + k * 2.35, my + 2.65 + r * 0.98, 2.0, 0.78, fc=ORANGE, ec="none", rad=0.16, zorder=4)
    ax.text(mx2 + mw / 2, my + 1.25, "2× pool (~160k tok)", fontsize=5.15, color=DARK, ha="center", va="center", zorder=5)

    ax.text(p3_x + p3_w / 2, py + 1.35, "Cuts preemptions; FP8 gain depends on GPU",
            fontsize=5.65, color=DARK, ha="center", va="center", zorder=5)

    # Bottom Evaluation Strip
    rbox(0.4, 0.45, 99.2, 3.2, fc="#f3f5f8", ec=BORDER, lw=0.75, rad=0.65, zorder=2)
    ax.text(1.9, 2.05, "Evaluation:", fontsize=6.15, fontweight="bold", color=DARK, va="center", zorder=5)
    items = [
        (15.5, BLUE,   "Closed-loop (C=1, 32)",     "GPU-s/q, JCT, Nsight"),
        (43.5, TEAL,   "Open-loop Poisson",          "goodput & λ* (30 s / 60 s SLO)"),
        (73.0, ORANGE, "NVML 20 Hz + Paired Tests",  "energy (J/q) & McNemar / TOST"),
    ]
    for ix, dot_col, k, v in items:
        ax.plot(ix, 2.05, marker="o", markersize=3.5, color=dot_col, zorder=5)
        ax.text(ix + 1.15, 2.6, k, fontsize=5.8, fontweight="bold", color=DARK, va="center", zorder=5)
        ax.text(ix + 1.15, 1.42, v, fontsize=5.35, color=MUTED, va="center", zorder=5)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT / "method_overview.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(OUT / "method_overview.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
