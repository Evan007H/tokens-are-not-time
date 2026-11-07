#!/usr/bin/env python
"""Figures for the report (PDF + PNG in report/figures/).

Topology colors are fixed across all figures (color follows the entity):
SC blue, dense MAD orange, sparse MAD aqua, MoA yellow (first four slots of the
reference categorical palette, validated for adjacent pairs).
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from analyze import TOPO_LABEL, load_runs  # noqa: E402

SHORT = {"sc": "SC", "dense_mad": "Dense", "sparse_mad": "Sparse", "moa": "MoA"}

FIG = os.path.join(REPO, "report", "figures")
COLOR = {"sc": "#2a78d6", "dense_mad": "#eb6834", "sparse_mad": "#1baf7a", "moa": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PHASE_COLOR = {"prefill": "#6250d6", "decode": "#52514e", "idle": "#c3c2b7"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "text.color": INK, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    print("wrote", name)


def pick(df, **kw):
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def value(df, topo, col, **kw):
    r = pick(df, topology=topo, **kw)
    return float(r[col].mean()) if len(r) else np.nan


SETTINGS = [
    # label, suite, metric, engine, opt (the dense reference uses the same engine and opt)
    ("Tokens", "midterm_throughput", "total_tok_per_q", "apc_on", "T1"),
    ("API price\n(out = 4x in)", "midterm_throughput", "price_tok_per_q", "apc_on", "T1"),
    ("1 job\nbaseline", "midterm_latency", "gpu_s_per_q", "apc_off", "baseline"),
    ("1 job\nT1", "midterm_latency", "gpu_s_per_q", "apc_on", "T1"),
    ("32 jobs\nbaseline", "midterm_throughput", "gpu_s_per_q_steady", "apc_on", "baseline"),
    ("32 jobs\nT1", "midterm_throughput", "gpu_s_per_q_steady", "apc_on", "T1"),
    ("32 jobs, T1\nFP8 KV", "midterm_fp8kv", "gpu_s_per_q_steady", "apc_on_fp8kv", "T1"),
    ("32 jobs, T1\n11 GiB KV", "midterm_throughput", "gpu_s_per_q_steady", "apc_on_kv11g", "T1"),
]


def tokens_vs_time_table(df) -> pd.DataFrame:
    """Relative cost (dense MAD with the original layout = 1) for each setting."""
    rows = []
    for label, suite, col, eng, opt in SETTINGS:
        d = df[(df["suite"] == suite) & (df["engine"] == eng)]
        ref = value(d, "dense_mad", col, opt=opt)
        row = {"setting": label.replace("\n", " "), "metric": col, "dense_ref": ref}
        for t in ["sc", "sparse_mad", "moa"]:
            row[t] = value(d, t, col, opt=opt) / ref if ref else np.nan
        # T2 was always measured together with T1, so it is shown only against a T1 reference.
        row["dense_t2"] = value(d, "dense_mad", col, opt="T1+T2") / ref if (ref and opt == "T1") else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fig_tokens_vs_time(df):
    """Cost of each topology relative to dense MAD: token proxies vs measured GPU time."""
    tab = tokens_vs_time_table(df)
    tab.to_csv(os.path.join(REPO, "results", "tables", "tokens_vs_time.csv"), index=False, float_format="%.4f")
    series = [("sc", TOPO_LABEL["sc"], None), ("sparse_mad", TOPO_LABEL["sparse_mad"], None),
              ("moa", TOPO_LABEL["moa"], None), ("dense_t2", "Dense MAD + T2", "////")]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    width = 0.2
    xs = np.arange(len(tab))
    for k, (key, lab, hatch) in enumerate(series):
        vals = tab[key].to_numpy(dtype=float)
        pos = xs + (k - 1.5) * (width + 0.015)
        color = COLOR["dense_mad"] if key == "dense_t2" else COLOR[key]
        ok = np.isfinite(vals)
        ax.bar(pos[ok], vals[ok], width, color=color if not hatch else "white",
               edgecolor=color if hatch else "white", hatch=hatch, linewidth=0.8 if hatch else 0.6, label=lab)
        for p, v in zip(pos, vals):
            if np.isfinite(v):
                ax.text(p, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5, color=INK2, rotation=90)
    ax.axhline(1.0, color=COLOR["dense_mad"], linewidth=1.0)
    ax.text(len(tab) - 0.5, 1.03, "Dense MAD = 1", color=INK2, fontsize=6.5, ha="right", va="bottom")
    ax.axvline(1.5, color=GRID, linewidth=0.8)
    ax.set_xticks(xs, [s[0] for s in SETTINGS])
    ax.set_ylabel("Cost relative to dense MAD")
    ax.set_ylim(0, max(1.3, float(np.nanmax(tab[["sc", "sparse_mad", "moa", "dense_t2"]].to_numpy())) + 0.2))
    style(ax)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.17))
    save(fig, "fig_tokens_vs_time")


def fig_latency_breakdown(df):
    """Wall-time phases of one job (latency setting, APC on): baseline vs T1."""
    lat = df[(df["suite"] == "midterm_latency") & (df["engine"] == "apc_on")]
    rows = []
    for t in ["sc", "dense_mad", "sparse_mad", "moa"]:
        for opt, lab in [("baseline", "baseline"), ("T1", "T1")]:
            r = pick(lat, topology=t, opt=opt)
            if len(r):
                r = r.iloc[0]
                rows.append((f"{TOPO_LABEL[t]}, {lab}", r["phase_prefill_s"], r["phase_decode_s"], r["phase_idle_s"]))
        r = pick(lat, topology=t, opt="T1+T2")
        if len(r):
            r = r.iloc[0]
            rows.append((f"{TOPO_LABEL[t]}, T1+T2", r["phase_prefill_s"], r["phase_decode_s"], r["phase_idle_s"]))
    if not rows:
        return
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(rows) + 0.7))
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    # Idle time (no call in flight) is below 0.01 s per job in every run, so it is
    # stated in the caption instead of drawn.
    for k, ph in enumerate(["prefill", "decode"]):
        vals = np.array([r[1 + k] for r in rows])
        ax.barh(y, vals, left=left, height=0.7, color=PHASE_COLOR[ph], label=ph, edgecolor="white", linewidth=0.5)
        left += vals
    for yi, tot in zip(y, left):
        ax.text(tot + 0.2, yi, f"{tot:.1f}", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("Mean job completion time (s)")
    ax.set_xlim(0, left.max() * 1.15)
    style(ax, "x")
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_latency_breakdown")


def fig_throughput(df):
    """GPU-seconds per question at 32 jobs in flight, per engine configuration."""
    thr = df[df["suite"] == "midterm_throughput"]
    engines = [("apc_off", "APC off"), ("apc_on", "APC on"), ("apc_on_kv11g", "APC on, 11 GiB KV")]
    engines = [e for e in engines if (thr["engine"] == e[0]).any()]
    if not engines:
        return
    fig, axes = plt.subplots(1, len(engines), figsize=(7.0, 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    opts = [("baseline", 0.45, None), ("T1", 1.0, None), ("T1+T2", 1.0, "////")]
    topos = ["sc", "dense_mad", "sparse_mad", "moa"]
    for ax, (eng, title) in zip(axes, engines):
        d = thr[thr["engine"] == eng]
        x = np.arange(len(topos))
        w = 0.27
        for k, (opt, alpha, hatch) in enumerate(opts):
            vals = [value(d, t, "gpu_s_per_q_steady", opt=opt) for t in topos]
            for xi, t, v in zip(x, topos, vals):
                if np.isfinite(v):
                    ax.bar(xi + (k - 1) * w, v, w * 0.92, color=COLOR[t], alpha=alpha, hatch=hatch,
                           edgecolor="white" if not hatch else INK2, linewidth=0.4)
        ax.set_xticks(x, [SHORT[t] for t in topos])
        ax.set_title(title)
        style(ax)
    axes[0].set_ylabel("GPU-seconds per question")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=INK2, alpha=0.45, label="baseline (sequential)"),
               Patch(facecolor=INK2, label="T1 (dependency-aware)"),
               Patch(facecolor="white", edgecolor=INK2, hatch="////", label="T1+T2 (dense only)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "fig_throughput")


def fig_prefill(df):
    """Prompt tokens per question split into cached and recomputed (APC on, T1, throughput)."""
    thr = df[(df["suite"] == "midterm_throughput") & (df["engine"] == "apc_on")]
    rows = []
    for t in ["sc", "dense_mad", "sparse_mad", "moa"]:
        r = pick(thr, topology=t, opt="T1")
        if len(r):
            rows.append((SHORT[t], t, r.iloc[0]))
    r = pick(thr, topology="dense_mad", opt="T1+T2")
    if len(r):
        rows.append(("Dense+T2", "dense_mad", r.iloc[0]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    x = np.arange(len(rows))
    unc = np.array([r[2]["uncached_prompt_tok_per_q"] for r in rows]) / 1000
    cac = np.array([r[2]["cached_tok_per_q"] for r in rows]) / 1000
    out = np.array([r[2]["completion_tok_per_q"] for r in rows]) / 1000
    for xi, (lab, t, _), u, c in zip(x, rows, unc, cac):
        ax.bar(xi - 0.17, u, 0.32, color=COLOR[t], edgecolor="white", linewidth=0.5)
        ax.bar(xi - 0.17, c, 0.32, bottom=u, color=COLOR[t], alpha=0.35, edgecolor="white", linewidth=0.5)
        ax.text(xi - 0.17, u + c + 0.3, f"{c / (u + c):.0%}", ha="center", fontsize=5.5, color=INK2)
    ax.bar(x + 0.17, out, 0.32, color=INK2, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylabel("Thousand tokens per question")
    style(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=INK2, alpha=1.0, label="output tokens"),
                       Patch(facecolor="#9a9994", label="prompt, recomputed"),
                       Patch(facecolor="#9a9994", alpha=0.35, label="prompt, from prefix cache")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig_prefill")


def main():
    df = load_runs(os.path.join(REPO, "results", "runs"))
    if df.empty:
        print("no runs")
        return
    for f in (fig_tokens_vs_time, fig_latency_breakdown, fig_throughput, fig_prefill):
        try:
            f(df)
        except Exception as e:  # keep producing the other figures
            print(f"{f.__name__} failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
