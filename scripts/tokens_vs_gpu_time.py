#!/usr/bin/env python3
"""Plot measured tokens and GPU time with across-seed error bars."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analyze import load_runs
from make_figures import COLOR, style

ROOT = Path(__file__).resolve().parents[1]
PANELS = [
    ("1 job · default attention", "midterm_latency", "apc_on", "gsm8k", 1, 50),
    ("32 jobs · default attention", "midterm_throughput", "apc_on", "gsm8k", 32, 300),
    ("32 jobs · FlashInfer", "midterm_fp8kv", "apc_on_flashinfer_bf16", "gsm8k", 32, 300),
    ("32 jobs · FlashInfer, 11 GiB KV", "midterm_fp8kv",
     "apc_on_flashinfer_bf16_kv11g", "gsm8k", 32, 300),
]
PANEL_FIELDS = ("label", "suite", "engine", "dataset", "concurrency", "n_questions")
SERIES = [
    ("sc", "T1", "SC"),
    ("moa", "T1", "MoA"),
    ("sparse_mad", "T1", "Sparse MAD"),
    ("dense_mad", "T1", "Dense MAD"),
    ("dense_mad", "T1+T2", "Dense MAD + T2"),
]
MEASURES = ["total_tok_per_q", "gpu_s_per_q"]


def collect_points(runs, panels, preview, complete_only=False):
    points, comparisons, incomplete = [], [], []
    for panel_index, (label, suite, engine, dataset, concurrency, n_questions) in enumerate(panels):
        mask = ((runs["suite"] == suite) & (runs["engine"] == engine)
                & (runs["dataset"] == dataset) & (runs["concurrency"] == concurrency)
                & (runs["n_questions"] == n_questions))
        subset = runs.loc[mask]
        measured = {}
        for topology, optimization, name in SERIES:
            group = subset.loc[(subset["topology"] == topology) & (subset["opt"] == optimization)]
            if group["seed"].duplicated().any():
                raise ValueError(f"{label}, {name}: duplicate seed; narrow the panel selection")
            values = group.set_index("seed")[MEASURES]
            if not np.isfinite(values.to_numpy()).all() or (values <= 0).any().any():
                raise ValueError(f"{label}, {name}: invalid token or GPU time measurements")
            if len(values) != 3:
                incomplete.append(f"{label}, {name}: found {len(values)} seeds")
            if values.empty or (complete_only and len(values) != 3):
                continue
            measured[name] = values
            mean, sd = values.mean(), values.std(ddof=1)
            points.append({
                "panel_index": panel_index, "condition": label, "series": name,
                "topology": topology, "optimization": optimization, "suite": suite,
                "engine": engine, "dataset": dataset, "concurrency": concurrency,
                "n_questions": n_questions, "n_seeds": len(values),
                "seeds": "|".join(str(s) for s in sorted(values.index)),
                "tokens_mean": mean.iloc[0], "tokens_sd": sd.iloc[0],
                "gpu_mean": mean.iloc[1], "gpu_sd": sd.iloc[1],
            })
        if len({frozenset(v.index) for v in measured.values()}) > 1 and not preview:
            message = f"{label}: series do not have the same seed IDs"
            if complete_only:
                raise ValueError(message)
            incomplete.append(message)
        if complete_only and len(measured) < 2:
            raise ValueError(f"{label}: need at least two complete three-seed series")

        for left, right in combinations(measured, 2):
            a, b = measured[left].align(measured[right], join="inner", axis=0)
            if a.empty:
                continue
            a_mean, b_mean = a.mean(), b.mean()
            relative = b_mean / a_mean - 1
            comparisons.append({
                "condition": label, "a": left, "b": right, "n_paired_seeds": len(a),
                "a_tokens_per_q": a_mean.iloc[0], "b_tokens_per_q": b_mean.iloc[0],
                "a_gpu_s_per_q": a_mean.iloc[1], "b_gpu_s_per_q": b_mean.iloc[1],
                "b_minus_a_token_pct": 100 * relative.iloc[0],
                "b_minus_a_gpu_pct": 100 * relative.iloc[1],
                "rank_reversal": bool(relative.iloc[0] * relative.iloc[1] < 0),
            })

    if incomplete and not (preview or complete_only):
        raise ValueError("the final figure requires three matched seeds per series:\n  "
                         + "\n  ".join(incomplete))
    if not points:
        raise ValueError("no records match the figure panels")
    for message in incomplete:
        print(f"{'Excluded' if complete_only else 'Preview'}: {message}")
    return pd.DataFrame(points), pd.DataFrame(comparisons)


def plot(points, panels, preview, gpu, agents, rounds, complete_only=False):
    n_rows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(7.15, 2.25 * n_rows + 1.05),
                             squeeze=False, sharex=True)
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.16, top=0.80,
                        wspace=0.25, hspace=0.43)
    token_upper = (points["tokens_mean"] + points["tokens_sd"].fillna(0)).max()
    for index, (label, _, _, dataset, _, n_questions) in enumerate(panels):
        ax = axes.flat[index]
        style(ax, grid_axis="both")
        ax.set_title(f"{label}\n{dataset.upper().replace('_', '-')} · {n_questions} questions",
                     loc="left", pad=7)
        panel_points = points.loc[points["panel_index"] == index]
        gpu_upper = (panel_points["gpu_mean"] + panel_points["gpu_sd"].fillna(0)).max()
        ax.set_ylim(0, 1.14 * gpu_upper if pd.notna(gpu_upper) else 1)
        ax.set_xlim(0, 1.10 * token_upper / 1000)
        if index % 2 == 0:
            ax.set_ylabel("GPU seconds / question")
        for row in panel_points.itertuples():
            color = COLOR[row.topology]
            marker = "D" if row.optimization == "T1+T2" else "o"
            ax.errorbar(
                row.tokens_mean / 1000, row.gpu_mean,
                xerr=None if pd.isna(row.tokens_sd) else row.tokens_sd / 1000,
                yerr=None if pd.isna(row.gpu_sd) else row.gpu_sd,
                color=color, marker=marker, linestyle="none", markersize=5,
                markerfacecolor=color if row.n_seeds == 3 else "white",
                capsize=2, elinewidth=0.9,
            )
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)

    handles = [
        Line2D([], [], color=COLOR[topology], marker="D" if opt == "T1+T2" else "o",
               linestyle="none", markersize=5, label=name)
        for topology, opt, name in SERIES
    ]
    fig.suptitle("Tokens vs. GPU time", x=0.13, y=0.98, ha="left", fontsize=13, weight="bold")
    fig.text(0.13, 0.925, f"{gpu.replace('NVIDIA ', '')}  ·  N = {agents}, R = {rounds}",
             fontsize=8)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.12, 0.898), ncol=5)
    fig.supxlabel("Total tokens / question (thousands)", y=0.094, fontsize=8)
    note = "Error bars show ±1 SD across seeds. Circles use T1; the diamond uses T1+T2."
    if complete_only:
        excluded = len(panels) * len(SERIES) - len(points)
        note += f"\nAvailable subset: {excluded} series with incomplete seed coverage excluded."
    if preview:
        note += "\nPreview: hollow markers have fewer than 3 seeds in this snapshot."
    fig.text(0.13, 0.022, note, fontsize=7, color="#52514e")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "report/figures")
    parser.add_argument("--table-dir", type=Path, default=ROOT / "results/tables")
    parser.add_argument("--panels", type=Path, help="JSON array of panel selections")
    parser.add_argument("--gpu", default="NVIDIA A100-SXM4-80GB")
    parser.add_argument("--agents", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="allow incomplete seed coverage")
    mode.add_argument("--complete-only", action="store_true",
                      help="plot only complete three-seed series; label as available subset")
    args = parser.parse_args()
    try:
        panels = (PANELS if args.panels is None else
                  [tuple(p[field] for field in PANEL_FIELDS)
                   for p in json.loads(args.panels.read_text())])
        if not panels:
            raise ValueError("specify at least one panel")
        runs = load_runs(str(args.runs))
        if runs.empty:
            raise ValueError(f"no recorded runs found in {args.runs}")
        runs = runs.loc[(runs["gpu"] == args.gpu) & (runs["n_agents"] == args.agents)
                        & (runs["rounds"] == args.rounds)]
        points, comparisons = collect_points(runs, panels, args.preview, args.complete_only)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    stem = "tokens_vs_gpu_time" + ("_preview" if args.preview else
                                     "_available" if args.complete_only else "")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    points.to_csv(args.table_dir / f"{stem}_points.csv", index=False)
    comparisons.to_csv(args.table_dir / f"{stem}_rankings.csv", index=False)
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": stem}):
        fig = plot(points, panels, args.preview, args.gpu, args.agents, args.rounds,
                   args.complete_only)
        for ext in ("pdf", "png", "svg"):
            metadata = {"Date": None} if ext == "svg" else None
            fig.savefig(args.figure_dir / f"{stem}.{ext}", metadata=metadata, bbox_inches=None)
        plt.close(fig)

    if not comparisons.empty:
        for row in comparisons.loc[comparisons["rank_reversal"]].itertuples():
            print(f"{row.condition}: {row.b} vs {row.a}: tokens {row.b_minus_a_token_pct:+.1f}%, "
                  f"GPU time {row.b_minus_a_gpu_pct:+.1f}% ({row.n_paired_seeds} matched seeds)")


if __name__ == "__main__":
    main()
