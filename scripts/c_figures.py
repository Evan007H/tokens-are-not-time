#!/usr/bin/env python
"""Create the Module C cache figure and compact LaTeX tables from analysis CSVs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables/module_c"
FIGURES = ROOT / "report/figures"
REPORT_TABLES = ROOT / "report/tables"
LABELS = {"sc": "SC", "moa": "MoA", "dense_mad": "Dense", "sparse_mad": "Sparse"}


def final_figure(frame):
    panels = [
        ("final_c2_layouts", "layout", ["baseline", "shared", "shared_revision",
          "shared_revision_concise"], ["Baseline", "Shared", "Revision", "Revision + concise"],
         "Dense debate  /  default KV budget"),
        ("final_c3_routing", "routing", ["ring", "random"], ["Ring", "Random"],
         "Sparse debate  /  11 GiB KV"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.65), layout="constrained")
    for ax, (suite, key, order, labels, title) in zip(axes, panels):
        data = frame[(frame.suite == suite) & (frame.concurrency == 32)].set_index(key).loc[order]
        if len(data) != len(order) or not data.seeds.eq("0 1 2").all():
            raise ValueError(f"Incomplete or duplicate arms in {suite}")
        means = data.gpu_s_per_q_mean
        bars = ax.barh(labels, means, xerr=data.gpu_s_per_q_sd, height=0.55,
                       color=["#526780"]*(len(order)-1) + ["#097969"], capsize=3)
        ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
        ax.set(xlim=(0, 3.4), xticks=[0, 1, 2, 3], xlabel="Full-run GPU-seconds per question")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e6ec")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"c_final.{ext}", dpi=180, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    accuracy = pd.read_csv(TABLES / "followup/accuracy.csv")
    primary = accuracy[accuracy.label.isin(["gsm8k apc_on", "mmlu_pro apc_on"])]
    if len(primary) != 2 or (accuracy.family == "T2").sum() != 14:
        raise ValueError("Expected two primary conditions and the combined 14-test layout family")
    lines = [
        r"\begin{table}[t]", r"\centering\footnotesize",
        r"\caption{Paired dense MAD layout accuracy on A100, FA2, BF16, APC on, 32 jobs, 300 questions and three seeds. Differences and 95\% CIs in percentage points; adjusted TOST uses the exploratory $\pm3$ pp margin across 14 T2 tests.}",
        r"\label{tab:final-c-accuracy}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Dataset & Base (\%) & T2 (\%) & $\Delta$ [95\% CI] & TOST $p$\\", r"\midrule",
    ]
    for row in primary.itertuples():
        label = "GSM8K" if row.dataset == "gsm8k" else "MMLU-Pro"
        pval = row.tost_p_holm
        if 0 < pval < 0.001:
            mantissa, exponent = f"{pval:.1e}".split("e")
            formatted = rf"${mantissa}\times 10^{{{int(exponent)}}}$"
        else:
            formatted = f"${pval:.2g}$"
        lines.append(f"{label} & {100*row.baseline_mean:.2f} & {100*row.variant_mean:.2f} & "
                     f"${100*row.delta:+.2f}$ [${100*row.delta_ci_low:.2f}$, ${100*row.delta_ci_high:.2f}$] & "
                     f"{formatted} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (REPORT_TABLES / "c_accuracy.tex").write_text("\n".join(lines) + "\n")
    performance = pd.read_csv(TABLES / "performance_summary.csv")
    final_figure(performance)
    cache = performance[(performance.suite == "midterm_fp8kv") &
                        (performance.engine == "apc_on_flashinfer_bf16_kv11g")].copy()
    cache["label"] = [LABELS[t] + (" + T2" if l == "shared" else "")
                      for t,l in zip(cache.topology,cache.layout)]
    cache = cache.set_index("label").loc[["SC", "MoA", "Sparse", "Dense", "Dense + T2"]]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), layout="constrained")
    for ax, metric, title, scale in zip(axes,
            ("srv_prefix_hit_rate", "srv_preemptions", "gpu_s_per_q_steady"),
            ("Prefix hit rate (%)", "Preemptions per run", "Steady-state GPU-s/question"),
            (100, 1, 1)):
        ax.bar(cache.index, cache[metric+"_mean"]*scale,
               yerr=cache[metric+"_sd"]*scale, capsize=3,
               color=["#66788a"]*4+["#147d75"])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        ax.spines[["top","right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"c_cache.{ext}", dpi=180, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
