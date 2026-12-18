"""Run python scripts/plot_part_d.py from the repository root after analyze_d2.py."""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(os.getenv("PART_D_FIGURES", "report/figures"))
out.mkdir(parents=True, exist_ok=True)
blue, orange, green, gray = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
plt.rcParams.update({"font.family":"serif", "font.size":8, "legend.fontsize":7,
                     "legend.frameon":False, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.edgecolor":gray, "pdf.fonttype":42})
labels = ["SC", "Dense", "Dense + T2", "Sparse", "MoA"]
work = ["sc", "dense_mad", "dense_mad", "sparse_mad", "moa"]
layouts = ["baseline", "baseline", "shared", "baseline", "baseline"]
engines = ["fa2_bf16", "flashinfer_bf16", "flashinfer_fp8"]


def chart(title, axis="y"):
    fig, ax = plt.subplots(figsize=(3.65, 2.45))
    fig.subplots_adjust(left=.15, bottom=.19, right=.98, top=.76)
    fig.suptitle(title, fontsize=9, y=.99)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#e4e3df", lw=.6)
    ax.tick_params(length=0, labelsize=7, pad=4)
    return fig, ax


def save(fig, ax, name, cols):
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=cols,
              columnspacing=1, handlelength=1.2, handletextpad=.4, borderaxespad=0)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, metadata={"CreationDate":None} if ext=="pdf" else {})
    plt.close(fig)


def kernels():
    rows = json.loads(Path("results/tables/final_t3_profile/nsys_summary.json").read_text())
    data = [next(r for r in rows if Path(r["report"]).name.startswith(e+"_")) for e in engines]
    totals = np.array([r["kernel_time_s"] for r in data])
    fig, ax = chart("A100  /  Dense MAD kernel time")
    base = np.zeros(3)
    for key, name, color in [("attention","Attention",blue), ("gemm","GEMM",orange),
                             (None,"Other kernels","#c3c2b7")]:
        vals = totals * [r["share"][key] for r in data] if key else totals-base
        bars = ax.bar(range(3), vals, bottom=base, width=.62, label=name, color=color)
        if key:
            ax.bar_label(bars, fmt="%.2f", label_type="center", color="white", fontsize=7)
        base += vals
    for i, t in enumerate(totals):
        ax.text(i, t+2, f"{t:.2f}", ha="center", fontsize=7)
    ax.set(ylim=(0,114), ylabel="Cumulative kernel time (s)")
    ax.set_xticks(range(3), ["FA2\nBF16","FlashInfer\nBF16","FlashInfer\nFP8"])
    save(fig, ax, "d1_kernels", 3)


def a100():
    with open("results/tables/d2_pairs.csv") as f:
        rows = list(csv.DictReader(f))
    costs = []
    for budget in ("full", "11 GiB"):
        group = []
        for w, layout in zip(work, layouts):
            runs = [r for r in rows if (r["topology"],r["layout"],r["kv_budget"])==(w,layout,budget)]
            assert sorted(r["seed"] for r in runs)==["0","1","2"]
            assert all(r[p+"_n_errors"]=="0" and r["n_questions"]=="300"
                       for r in runs for p in ("bf16","fp8"))
            group.append([np.mean([float(r[p+"_gpu_s_per_q_steady"]) for r in runs])
                          for p in ("bf16","fp8")])
        costs.append(group)
    bf, fp = np.array(costs).transpose(2,0,1)
    savings = 100*(1-fp/bf)
    print("D2 savings", savings.round(1))
    fig, ax = chart("A100  /  FP8 savings by KV cache budget", "x")
    fig.subplots_adjust(left=.2, right=.94)
    y = np.arange(5)
    for i, (name,color) in enumerate([("Default",gray),("11 GiB",blue)]):
        bars = ax.barh(y+(i-.5)*.38, savings[i], height=.34, color=color, label=name)
        ax.bar_label(bars, fmt="%+.1f", padding=2, fontsize=6.5)
    ax.axvline(0, color=gray, lw=.7)
    ax.set_yticks(y, labels)
    ax.set(xlim=(-30,32), xlabel="GPU time saved per question (%)")
    ax.invert_yaxis()
    save(fig, ax, "d2_fp8_savings", 2)
    return bf


def l4():
    values = np.empty((3,5,3))
    for i, engine in enumerate(engines):
        suite = "fp8" if engine.endswith("fp8") else "throughput"
        root = Path("results/runs/final_t3_l4_"+suite)/engine
        for j, (w,layout) in enumerate(zip(work, layouts)):
            for seed in range(3):
                run = root/f"gsm8k-{w}-N6R3-dag-{layout}-C32-q150-s{seed}"
                s = json.loads((run/"summary.json").read_text())
                assert s["n_jobs"]==150 and s["n_errors"]==0
                values[i,j,seed] = s["gpu_s_per_q_steady"]
    means = values.mean(axis=2)
    print("D4 means", means.round(2))
    fig, ax = chart("L4  /  Serving cost at 32 concurrent jobs")
    x = np.arange(5)
    for i, (name,color) in enumerate(zip(["FA2 BF16","FlashInfer BF16","FlashInfer FP8"],[gray,blue,green])):
        ax.bar(x+(i-1)*.26, means[i], width=.24, color=color, label=name,
               yerr=values[i].std(axis=1,ddof=1), error_kw=dict(lw=.7,capsize=1.5))
    ax.set_xticks(x, labels)
    ax.set(ylabel="GPU-seconds per question", ylim=(0,24))
    save(fig, ax, "d4_l4_cost", 3)
    return means[1]


def platforms(bf, l4bf):
    fig, ax = chart("FlashInfer BF16  /  Workload ranking")
    x = np.arange(3)
    for j, color, offset in [(2,orange,-.18),(3,green,.18)]:
        vals = [*bf[:,j],l4bf[j]]
        print("D3",labels[j],np.round(vals,2))
        bars = ax.bar(x+offset, vals, width=.34, color=color, label=labels[j])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
    ax.set_xticks(x, ["A100\nDefault","A100\n11 GiB","L4\nDefault"])
    ax.set(ylabel="GPU-seconds per question", ylim=(0,12))
    save(fig, ax, "d3_platforms", 2)


if __name__ == "__main__":
    kernels()
    platforms(a100(), l4())
