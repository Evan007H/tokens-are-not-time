#!/usr/bin/env python
"""LaTeX tables for the report (report/tables/*.tex) and paired accuracy tests
(results/tables/mcnemar.csv)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from analyze import TOPO_LABEL, load_jobs, load_runs, mcnemar  # noqa: E402

OUT = os.path.join(REPO, "report", "tables")
TOPOS = ["sc", "dense_mad", "sparse_mad", "moa"]
OPT_LABEL = {"baseline": "baseline", "T1": "T1", "T1+T2": "T1+T2", "round/baseline": "round-sync."}


def fmt(v, nd=1, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{100 * v:.0f}\\%" if pct else f"{v:,.{nd}f}"


def goodput(run_dir: str, slo_s: float, makespan: float) -> float:
    jobs = load_jobs(run_dir)
    return float((jobs["jct"] <= slo_s).sum() / makespan * 60.0)


def latency_table(df: pd.DataFrame) -> str:
    d = df[(df["suite"] == "midterm_latency")]
    rows = []
    for t in TOPOS:
        for eng, opt, lab in [("apc_off", "baseline", "baseline, APC off"), ("apc_on", "baseline", "baseline, APC on"),
                              ("apc_on", "round/baseline", "round-sync."), ("apc_on", "T1", "T1"),
                              ("apc_on", "T1+T2", "T1+T2")]:
            r = d[(d["topology"] == t) & (d["engine"] == eng) & (d["opt"] == opt)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append(" & ".join([
                TOPO_LABEL[t] if lab.startswith("baseline, APC off") else "", lab,
                fmt(r["accuracy"], pct=True),
                fmt(r["prompt_tok_per_q"] / 1000, 1), fmt(r["completion_tok_per_q"] / 1000, 2),
                fmt(r["cached_tok_per_q"] / r["prompt_tok_per_q"], pct=True),
                fmt(r["jct_mean_s"], 1), fmt(r["jct_p95_s"], 1),
                fmt(r["phase_prefill_s"] / r["jct_mean_s"], pct=True),
                fmt(r["running_mean"], 1),
                fmt(r["energy_j_per_q"] / 1000, 2)]) + r" \\")
        rows.append(r"\midrule")
    body = "\n".join(rows[:-1])
    return (r"""\begin{table*}[t]
\centering
\caption{Latency setting: one job at a time, 50 GSM8K questions, $N{=}6$, $R{=}3$, one A100, one seed.
Tokens are per question. ``Cached'' is the share of prompt tokens served from the prefix cache;
``prefill'' is the share of job time with a call waiting for its first token; ``batch'' is the mean
number of running sequences in the engine.}
\label{tab:latency}
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrrrrr}
\toprule
Topology & Configuration & Acc. & Prompt (k) & Output (k) & Cached & JCT (s) & p95 (s) & Prefill & Batch & kJ/q \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")


def throughput_table(df: pd.DataFrame, slo_s: float) -> str:
    d = df[(df["suite"] == "midterm_throughput")]
    rows = []
    for t in TOPOS:
        first = True
        for eng, elab in [("apc_off", "APC off"), ("apc_on", "APC on"), ("apc_on_kv11g", "11 GiB KV")]:
            for opt in ["baseline", "T1", "T1+T2"]:
                r = d[(d["topology"] == t) & (d["engine"] == eng) & (d["opt"] == opt)]
                if r.empty:
                    continue
                r = r.iloc[0]
                gp = goodput(r["run_dir"], slo_s, r["makespan_s"])
                rows.append(" & ".join([
                    TOPO_LABEL[t] if first else "", elab, OPT_LABEL[opt],
                    fmt(r["accuracy"], pct=True),
                    fmt(r["gpu_s_per_q_steady"], 2), fmt(gp, 0),
                    fmt(r["uncached_prompt_tok_per_q"] / 1000, 1), fmt(r["completion_tok_per_q"] / 1000, 2),
                    fmt(r["srv_prefix_hit_rate"], pct=True),
                    fmt(r["running_mean"], 0), fmt(r["kv_usage_max"], pct=True),
                    fmt(r["srv_preemptions"], 0),
                    fmt(r["energy_j_per_q"], 0)]) + r" \\")
                first = False
        rows.append(r"\midrule")
    body = "\n".join(rows[:-1])
    return (r"""\begin{table*}[t]
\centering
\caption{Throughput setting: 32 jobs in flight, 300 GSM8K questions, $N{=}6$, $R{=}3$, one A100, one seed.
GPU-s/q is the steady-state GPU time per question; goodput counts questions per minute whose job
finishes within """ + f"{slo_s:.0f}" + r""" s. ``Recomp.'' is prompt tokens per question that were not served from
the prefix cache; ``KV max'' is the peak KV-cache usage.}
\label{tab:throughput}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllrrrrrrrrrr}
\toprule
Topology & Engine & Dispatch & Acc. & GPU-s/q & Goodput & Recomp. (k) & Output (k) & Hit & Batch & KV max & Preempt. & J/q \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table*}
""")


def kvpath_table(df: pd.DataFrame) -> str:
    """T1 (and T1+T2) at 32 jobs across attention backend, KV dtype, and KV budget."""
    engines = [("midterm_throughput", "apc_on", "FA2", "BF16", "62"),
               ("midterm_fp8kv", "apc_on_flashinfer_bf16", "FlashInfer", "BF16", "62"),
               ("midterm_fp8kv", "apc_on_fp8kv", "FlashInfer", "FP8", "62"),
               ("midterm_throughput", "apc_on_kv11g", "FA2", "BF16", "11"),
               ("midterm_fp8kv", "apc_on_flashinfer_bf16_kv11g", "FlashInfer", "BF16", "11"),
               ("midterm_fp8kv", "apc_on_fp8kv_kv11g", "FlashInfer", "FP8", "11")]
    rows = []
    for t in TOPOS:
        for opt in (["T1", "T1+T2"] if t == "dense_mad" else ["T1"]):
            cells = []
            for suite, eng, *_ in engines:
                r = df[(df["suite"] == suite) & (df["engine"] == eng) & (df["topology"] == t) & (df["opt"] == opt)]
                if r.empty:
                    cells.append("--")
                else:
                    r = r.iloc[0]
                    mark = r"$^\dagger$" if r["srv_preemptions"] > 0 else ""
                    cells.append(fmt(r["gpu_s_per_q_steady"], 2) + mark)
            name = TOPO_LABEL[t] + (" + T2" if opt == "T1+T2" else "")
            rows.append(" & ".join([name] + cells) + r" \\")
    return (r"""\begin{table}[t]
\centering
\caption{GPU-seconds per question at 32 jobs under T1 for each attention backend and KV-cache dtype,
with the full A100 KV budget (left three columns, 62~GiB BF16 or 900k FP8 tokens) and an 11~GiB budget
(right three). $^\dagger$: the scheduler preempted requests in this run.}
\label{tab:kvpath}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Full KV budget} & \multicolumn{3}{c}{11 GiB KV budget} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Topology (T1) & FA2 & FI & FI FP8 & FA2 & FI & FI FP8 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def nsys_table() -> str | None:
    p = os.path.join(REPO, "results", "tables", "nsys_summary.json")
    if not os.path.exists(p):
        return None
    import json

    rows = []
    label = {"gsm8k-dense_mad-N6R3-sequential-baseline-C1-q2-s0": "Baseline, 1 job",
             "gsm8k-dense_mad-N6R3-dag-baseline-C1-q2-s0": "T1, 1 job",
             "gsm8k-dense_mad-N6R3-dag-baseline-C32-q32-s0": "T1, 32 jobs"}
    for r in json.load(open(p)):
        if r.get("workload") not in label:
            continue
        sh = r["share"]
        rows.append(" & ".join([label[r["workload"]], fmt(r["kernel_busy_frac"], pct=True),
                                fmt(sh.get("gemm", 0), pct=True), fmt(sh.get("attention", 0) + sh.get("kv-cache write", 0), pct=True),
                                fmt(sh.get("norm/act/rope", 0) + sh.get("other", 0), pct=True),
                                fmt(sh.get("sampling", 0), pct=True)]) + r" \\")
    return (r"""\begin{table}[t]
\centering
\caption{Nsight Systems kernel time for dense MAD ($N{=}6$, $R{=}3$, APC on) over the measured jobs.
``Busy'' is total kernel time divided by the wall time of the measured window.}
\label{tab:nsys}
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
Configuration & Busy & GEMM & Attention & Other & Sampling \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def accuracy_tests(df: pd.DataFrame) -> pd.DataFrame:
    """McNemar tests of each optimized configuration against its baseline (same questions)."""
    out = []
    # FP8 / FlashInfer runs use the same 300 GSM8K questions as the throughput suite,
    # so they are compared with the throughput suite's baseline.
    base_suite = {"midterm_fp8kv": "midterm_throughput"}
    for suite in ["midterm_throughput", "midterm_fp8kv", "midterm_mmlupro", "midterm_latency"]:
        d = df[df["suite"] == suite]
        b_all = df[df["suite"] == base_suite.get(suite, suite)]
        for t in TOPOS:
            base = b_all[(b_all["topology"] == t) & (b_all["opt"] == "baseline") & (b_all["engine"] == "apc_on")
                         & (b_all["n_agents"] == 6) & (b_all["rounds"] == 3)]
            if base.empty:
                base = b_all[(b_all["topology"] == t) & (b_all["opt"] == "T1") & (b_all["engine"] == "apc_on")
                             & (b_all["n_agents"] == 6) & (b_all["rounds"] == 3)]
            if base.empty:
                continue
            base_key = (base.iloc[0]["engine"], base.iloc[0]["opt"])
            for _, r in d[(d["topology"] == t) & (d["n_agents"] == 6) & (d["rounds"] == 3)].iterrows():
                if suite == base_suite.get(suite, suite) and (r["engine"], r["opt"]) == base_key:
                    continue  # another seed of the baseline itself
                # pair with the baseline run of the same seed when it exists
                same = base[base["seed"] == r["seed"]]
                b_row = same.iloc[0] if len(same) else base.sort_values("seed").iloc[0]
                b = load_jobs(b_row["run_dir"]).set_index("qid")["correct"].astype(int)
                o = load_jobs(r["run_dir"]).set_index("qid")["correct"].astype(int)
                res = mcnemar(b, o)
                out.append({"suite": suite, "topology": t, "baseline": f"{b_row['engine']}/{b_row['opt']}/s{b_row['seed']}",
                            "other": f"{r['engine']}/{r['opt']}", "seed": int(r["seed"]), "acc_baseline": b.mean(),
                            "acc_other": o.mean(), **res})
    return pd.DataFrame(out)


def main():
    df = load_runs(os.path.join(REPO, "results", "runs"))
    os.makedirs(OUT, exist_ok=True)
    if (df["suite"] == "midterm_latency").any():
        open(os.path.join(OUT, "latency.tex"), "w").write(latency_table(df))
    if (df["suite"] == "midterm_throughput").any():
        open(os.path.join(OUT, "throughput.tex"), "w").write(throughput_table(df, slo_s=60.0))
    t = nsys_table()
    if t:
        open(os.path.join(OUT, "nsys.tex"), "w").write(t)
    if (df["suite"] == "midterm_fp8kv").any():
        open(os.path.join(OUT, "kvpath.tex"), "w").write(kvpath_table(df))
    t = accuracy_tests(df)
    if len(t):
        t.to_csv(os.path.join(REPO, "results", "tables", "mcnemar.csv"), index=False, float_format="%.4g")
        print(t.to_string())


if __name__ == "__main__":
    main()
