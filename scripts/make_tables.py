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
\small
\begin{tabular}{llrrrrrrrrr}
\toprule
Topology & Configuration & Acc. & Prompt (k) & Output (k) & Cached & JCT (s) & p95 (s) & Prefill & Batch & kJ/q \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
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
\small
\begin{tabular}{lllrrrrrrrrrr}
\toprule
Topology & Engine & Dispatch & Acc. & GPU-s/q & Goodput & Recomp. (k) & Output (k) & Hit & Batch & KV max & Preempt. & J/q \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def accuracy_tests(df: pd.DataFrame) -> pd.DataFrame:
    """McNemar tests of each optimized configuration against its baseline (same questions)."""
    out = []
    for suite in ["midterm_throughput", "midterm_mmlupro", "midterm_latency"]:
        d = df[df["suite"] == suite]
        for t in TOPOS:
            base = d[(d["topology"] == t) & (d["opt"] == "baseline") & (d["engine"] == "apc_on")]
            if base.empty:
                base = d[(d["topology"] == t) & (d["opt"] == "T1") & (d["engine"] == "apc_on")]
            if base.empty:
                continue
            b = load_jobs(base.iloc[0]["run_dir"]).set_index("qid")["correct"].astype(int)
            for _, r in d[(d["topology"] == t)].iterrows():
                if r["run_dir"] == base.iloc[0]["run_dir"]:
                    continue
                o = load_jobs(r["run_dir"]).set_index("qid")["correct"].astype(int)
                res = mcnemar(b, o)
                out.append({"suite": suite, "topology": t, "baseline": base.iloc[0]["engine"] + "/" + base.iloc[0]["opt"],
                            "other": r["engine"] + "/" + r["opt"], "acc_baseline": b.mean(), "acc_other": o.mean(), **res})
    return pd.DataFrame(out)


def main():
    df = load_runs(os.path.join(REPO, "results", "runs"))
    os.makedirs(OUT, exist_ok=True)
    if (df["suite"] == "midterm_latency").any():
        open(os.path.join(OUT, "latency.tex"), "w").write(latency_table(df))
    if (df["suite"] == "midterm_throughput").any():
        open(os.path.join(OUT, "throughput.tex"), "w").write(throughput_table(df, slo_s=60.0))
    t = accuracy_tests(df)
    if len(t):
        t.to_csv(os.path.join(REPO, "results", "tables", "mcnemar.csv"), index=False, float_format="%.4g")
        print(t.to_string())


if __name__ == "__main__":
    main()
