#!/usr/bin/env python
"""Aggregate run summaries into CSV tables.

    python scripts/analyze.py            # writes results/summary.csv and results/tables/*.csv
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

TOPO_ORDER = ["sc", "dense_mad", "sparse_mad", "moa"]
TOPO_LABEL = {"sc": "SC", "dense_mad": "Dense MAD", "sparse_mad": "Sparse MAD", "moa": "MoA"}


def load_runs(root: str) -> pd.DataFrame:
    rows = []
    for sp in sorted(glob.glob(os.path.join(root, "*", "*", "*", "summary.json"))):
        d = os.path.dirname(sp)
        cfg = json.load(open(os.path.join(d, "config.json")))
        s = json.load(open(sp))
        eng = cfg["engine"]
        row = {
            "suite": cfg["suite"], "engine": eng["tag"],
            "apc": bool(eng.get("enable_prefix_caching", True)),
            "kv_cap_gib": (eng.get("kv_cache_memory_bytes") or 0) / 2**30,
            "dataset": cfg["dataset"], "topology": cfg["topology"], "n_agents": cfg["n_agents"],
            "rounds": cfg["rounds"], "dispatch": cfg["dispatch"], "layout": cfg["layout"],
            "concurrency": cfg["concurrency"], "n_questions": cfg["n_questions"], "seed": cfg["seed"],
            "gpu": cfg["env"]["gpu_name"], "gpu_index": cfg["env"]["gpu_index"], "vllm": cfg["env"]["vllm"],
            "run_dir": os.path.relpath(d, REPO),
        }
        row.update({k: v for k, v in s.items() if not isinstance(v, (dict, list))})
        if cfg["dispatch"] == "quorum":
            row["quorum_k"] = cfg["quorum_k"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["setting"] = np.where(df["concurrency"] == 1, "latency", "throughput")
        df["opt"] = df.apply(opt_label, axis=1)
    return df


def opt_label(r) -> str:
    if r["dispatch"] == "quorum":
        return f"quorum k={int(r['quorum_k'])}"
    if r["dispatch"] == "sequential" and r["layout"] == "baseline":
        return "baseline"
    if r["dispatch"] == "dag" and r["layout"] == "baseline":
        return "T1"
    if r["dispatch"] == "dag" and r["layout"] == "shared":
        return "T1+T2"
    return f"{r['dispatch']}/{r['layout']}"


def load_jobs(run_dir: str) -> pd.DataFrame:
    with gzip.open(os.path.join(REPO, run_dir, "jobs.jsonl.gz"), "rt") as f:
        return pd.DataFrame([json.loads(x) for x in f])


def load_calls(run_dir: str) -> pd.DataFrame:
    with gzip.open(os.path.join(REPO, run_dir, "calls.jsonl.gz"), "rt") as f:
        return pd.DataFrame([json.loads(x) for x in f])


def relative_to_dense(df: pd.DataFrame, cols: list[str], keys: list[str]) -> pd.DataFrame:
    """Divide each metric by the dense-MAD value of the same group."""
    out = []
    for _, g in df.groupby(keys, dropna=False):
        ref = g[g["topology"] == "dense_mad"]
        if ref.empty:
            continue
        ref = ref.iloc[0]
        g = g.copy()
        for c in cols:
            g[c + "_rel"] = g[c] / ref[c]
        out.append(g)
    return pd.concat(out) if out else pd.DataFrame()


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    """Paired exact McNemar test on per-question correctness (aligned by qid)."""
    from statsmodels.stats.contingency_tables import mcnemar as mc

    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n01 = int(((j.a == 1) & (j.b == 0)).sum())
    n10 = int(((j.a == 0) & (j.b == 1)).sum())
    tab = [[int(((j.a == 1) & (j.b == 1)).sum()), n01], [n10, int(((j.a == 0) & (j.b == 0)).sum())]]
    p = mc(tab, exact=True).pvalue if (n01 + n10) else 1.0
    return {"n": len(j), "only_a": n01, "only_b": n10, "p_value": float(p)}


def main():
    root = os.path.join(REPO, "results", "runs")
    df = load_runs(root)
    if df.empty:
        print("no runs found")
        return
    df.to_csv(os.path.join(REPO, "results", "summary.csv"), index=False)
    tdir = os.path.join(REPO, "results", "tables")
    os.makedirs(tdir, exist_ok=True)
    cols = ["suite", "engine", "dataset", "topology", "opt", "concurrency", "n_questions", "accuracy",
            "gpu_s_per_q", "gpu_s_per_q_steady", "jct_mean_s", "jct_p95_s", "total_tok_per_q",
            "prompt_tok_per_q", "completion_tok_per_q", "uncached_prompt_tok_per_q", "srv_prefix_hit_rate",
            "phase_prefill_s", "phase_decode_s", "phase_idle_s", "running_mean", "kv_usage_max",
            "srv_preemptions", "energy_j_per_q", "srv_achieved_tflops", "srv_achieved_gbps"]
    cols = [c for c in cols if c in df.columns]
    df.sort_values(["suite", "engine", "dataset", "topology", "opt"])[cols].to_csv(
        os.path.join(tdir, "all_runs.csv"), index=False, float_format="%.4g")
    print(df[cols].to_string(max_colwidth=14))


if __name__ == "__main__":
    main()
