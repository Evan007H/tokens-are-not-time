#!/usr/bin/env python
"""Summarize Nsight Systems profiles of the vLLM server.

For each report: total GPU kernel time grouped into GEMM, attention, sampling,
and other kernels, plus memcpy time, and kernel time as a share of the
measured window (makespan of the profiled workload, from its summary.json).

    python scripts/nsys_summary.py results/profiles/dense_seq_c1.nsys-rep:results/runs/midterm_profile/apc_on/<run>
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CATEGORIES = [
    ("attention", re.compile(r"flash|fmha|attention|attn|paged|cascade|merge_attn", re.I)),
    ("gemm", re.compile(r"gemm|cutlass|xmma|cublas|matmul|sm80_|sm90_|ampere_|_mm_|splitk|gemv", re.I)),
    ("sampling", re.compile(r"sampl|top_?k|top_?p|argmax|softmax|penalt|gumbel|multinomial|logit", re.I)),
    ("norm/act/rope", re.compile(r"norm|rms|silu|act_and_mul|gelu|rotary|rope", re.I)),
    ("kv-cache write", re.compile(r"reshape_and_cache|cache_kernel|concat_and_cache", re.I)),
]


def categorize(name: str) -> str:
    for cat, pat in CATEGORIES:
        if pat.search(name):
            return cat
    return "other"


def stats(rep: str, report: str) -> pd.DataFrame:
    out = subprocess.run(["nsys", "stats", "--report", report, "--format", "csv", "--force-export=true", rep],
                         capture_output=True, text=True, check=False).stdout
    # nsys prints a header line before the CSV block
    start = out.find("Time (%)")
    if start < 0:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(out[start:]))


def summarize(rep: str, run_dir: str | None) -> dict:
    k = stats(rep, "cuda_gpu_kern_sum")
    m = stats(rep, "cuda_gpu_mem_time_sum")
    res = {"report": os.path.relpath(rep, REPO)}
    if k.empty:
        res["error"] = "no kernel data"
        return res
    k["category"] = k["Name"].map(categorize)
    tot_ns = float(k["Total Time (ns)"].sum())
    res["kernel_time_s"] = tot_ns / 1e9
    res["n_kernels"] = int(k["Instances"].sum())
    by = k.groupby("category")["Total Time (ns)"].sum() / tot_ns
    res["share"] = {c: float(v) for c, v in by.sort_values(ascending=False).items()}
    res["top_kernels"] = [
        {"name": r["Name"][:90], "share": float(r["Total Time (ns)"] / tot_ns), "instances": int(r["Instances"]),
         "avg_us": float(r["Avg (ns)"]) / 1e3, "category": r["category"]}
        for _, r in k.sort_values("Total Time (ns)", ascending=False).head(12).iterrows()]
    if not m.empty:
        res["memcpy_time_s"] = float(m["Total Time (ns)"].sum()) / 1e9
    if run_dir:
        s = json.load(open(os.path.join(run_dir, "summary.json")))
        res["makespan_s"] = s["makespan_s"]
        res["kernel_busy_frac"] = res["kernel_time_s"] / s["makespan_s"]
        res["workload"] = os.path.basename(run_dir)
    return res


def main():
    results = []
    for arg in sys.argv[1:]:
        rep, _, run_dir = arg.partition(":")
        results.append(summarize(rep, run_dir or None))
        print(json.dumps(results[-1], indent=1))
    out = os.path.join(REPO, "results", "tables", "nsys_summary.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
