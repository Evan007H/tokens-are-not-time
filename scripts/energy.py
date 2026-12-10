#!/usr/bin/env python
"""Module B3: energy per question and per token, and whether the energy ranking of
configurations agrees with the token ranking and the speed ranking.

Energy comes from the GPU's NVML total-energy counter, sampled at 20 Hz by
mas/monitor.py and stored in each run's nvml.csv.gz; summary.json's energy_j is
the counter difference between the first job start and the last job end, i.e.
whole-GPU energy over the measured window. On top of that this script derives:

* J/question, J/token (prompt + output tokens), J/output token, mean power.
* Idle power: median NVML power reading 0.4-1.0 s after the last job ends, when
  the run has finished but the server is still up (the runner sleeps 1 s before
  stopping the sampler). It is NaN when fewer than 3 such readings exist.
* Above-idle energy per question: (energy - idle power x window) / questions.
  This matters in the open loop, where a lightly loaded GPU spends much of the
  window idle but still draws ~90 W.

Configurations are grouped across seeds (mean ± sample SD). Inside every
comparison group (same suite, engine, dataset and load) the script ranks
configurations by J/q, GPU-s/q and tokens/q and reports Kendall's tau-b between
the rankings and whether the fastest configuration is also the most
energy-efficient one. The energy of a run is that of the whole GPU, which serves
one configuration at a time, so per-question energy includes the static power of
an idle-but-allocated A100.

    python scripts/energy.py                       # all suites except smoke and midterm_profile
    python scripts/energy.py --suites final_openloop
    python scripts/energy.py --latex report/tables/energy_midterm.tex
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_records import (REPO, RUNS, config_label, describe, find_runs, kendall_tau_b, load_jobs,  # noqa: E402
                         load_json, load_nvml, mean_sd, percentile, pm, print_table, ranks, write_csv)

# Runs under Nsight (midterm_profile) or with 3 questions (smoke) do not measure energy.
EXCLUDE = ("smoke", "midterm_profile", "final_openloop_smoke")
GROUP_KEYS = ("suite", "engine", "dataset", "concurrency", "arrival_rate", "n_questions")
CONFIG_KEYS = GROUP_KEYS + ("topology", "n_agents", "rounds", "dispatch", "layout", "routing")


def idle_power(nvml: list[list[float]], t_end: float) -> tuple[float, int]:
    tail = [r[1] for r in nvml if t_end + 0.4 <= r[0] <= t_end + 1.0]
    if len(tail) < 3:
        return math.nan, len(tail)
    return percentile(tail, 50), len(tail)


def run_row(d: str) -> dict | None:
    cfg = load_json(os.path.join(d, "config.json"))
    s = load_json(os.path.join(d, "summary.json"))
    if "energy_j" not in s:
        return None
    desc = describe(d, cfg)
    jobs = load_jobs(d)
    t0 = min(j["t_start"] for j in jobs)
    t1 = max(j["t_end"] for j in jobs)
    nv = load_nvml(d)
    p_idle, n_idle = idle_power(nv, t1)
    n = s["n_jobs"]
    tok = s["total_tok_per_q"] * n
    out_tok = s["completion_tok_per_q"] * n
    window = t1 - t0
    r = {**desc, "config": config_label(desc),
         "energy_j": s["energy_j"], "window_s": window,
         "energy_j_per_q": s["energy_j_per_q"],
         "energy_j_per_tok": s["energy_j"] / tok if tok else math.nan,
         "energy_j_per_out_tok": s["energy_j"] / out_tok if out_tok else math.nan,
         "power_mean_w": s.get("power_mean_w"),
         "power_idle_w": p_idle, "idle_samples": n_idle,
         "gpu_s_per_q": s["gpu_s_per_q"], "gpu_s_per_q_steady": s.get("gpu_s_per_q_steady"),
         "total_tok_per_q": s["total_tok_per_q"], "completion_tok_per_q": s["completion_tok_per_q"],
         "gpu_util_mean": s.get("gpu_util_mean"), "jct_mean_s": s.get("jct_mean_s")}
    r["energy_above_idle_j_per_q"] = ((s["energy_j"] - p_idle * window) / n) if not math.isnan(p_idle) else math.nan
    r["idle_share"] = (p_idle * window / s["energy_j"]) if not math.isnan(p_idle) and s["energy_j"] else math.nan
    return r


METRICS = ("energy_j_per_q", "energy_j_per_tok", "energy_j_per_out_tok", "energy_above_idle_j_per_q",
           "power_mean_w", "power_idle_w", "idle_share", "gpu_s_per_q", "gpu_s_per_q_steady", "total_tok_per_q",
           "completion_tok_per_q", "gpu_util_mean")


def by_config(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in CONFIG_KEYS)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        c = {k: rs[0][k] for k in CONFIG_KEYS + ("config", "opt", "attention_backend", "kv_cache_dtype",
                                                  "kv_cap_gib", "apc", "gpu")}
        c["n_seeds"] = len(rs)
        c["seeds"] = " ".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"]))
        for m in METRICS:
            mu, sd, _ = mean_sd([r[m] for r in rs])
            c[m] = mu
            c[m + "_sd"] = sd
        out.append(c)
    return out


def rank_agreement(cfgs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for c in cfgs:
        groups[tuple(c[k] for k in GROUP_KEYS)].append(c)
    out = []
    for key, cs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        if len(cs) < 3:
            continue
        e = [c["energy_j_per_q"] for c in cs]
        t = [c["gpu_s_per_q"] for c in cs]
        k = [c["total_tok_per_q"] for c in cs]
        for c, a, b, d in zip(cs, ranks(e), ranks(t), ranks(k)):
            c["rank_energy"], c["rank_gpu_s"], c["rank_tokens"] = a, b, d
        fastest = min(cs, key=lambda c: c["gpu_s_per_q"])
        greenest = min(cs, key=lambda c: c["energy_j_per_q"])
        out.append({**dict(zip(GROUP_KEYS, key)), "n_configs": len(cs),
                    "min_seeds": min(c["n_seeds"] for c in cs),
                    "tau_energy_vs_gpu_s": kendall_tau_b(e, t),
                    "tau_energy_vs_tokens": kendall_tau_b(e, k),
                    "tau_gpu_s_vs_tokens": kendall_tau_b(t, k),
                    "fastest": fastest["config"], "most_efficient": greenest["config"],
                    "fastest_is_most_efficient": fastest is greenest,
                    "power_range_w": f"{min(c['power_mean_w'] for c in cs):.0f}-"
                                     f"{max(c['power_mean_w'] for c in cs):.0f}"})
    return out


# The closed-loop counterparts of the nine B1 open-loop configurations.
B1_ROWS = [
    ("midterm_fp8kv", "apc_on_flashinfer_bf16", "sc", "dag", "baseline"),
    ("midterm_fp8kv", "apc_on_flashinfer_bf16", "dense_mad", "dag", "baseline"),
    ("midterm_fp8kv", "apc_on_flashinfer_bf16", "dense_mad", "dag", "shared"),
    ("midterm_fp8kv", "apc_on_flashinfer_bf16", "sparse_mad", "dag", "baseline"),
    ("midterm_fp8kv", "apc_on_flashinfer_bf16", "moa", "dag", "baseline"),
    ("midterm_fp8kv", "apc_on_flashinfer_bf16_kv11g", "dense_mad", "dag", "shared"),
    ("midterm_fp8kv", "apc_on_flashinfer_bf16_kv11g", "sparse_mad", "dag", "baseline"),
    ("midterm_throughput", "apc_on", "dense_mad", "sequential", "baseline"),
    ("midterm_throughput", "apc_on", "sparse_mad", "sequential", "baseline"),
]
ENGINE_SHORT = {"apc_on_flashinfer_bf16": "FlashInfer", "apc_on_flashinfer_bf16_kv11g": "FlashInfer, 11 GiB",
                "apc_on": "FA2"}


def b1_table(cfgs: list[dict]) -> list[dict]:
    out = []
    for suite, eng, topo, disp, lay in B1_ROWS:
        for c in cfgs:
            if (c["suite"], c["engine"], c["topology"], c["dispatch"], c["layout"], c["dataset"], c["concurrency"],
                    c["n_agents"], c["rounds"]) == (suite, eng, topo, disp, lay, "gsm8k", 32, 6, 3):
                out.append(c)
    return out


def write_latex(rows: list[dict], path: str) -> None:
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Energy of the closed-loop counterparts of the open-loop configurations "
             r"(GSM8K, 300 questions, 32 jobs in flight, A100-SXM4-80GB, BF16 weights and KV cache). "
             r"Whole-GPU NVML energy over the measured window; mean $\pm$ SD over seeds.}",
             r"\label{tab:final-energy}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Engine & Config & Tokens/q & GPU-s/q & J/q & mJ/token & Power (W) \\", r"\midrule"]
    for c in rows:
        n = c["n_seeds"]
        lines.append(" & ".join([
            ENGINE_SHORT.get(c["engine"], c["engine"]), c["config"],
            f"{c['total_tok_per_q'] / 1000:.1f}k",
            pm(c["gpu_s_per_q"], c["gpu_s_per_q_sd"], n),
            pm(c["energy_j_per_q"], c["energy_j_per_q_sd"], n),
            pm(c["energy_j_per_tok"] * 1000, c["energy_j_per_tok_sd"] * 1000, n),
            pm(c["power_mean_w"], c["power_mean_w_sd"], n)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines).replace("±", r"$\pm$") + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=RUNS)
    ap.add_argument("--suites", nargs="*", default=None)
    ap.add_argument("--exclude-suites", nargs="*", default=list(EXCLUDE))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "tables"))
    ap.add_argument("--prefix", default="energy")
    ap.add_argument("--latex", default=None, help="write the B1-counterpart table (midpoint suites) as LaTeX")
    args = ap.parse_args()

    dirs = find_runs(args.root, suites=args.suites, exclude_suites=args.exclude_suites)
    rows = [r for r in (run_row(d) for d in dirs) if r]
    if not rows:
        sys.exit("no runs with energy found")
    cfgs = by_config(rows)
    agree = rank_agreement(cfgs)
    b1 = b1_table(cfgs)

    print(f"{len(rows)} runs with energy, {len(cfgs)} configurations, {len(agree)} comparison groups\n")
    if b1:
        print("== closed-loop counterparts of the B1 configurations (GSM8K, C32, 300 q) ==")
        print_table(b1, ["engine", "config", "n_seeds", "total_tok_per_q", "gpu_s_per_q", "energy_j_per_q",
                         "energy_j_per_q_sd", "energy_j_per_tok", "power_mean_w", "power_idle_w"])
        print()
    print("== rank agreement inside each comparison group ==")
    print_table(agree, ["suite", "engine", "dataset", "concurrency", "arrival_rate", "n_configs", "min_seeds",
                        "tau_energy_vs_gpu_s", "tau_energy_vs_tokens", "tau_gpu_s_vs_tokens",
                        "fastest_is_most_efficient", "power_range_w"])
    for name, data in (("runs", rows), ("by_config", cfgs), ("rank", agree)):
        p = os.path.join(args.out, f"{args.prefix}_{name}.csv")
        write_csv(p, data)
        print("wrote", os.path.relpath(p, REPO) if p.startswith(REPO) else p)
    if args.latex:
        write_latex(b1, args.latex)
        print("wrote", args.latex)


if __name__ == "__main__":
    main()
