#!/usr/bin/env python
"""Module B2: goodput and maximum sustainable arrival rate under open-loop load.

Definitions (fixed before the open-loop results were seen; see the module-B issue):

* SLO. A job (one question, all of its LLM calls) meets the SLO if its job
  completion time JCT = t_end - t_start is at most S seconds. t_start is when the
  driver starts the job, which in the open loop is its Poisson arrival time, so
  JCT includes all queueing inside vLLM. Primary S = 60 s for every topology.
  Sensitivity: S = 30 s, S = 120 s, and S = 3x the unloaded JCT of the same
  topology (one job at a time, T1, APC on; midterm_latency), written "3x".
* Good question. Answered correctly AND within the SLO. Fixed accuracy is
  handled by counting only correct answers; no accuracy claim is made here.
* SLO attainment. Fraction of all jobs (correct or not) with JCT <= S.
* Goodput at offered load lambda. G = lambda_ach * (good questions / questions),
  where lambda_ach = (n - 1) / (t_start of the last arrival - t_start of the
  first) is the achieved arrival rate. Unit: good questions per second on one GPU.
* Maximum sustainable arrival rate lambda*. For one seed, the largest rung such
  that this rung and every lower rung have SLO attainment >= 0.90 (0 if the
  lowest rung fails; censored at the top rung if all pass). lambda*_interp
  interpolates attainment linearly between the last passing and the first
  failing rung. Both are reported as mean ± sample SD over seeds, in q/s and
  as a fraction of the closed-loop throughput mu (32 jobs in flight).

Closed-loop runs (concurrency set, no arrival_rate) are also accepted, which is
how this script was developed before the open-loop runs existed: there JCT
excludes the time a question waits for a free slot, and goodput is good
questions / makespan.

    python scripts/goodput.py                                  # suites final_openloop*
    python scripts/goodput.py --suites midterm_fp8kv --out /tmp/gp   # closed-loop records
    python scripts/goodput.py --check-smoke                    # checks for the smoke request
    python scripts/goodput.py --self-test                      # synthetic records, asserts
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import sys
import tempfile
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_records import (CONFIG_KEYS, REPO, RUNS, config_label, describe, find_runs, kendall_tau_b,  # noqa: E402
                         load_jobs, load_json, load_nvml, mean_sd, percentile, pm, print_table, ranks,
                         write_csv)

DEFAULT_SLOS = ["60", "30", "120", "3x"]
ATTAINMENT = 0.90


# ------------------------------------------------------------------ per run
def job_index(j: dict) -> int:
    return int(str(j["job_id"]).rsplit("-", 1)[-1])


def schedule(rate: float, seed: int, n: int) -> list[float]:
    """Arrival offsets the driver aims for: mas/driver.py draws the gap after job k
    from random.Random(seed).expovariate(rate)."""
    rng = random.Random(seed)
    out, t = [], 0.0
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate)
    return out


def run_metrics(desc: dict, jobs: list[dict], slo_s: float) -> dict:
    jobs = sorted(jobs, key=job_index)
    n = len(jobs)
    jct = [j["t_end"] - j["t_start"] for j in jobs]
    ok = [x <= slo_s for x in jct]
    good = sum(1 for j, o in zip(jobs, ok) if o and j["correct"])
    t_first = min(j["t_start"] for j in jobs)
    t_last_end = max(j["t_end"] for j in jobs)
    m = {"n_jobs": n, "slo_s": slo_s,
         "attainment": sum(ok) / n, "good_frac": good / n,
         "jct_mean_s": sum(jct) / n, "jct_p50_s": percentile(jct, 50), "jct_p90_s": percentile(jct, 90),
         "jct_p95_s": percentile(jct, 95), "jct_p99_s": percentile(jct, 99),
         "makespan_s": t_last_end - t_first,
         "answered_frac": sum(1 for j in jobs if j.get("pred") is not None) / n}
    rate = desc["arrival_rate"]
    if rate:
        offs = [j["t_start"] - t_first for j in jobs]
        sched = schedule(rate, desc["seed"], n)
        lag = [a - s for a, s in zip(offs, sched)]
        span = offs[-1] if n > 1 else math.nan
        m["mode"] = "open"
        m["rate_ach"] = (n - 1) / span if n > 1 and span > 0 else math.nan
        m["rate_sched"] = (n - 1) / sched[-1] if n > 1 and sched[-1] > 0 else math.nan
        m["span_ratio"] = span / sched[-1] if n > 1 and sched[-1] > 0 else math.nan
        m["lag_p50_s"] = percentile(lag, 50)
        m["lag_p95_s"] = percentile(lag, 95)
        m["lag_max_s"] = max(lag)
        m["goodput_qps"] = m["rate_ach"] * m["good_frac"]
        m["drain_s"] = t_last_end - jobs[-1]["t_start"]
    else:
        m["mode"] = "closed"
        m["rate_ach"] = n / m["makespan_s"]
        m["goodput_qps"] = good / m["makespan_s"]
    return m


# ------------------------------------------------------------------ SLOs
def unloaded_jct(root: str, suite: str, engine: str) -> dict:
    """Mean single-job JCT per (dataset, topology, N, R) for T1 (dag, baseline layout, C1)."""
    acc = defaultdict(list)
    for d in find_runs(root, suites=[suite]):
        cfg = load_json(os.path.join(d, "config.json"))
        if (cfg["engine"]["tag"] != engine or cfg.get("arrival_rate") or cfg.get("concurrency") != 1
                or cfg["dispatch"] != "dag" or cfg["layout"] != "baseline"):
            continue
        s = load_json(os.path.join(d, "summary.json"))
        acc[(cfg["dataset"], cfg["topology"], cfg["n_agents"], cfg["rounds"])].append(s["jct_mean_s"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def resolve_slo(spec: str, desc: dict, ref: dict) -> float:
    if spec.endswith("x"):
        base = ref.get((desc["dataset"], desc["topology"], desc["n_agents"], desc["rounds"]))
        return float(spec[:-1]) * base if base else math.nan
    return float(spec)


# ------------------------------------------------------------------ closed-loop reference
def closed_loop_mu(root: str, suites: list[str], concurrency: int) -> dict:
    """mu = 1 / mean GPU-s per question of the closed-loop runs, keyed like CONFIG_KEYS minus suite."""
    acc = defaultdict(list)
    for d in find_runs(root, suites=suites):
        cfg = load_json(os.path.join(d, "config.json"))
        if cfg.get("arrival_rate") or cfg.get("concurrency") != concurrency:
            continue
        desc = describe(d, cfg)
        s = load_json(os.path.join(d, "summary.json"))
        acc[tuple(desc[k] for k in CONFIG_KEYS[1:])].append(s["gpu_s_per_q"])
    return {k: (1.0 / (sum(v) / len(v)), len(v)) for k, v in acc.items()}


# ------------------------------------------------------------------ analysis
def lambda_star(points: list[tuple[float, float]], thr: float) -> tuple[float, float, str]:
    """points: (rate, attainment) for one config and seed. Returns (rung, interp, censor)."""
    pts = sorted(points)
    last_ok = None
    for i, (r, a) in enumerate(pts):
        if a >= thr:
            last_ok = i
            continue
        if last_ok is None:
            return 0.0, 0.0, "below_lowest"
        r0, a0 = pts[last_ok]
        interp = r0 + (a0 - thr) / (a0 - a) * (r - r0) if a0 > a else r0
        return r0, interp, ""
    return pts[-1][0], pts[-1][0], "above_highest"


def analyze(root: str, suites, slos: list[str], ref_suite: str, ref_engine: str,
            mu_suites: list[str], mu_concurrency: int, thr: float = ATTAINMENT) -> dict:
    ref = unloaded_jct(root, ref_suite, ref_engine)
    mu = closed_loop_mu(root, mu_suites, mu_concurrency)
    run_rows = []
    for d in find_runs(root, suites=suites):
        cfg = load_json(os.path.join(d, "config.json"))
        desc = describe(d, cfg)
        summ = load_json(os.path.join(d, "summary.json"))
        jobs = load_jobs(d)
        if not jobs:
            continue
        for spec in slos:
            slo_s = resolve_slo(spec, desc, ref)
            if math.isnan(slo_s):
                continue
            r = {**desc, "config": config_label(desc), "slo_spec": spec, "load": rung_name(desc)}
            r.update(run_metrics(desc, jobs, slo_s))
            r["total_tok_per_q"] = summ.get("total_tok_per_q")
            r["n_errors"] = summ.get("n_errors")
            r["energy_j_per_q"] = summ.get("energy_j_per_q")
            run_rows.append(r)

    # per configuration x load level: mean ± SD over seeds
    by_rate = defaultdict(list)
    for r in run_rows:
        by_rate[tuple(r[k] for k in CONFIG_KEYS) + (r["load"], r["slo_spec"])].append(r)
    rate_rows = []
    for key, rs in sorted(by_rate.items(), key=lambda kv: (kv[0][:-2], kv[1][0]["arrival_rate"] or 0, kv[0][-1])):
        base = {k: rs[0][k] for k in CONFIG_KEYS + ("config", "opt", "load", "arrival_rate", "concurrency",
                                                     "n_questions", "slo_spec", "slo_s")}
        base["n_seeds"] = len(rs)
        for col in ("attainment", "goodput_qps", "good_frac", "jct_p50_s", "jct_p95_s", "rate_ach", "lag_p95_s",
                    "total_tok_per_q", "energy_j_per_q"):
            m, sd, _ = mean_sd([r.get(col) for r in rs])
            base[col] = m
            base[col + "_sd"] = sd
        rate_rows.append(base)

    # per configuration: lambda*, max goodput
    by_cfg = defaultdict(list)
    for r in run_rows:
        if r["mode"] == "open":
            by_cfg[tuple(r[k] for k in CONFIG_KEYS) + (r["slo_spec"],)].append(r)
    max_rows = []
    for key, rs in sorted(by_cfg.items()):
        per_seed = defaultdict(list)
        for r in rs:
            per_seed[r["seed"]].append(r)
        rungs = sorted({r["arrival_rate"] for r in rs})
        stars, interps, gmax, censors = [], [], [], []
        for seed, srs in sorted(per_seed.items()):
            if sorted(r["arrival_rate"] for r in srs) != rungs:
                continue  # incomplete ladder for this seed
            a, b, c = lambda_star([(r["arrival_rate"], r["attainment"]) for r in srs], thr)
            stars.append(a)
            interps.append(b)
            censors.append(c)
            gmax.append(max(r["goodput_qps"] for r in srs))
        if not stars:
            continue
        r0 = rs[0]
        mu_v, mu_n = mu.get(tuple(r0[k] for k in CONFIG_KEYS[1:]), (math.nan, 0))
        row = {k: r0[k] for k in CONFIG_KEYS + ("config", "opt", "slo_spec", "slo_s")}
        row["rungs"] = " ".join(f"{x:g}" for x in rungs)
        row["n_seeds"] = len(stars)
        for name, xs in (("lambda_star", stars), ("lambda_star_interp", interps), ("goodput_max", gmax)):
            m, sd, _ = mean_sd(xs)
            row[name] = m
            row[name + "_sd"] = sd
        row["censored"] = ",".join(sorted({c for c in censors if c}))
        row["mu_closed"] = mu_v
        row["mu_closed_seeds"] = mu_n
        row["lambda_star_over_mu"] = row["lambda_star_interp"] / mu_v if mu_v == mu_v else math.nan
        row["total_tok_per_q"] = mean_sd([r["total_tok_per_q"] for r in rs])[0]
        max_rows.append(row)

    # rank agreement inside each (suite, dataset, SLO)
    groups = defaultdict(list)
    for r in max_rows:
        groups[(r["suite"], r["dataset"], r["slo_spec"])].append(r)
    rank_rows = []
    for (suite, ds, spec), rs in sorted(groups.items()):
        lam = [r["lambda_star_interp"] for r in rs]
        tok = [r["total_tok_per_q"] for r in rs]
        mus = [r["mu_closed"] for r in rs]
        rl, rt, rm = ranks(lam, descending=True), ranks(tok), ranks(mus, descending=True)
        for r, a, b, c in zip(rs, rl, rt, rm):
            r["rank_lambda_star"], r["rank_tokens"], r["rank_mu_closed"] = a, b, c
        rank_rows.append({"suite": suite, "dataset": ds, "slo_spec": spec, "n_configs": len(rs),
                          "tau_lambda_vs_fewer_tokens": kendall_tau_b(lam, [-t for t in tok]),
                          "tau_lambda_vs_mu_closed": kendall_tau_b(lam, mus)})
    return {"runs": run_rows, "by_rate": rate_rows, "max_rate": max_rows, "rank": rank_rows}


def rung_name(desc: dict) -> str:
    return f"rate{desc['arrival_rate']:g}" if desc["arrival_rate"] else f"C{desc['concurrency']}"


# ------------------------------------------------------------------ output
RUN_COLS = ["suite", "engine", "config", "dataset", "load", "arrival_rate", "seed", "n_jobs", "slo_spec", "slo_s",
            "attainment", "good_frac", "goodput_qps", "rate_ach", "rate_sched", "span_ratio", "lag_p50_s", "lag_p95_s",
            "lag_max_s", "jct_mean_s", "jct_p50_s", "jct_p90_s", "jct_p95_s", "jct_p99_s", "makespan_s", "drain_s",
            "total_tok_per_q", "energy_j_per_q", "n_errors", "answered_frac", "mode", "run_dir"]


def write_outputs(res: dict, out: str, prefix: str) -> list[str]:
    paths = []
    for name, rows in (("runs", res["runs"]), ("by_rate", res["by_rate"]), ("max_rate", res["max_rate"]),
                       ("rank", res["rank"])):
        p = os.path.join(out, f"{prefix}_{name}.csv")
        write_csv(p, rows, RUN_COLS if name == "runs" else None)
        paths.append(p)
    return paths


def write_latex(res: dict, path: str, spec: str) -> None:
    rows = [r for r in res["max_rate"] if r["slo_spec"] == spec]
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Maximum sustainable arrival rate $\lambda^*$ (SLO attainment $\ge$ 90\%, "
             f"SLO {spec} s" + r") and peak goodput (correct answers within the SLO per second), "
             r"mean $\pm$ SD over seeds. $\mu$: closed-loop throughput at 32 jobs.}",
             r"\label{tab:final-goodput}", r"\small", r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Engine & Config & Tokens/q & $\lambda^*$ (q/s) & $\lambda^*/\mu$ & Goodput (q/s) \\", r"\midrule"]
    for r in rows:
        eng = r["engine"].replace("_", "\\_")
        lines.append(f"{eng} & {r['config']} & {r['total_tok_per_q']:.0f} & "
                     f"{pm(r['lambda_star_interp'], r['lambda_star_interp_sd'], r['n_seeds'])} & "
                     f"{r['lambda_star_over_mu']:.2f} & "
                     f"{pm(r['goodput_max'], r['goodput_max_sd'], r['n_seeds'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines).replace("±", r"$\pm$") + "\n")


def print_report(res: dict, spec: str) -> None:
    rr = [r for r in res["by_rate"] if r["slo_spec"] == spec]
    print(f"\n== per configuration and load level (SLO {spec}; mean over seeds) ==")
    print_table(rr, ["suite", "engine", "config", "load", "n_seeds", "slo_s", "attainment", "goodput_qps",
                     "jct_p50_s", "jct_p95_s", "rate_ach", "lag_p95_s"])
    mr = [r for r in res["max_rate"] if r["slo_spec"] == spec]
    if mr:
        print(f"\n== maximum sustainable arrival rate (SLO {spec}, attainment >= {ATTAINMENT:.0%}) ==")
        print_table(mr, ["suite", "engine", "config", "n_seeds", "lambda_star", "lambda_star_interp",
                         "lambda_star_interp_sd", "lambda_star_over_mu", "goodput_max", "censored",
                         "total_tok_per_q", "rank_lambda_star", "rank_tokens", "rank_mu_closed"])
        print()
        print_table([r for r in res["rank"] if r["slo_spec"] == spec],
                    ["suite", "dataset", "slo_spec", "n_configs", "tau_lambda_vs_fewer_tokens",
                     "tau_lambda_vs_mu_closed"])
    else:
        print("\n(no open-loop ladders found: lambda* and rankings need runs with arrival_rate)")


# ------------------------------------------------------------------ smoke checks
def check_smoke(root: str, suite: str, ref: dict) -> bool:
    """Checks for the smoke request; prints PASS/FAIL lines and returns overall pass."""
    dirs = find_runs(root, suites=[suite])
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    check("runs present", len(dirs) == 4, f"{len(dirs)} run directories with summary.json (expect 4)")
    by_topo = defaultdict(list)
    for d in dirs:
        cfg = load_json(os.path.join(d, "config.json"))
        desc = describe(d, cfg)
        s = load_json(os.path.join(d, "summary.json"))
        jobs = load_jobs(d)
        m = run_metrics(desc, jobs, 60.0)
        tag = f"{desc['topology']}@{desc['arrival_rate']}"
        by_topo[desc["topology"]].append((desc["arrival_rate"], m))
        check(f"{tag} complete", s["n_jobs"] == desc["n_questions"] and s["n_errors"] == 0,
              f"n_jobs={s['n_jobs']}/{desc['n_questions']}, errors={s['n_errors']}")
        check(f"{tag} truncation", s["truncated_frac"] <= 0.10,
              f"truncated_frac={s['truncated_frac']:.3f} (midpoint C32 runs: 0.02-0.04)")
        check(f"{tag} answers parsed", m["answered_frac"] >= 0.95, f"answered_frac={m['answered_frac']:.2f}")
        check(f"{tag} generator keeps up", m["lag_p95_s"] <= 1.0 and abs(m["span_ratio"] - 1) <= 0.05,
              f"arrival lag p95={m['lag_p95_s']*1000:.0f} ms, max={m['lag_max_s']*1000:.0f} ms, "
              f"span/schedule={m['span_ratio']:.3f}, achieved {m['rate_ach']:.3g} vs scheduled "
              f"{m['rate_sched']:.3g} q/s (nominal {desc['arrival_rate']})")
        nv = load_nvml(d)
        t0 = min(j["t_start"] for j in jobs)
        t1 = max(j["t_end"] for j in jobs)
        covered = bool(nv) and nv[0][0] <= t0 + 0.5 and nv[-1][0] >= t1
        check(f"{tag} energy recorded", covered and (s.get("energy_j_per_q") or 0) > 0,
              f"energy_j_per_q={s.get('energy_j_per_q', float('nan')):.0f}, NVML samples {len(nv)}, "
              f"cover window={covered}")
        print(f"       info: makespan {m['makespan_s']:.0f} s (n/rate = {desc['n_questions']/desc['arrival_rate']:.0f} s,"
              f" drain {m['drain_s']:.0f} s); JCT p50 {m['jct_p50_s']:.1f} s, p95 {m['jct_p95_s']:.1f} s")
    for topo, pts in sorted(by_topo.items()):
        pts.sort()
        if len(pts) != 2:
            continue
        (r_lo, lo), (r_hi, hi) = pts
        check(f"{topo} latency rises with load", hi["jct_p50_s"] >= lo["jct_p50_s"],
              f"JCT p50 {lo['jct_p50_s']:.1f} s at {r_lo} -> {hi['jct_p50_s']:.1f} s at {r_hi} q/s")
        base = ref.get(("gsm8k", topo, 6, 3))
        if base:
            check(f"{topo} light load near unloaded JCT", lo["jct_p50_s"] <= 3 * base,
                  f"JCT p50 at 0.4 mu {lo['jct_p50_s']:.1f} s vs 3 x unloaded T1 JCT {3 * base:.1f} s")
    ok = bool(results) and all(results)
    print(f"\nSMOKE {'PASSED' if ok else 'FAILED'}: {sum(results)}/{len(results)} checks")
    return ok


# ------------------------------------------------------------------ self-test
def _fake_run(root, suite, engine, topo, rate, seed, n, jct_fn, correct_fn, tokens, concurrency=None):
    wl = f"gsm8k-{topo}-N6R3-dag-baseline-{'rate%g' % rate if rate else 'C%d' % concurrency}-q{n}-s{seed}"
    d = os.path.join(root, suite, engine, wl)
    os.makedirs(d)
    cfg = {"suite": suite, "dataset": "gsm8k", "topology": topo, "n_agents": 6, "rounds": 3, "dispatch": "dag",
           "layout": "baseline", "routing": "ring", "concurrency": concurrency or 1, "arrival_rate": rate,
           "n_questions": n, "seed": seed, "engine": {"tag": engine}, "env": {"gpu_name": "fake"}}
    t0 = 1.0e9
    offs = schedule(rate, seed, n) if rate else [0.0] * n
    jobs = []
    for k in range(n):
        st = t0 + offs[k] + 0.001
        jobs.append({"job_id": f"job-{k:04d}", "t_start": st, "t_end": st + jct_fn(k), "correct": correct_fn(k),
                     "pred": "1"})
    gp = (max(j["t_end"] for j in jobs) - t0) / n
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump({"total_tok_per_q": tokens, "n_errors": 0, "gpu_s_per_q": gp, "jct_mean_s": jct_fn(0)}, f)
    with gzip.open(os.path.join(d, "jobs.jsonl.gz"), "wt") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")


def self_test() -> None:
    tmp = tempfile.mkdtemp(prefix="goodput_selftest_")
    try:
        rungs = [0.1, 0.2, 0.3, 0.4]
        for seed in range(3):
            for r in rungs:
                # X: fast until 0.4 q/s, where every job misses the 60 s SLO.
                _fake_run(tmp, "final_openloop", "eng", "sc", r, seed, 40,
                          lambda k, r=r: 10.0 if r < 0.4 else 100.0, lambda k: k % 4 != 0, 1000)
                # Y: at 0.2 q/s half of the jobs miss the SLO.
                _fake_run(tmp, "final_openloop", "eng", "dense_mad", r, seed, 40,
                          lambda k, r=r: 10.0 if r < 0.2 or k % 2 else 90.0, lambda k: True, 3000)
        _fake_run(tmp, "ref", "eng", "sc", None, 0, 10, lambda k: 5.0, lambda k: True, 1000, concurrency=32)
        res = analyze(tmp, ["final_openloop"], ["60"], "none", "none", ["ref"], 32)
        mr = {r["topology"]: r for r in res["max_rate"]}
        x, y = mr["sc"], mr["dense_mad"]
        assert x["n_seeds"] == 3 and y["n_seeds"] == 3, (x["n_seeds"], y["n_seeds"])
        assert abs(x["lambda_star"] - 0.3) < 1e-9 and abs(x["lambda_star_interp"] - 0.31) < 1e-9, x
        assert abs(y["lambda_star"] - 0.1) < 1e-9 and abs(y["lambda_star_interp"] - 0.12) < 1e-9, y
        assert x["lambda_star_interp_sd"] == 0.0
        assert x["rank_lambda_star"] == 1 and x["rank_tokens"] == 1
        assert res["rank"][0]["tau_lambda_vs_fewer_tokens"] == 1.0
        assert x["mu_closed"] > 0 and math.isnan(y["mu_closed"])  # mu only where a closed-loop run exists
        runs = [r for r in res["runs"] if r["topology"] == "sc" and r["arrival_rate"] == 0.1]
        for r in runs:
            assert abs(r["lag_max_s"]) < 1e-6, r["lag_max_s"]  # arrivals follow the regenerated schedule
            assert abs(r["span_ratio"] - 1) < 1e-9
            assert abs(r["good_frac"] - 0.75) < 1e-9  # 1 in 4 wrong, all in SLO
            assert abs(r["goodput_qps"] - r["rate_ach"] * 0.75) < 1e-12
        # lambda_star helper edge cases
        assert lambda_star([(0.1, 0.5), (0.2, 0.4)], 0.9) == (0.0, 0.0, "below_lowest")
        assert lambda_star([(0.1, 1.0), (0.2, 0.95)], 0.9) == (0.2, 0.2, "above_highest")
        # non-monotone: a later recovery does not count
        assert lambda_star([(0.1, 1.0), (0.2, 0.5), (0.3, 0.95)], 0.9)[0] == 0.1
        # output writers
        write_outputs(res, tmp, "t")
        write_latex(res, os.path.join(tmp, "t.tex"), "60")
        tex = open(os.path.join(tmp, "t.tex")).read()
        assert r"\begin{table*}" in tex and "0.310 $\\pm$ 0.000" in tex, tex
        print("self-test passed: lambda* (rung and interpolated), goodput, arrival lag, ranking, tau, CSV/LaTeX")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=RUNS)
    ap.add_argument("--suites", nargs="*", default=None,
                    help="suites to analyze (default: every suite whose name starts with final_openloop)")
    ap.add_argument("--slo", nargs="*", default=DEFAULT_SLOS,
                    help="SLO specs: seconds, or '<k>x' for k times the unloaded T1 JCT; first is primary")
    ap.add_argument("--attainment", type=float, default=ATTAINMENT)
    ap.add_argument("--ref-suite", default="midterm_latency")
    ap.add_argument("--ref-engine", default="apc_on")
    ap.add_argument("--mu-suites", nargs="*", default=["midterm_fp8kv", "midterm_throughput"])
    ap.add_argument("--mu-concurrency", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "tables"))
    ap.add_argument("--prefix", default="goodput")
    ap.add_argument("--latex", default=None, help="also write a LaTeX table (primary SLO) to this path")
    ap.add_argument("--check-smoke", action="store_true")
    ap.add_argument("--smoke-suite", default="final_openloop_smoke")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if args.check_smoke:
        ok = check_smoke(args.root, args.smoke_suite, unloaded_jct(args.root, args.ref_suite, args.ref_engine))
        sys.exit(0 if ok else 1)
    suites = args.suites
    if suites is None:
        suites = sorted({os.path.basename(os.path.dirname(os.path.dirname(d))) for d in find_runs(args.root)
                         if os.path.basename(os.path.dirname(os.path.dirname(d))).startswith("final_openloop")})
        if not suites:
            sys.exit("no final_openloop* runs yet; pass --suites to analyze other records")
    res = analyze(args.root, suites, args.slo, args.ref_suite, args.ref_engine, args.mu_suites,
                  args.mu_concurrency, args.attainment)
    if not res["runs"]:
        sys.exit("no runs matched")
    print_report(res, args.slo[0])
    for p in write_outputs(res, args.out, args.prefix):
        print("wrote", os.path.relpath(p, REPO) if p.startswith(REPO) else p)
    if args.latex:
        write_latex(res, args.latex, args.slo[0])
        print("wrote", args.latex)


if __name__ == "__main__":
    main()
