"""Shared helpers for the module-B scripts (goodput.py, energy.py, wandb_from_records.py).

Standard library only, so the scripts run on any Python >= 3.10 without numpy or
pandas. A run record is one directory results/runs/<suite>/<engine>/<workload>/
written by scripts/run_suite.py (config.json, summary.json, jobs.jsonl.gz,
nvml.csv.gz, ...).
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
import math
import os
import statistics

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(REPO, "results", "runs")


def find_runs(root: str = RUNS, suites=None, exclude_suites=()) -> list[str]:
    """Run directories that have a summary.json, sorted by path."""
    out = []
    for sp in sorted(glob.glob(os.path.join(root, "*", "*", "*", "summary.json"))):
        d = os.path.dirname(sp)
        suite = os.path.basename(os.path.dirname(os.path.dirname(d)))
        if suites and suite not in suites:
            continue
        if suite in exclude_suites:
            continue
        out.append(d)
    return out


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def load_jobs(run_dir: str) -> list[dict]:
    with gzip.open(os.path.join(run_dir, "jobs.jsonl.gz"), "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_nvml(run_dir: str) -> list[list[float]]:
    """Rows of (t, power_w, util_gpu, util_mem, mem_used_gb, energy_j, sm_clock_mhz)."""
    p = os.path.join(run_dir, "nvml.csv.gz")
    if not os.path.exists(p):
        return []
    with gzip.open(p, "rt") as f:
        r = csv.reader(f)
        next(r, None)
        return [[float(x) for x in row] for row in r if row]


def engine_desc(eng: dict) -> dict:
    """Engine fields that matter for comparisons."""
    return {
        "apc": bool(eng.get("enable_prefix_caching", True)),
        "attention_backend": eng.get("attention_backend") or "default (FA2 on A100)",
        "kv_cache_dtype": eng.get("kv_cache_dtype") or "auto",
        "kv_cap_gib": round((eng.get("kv_cache_memory_bytes") or 0) / 2**30, 2),
    }


def opt_label(dispatch: str, layout: str) -> str:
    """Same naming as scripts/analyze.py."""
    if dispatch == "sequential" and layout == "baseline":
        return "baseline"
    if dispatch == "dag" and layout == "baseline":
        return "T1"
    if dispatch == "dag" and layout == "shared":
        return "T1+T2"
    return f"{dispatch}/{layout}"


TOPO_LABEL = {"sc": "SC", "dense_mad": "Dense MAD", "sparse_mad": "Sparse MAD", "moa": "MoA"}


def describe(run_dir: str, cfg: dict) -> dict:
    """Flat description of a run: identifies the configuration and the seed."""
    eng = cfg["engine"]
    d = {
        "suite": cfg["suite"], "engine": eng["tag"], "dataset": cfg["dataset"],
        "topology": cfg["topology"], "n_agents": cfg["n_agents"], "rounds": cfg["rounds"],
        "dispatch": cfg["dispatch"], "layout": cfg["layout"],
        "routing": cfg.get("routing", "ring") if cfg["topology"] == "sparse_mad" else "",
        "opt": opt_label(cfg["dispatch"], cfg["layout"]),
        "concurrency": None if cfg.get("arrival_rate") else cfg.get("concurrency"),
        "arrival_rate": cfg.get("arrival_rate"),
        "n_questions": cfg["n_questions"], "seed": cfg["seed"],
        "gpu": cfg.get("env", {}).get("gpu_name"),
        "run_dir": os.path.relpath(run_dir, REPO),
    }
    d.update(engine_desc(eng))
    return d


# Fields that identify a configuration across seeds (and across load levels).
CONFIG_KEYS = ("suite", "engine", "dataset", "topology", "n_agents", "rounds", "dispatch", "layout", "routing")


def config_label(d: dict) -> str:
    lab = f"{TOPO_LABEL.get(d['topology'], d['topology'])} {d['opt']}"
    if (d["n_agents"], d["rounds"]) != (6, 3):
        lab += f" N{d['n_agents']}R{d['rounds']}"
    if d.get("routing") not in ("", "ring", None):
        lab += f" {d['routing']}"
    return lab


# ------------------------------------------------------------------ statistics
def finite(xs):
    return [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]


def mean_sd(xs) -> tuple[float, float, int]:
    """Mean and sample standard deviation (n-1); sd is NaN for fewer than 2 values."""
    xs = finite(xs)
    if not xs:
        return math.nan, math.nan, 0
    m = statistics.fmean(xs)
    sd = statistics.stdev(xs) if len(xs) >= 2 else math.nan
    return m, sd, len(xs)


def percentile(xs, q: float) -> float:
    """Linear-interpolation percentile (same as numpy's default), q in [0, 100]."""
    xs = sorted(finite(xs))
    if not xs:
        return math.nan
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def kendall_tau_b(x, y) -> float:
    """Kendall's tau-b (handles ties). NaN if fewer than 2 pairs or no variation."""
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None
             and not (isinstance(a, float) and math.isnan(a)) and not (isinstance(b, float) and math.isnan(b))]
    n = len(pairs)
    if n < 2:
        return math.nan
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = pairs[i][0] - pairs[j][0]
            dy = pairs[i][1] - pairs[j][1]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / denom if denom else math.nan


def ranks(xs, descending: bool = False) -> list[float]:
    """Average ranks (1 = smallest, or largest if descending); NaN stays NaN."""
    idx = [i for i, v in enumerate(xs) if v is not None and not (isinstance(v, float) and math.isnan(v))]
    order = sorted(idx, key=lambda i: xs[i], reverse=descending)
    out = [math.nan] * len(xs)
    k = 0
    while k < len(order):
        j = k
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[k]]:
            j += 1
        r = (k + j) / 2 + 1
        for t in range(k, j + 1):
            out[order[t]] = r
        k = j + 1
    return out


# ------------------------------------------------------------------ output
def fmt(v, digits: int = 4):
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.{digits}g}"
    return v


def write_csv(path: str, rows: list[dict], cols=None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])


def decimals(x: float, sig: int = 3) -> int:
    """Decimal places that give `sig` significant digits without scientific notation."""
    if x == 0 or math.isnan(x):
        return 2
    return max(0, sig - 1 - math.floor(math.log10(abs(x))))


def pm(m: float, sd: float, n: int, digits: int = 3) -> str:
    """'m ± sd' (same decimals) for n >= 2, 'm (1 seed)' for n == 1, '' for no data."""
    if n == 0 or math.isnan(m):
        return ""
    k = decimals(m, digits)
    if n == 1 or math.isnan(sd):
        return f"{m:.{k}f} (1 seed)"
    return f"{m:.{k}f} ± {sd:.{k}f}"


def print_table(rows: list[dict], cols: list[str], max_rows: int | None = None) -> None:
    rows = rows[:max_rows] if max_rows else rows
    cells = [[str(fmt(r.get(c), 3)) for c in cols] for r in rows]
    widths = [max([len(c)] + [len(row[i]) for row in cells]) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
