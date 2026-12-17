#!/usr/bin/env python
"""Summarize Module C layout and cache measurements from saved records."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from run_records import find_runs, load_json, describe, mean_sd, write_csv

METRICS = ("accuracy", "completion_tok_per_q", "total_tok_per_q", "jct_mean_s",
           "gpu_s_per_q", "gpu_s_per_q_steady", "questions_per_min", "srv_prefix_hit_rate",
           "kv_usage_max", "srv_preemptions", "truncated_frac")
SUITES = ("midterm_latency", "midterm_throughput", "midterm_mmlupro",
          "midterm_fp8kv", "final_c2_layouts", "final_c3_routing")
GROUP = ("suite", "engine", "gpu", "dataset", "topology", "layout", "routing",
         "dispatch", "n_agents", "rounds", "n_questions", "concurrency", "kv_cap_gib",
         "attention_backend", "kv_cache_dtype", "apc")


def collect():
    rows = []
    for path in find_runs(suites=SUITES):
        directory = Path(path)
        config = load_json(str(directory / "config.json"))
        d = describe(path, config)
        if d["suite"].startswith("final_c"):
            if "A100" not in d["gpu"]:
                raise ValueError(f"Unexpected GPU in {directory}")
        elif d["gpu"] != "NVIDIA A100-SXM4-80GB":
            continue
        if (d["n_agents"] != 6
                or d["rounds"] != 3 or d["dispatch"] != "dag"
                or d["arrival_rate"] or not d["apc"]):
            continue
        d["run_dir"] = directory.relative_to(Path(__file__).resolve().parents[1]).as_posix()
        if d["suite"].startswith("final_c") and d["n_questions"] != {1: 50, 32: 300}.get(d["concurrency"]):
            continue  # Exclude short smoke runs.
        # C2 matched baseline/shared layouts at 1 or 32 jobs; C3 all
        # topologies under the 11 GiB BF16 FlashInfer condition.
        is_layout = (d["topology"] == "dense_mad" and d["suite"] != "final_c3_routing"
                     and d["kv_cache_dtype"] == "auto" and d["kv_cap_gib"] == 0)
        is_cache = (d["kv_cap_gib"] == 11 and d["attention_backend"] == "FLASHINFER"
                    and d["kv_cache_dtype"] == "auto" and d["concurrency"] == 32)
        if not (is_layout or is_cache):
            continue
        summary = load_json(str(directory / "summary.json"))
        if summary["n_errors"] or summary["n_jobs"] != d["n_questions"]:
            raise ValueError(f"Incomplete or errored run: {directory}")
        if any(summary.get(m) is None for m in METRICS):
            raise ValueError(f"Missing required metric: {directory}")
        d.update({metric: summary[metric] for metric in METRICS})
        d["driver_version"] = config["env"].get("driver_version", "")
        rows.append(d)
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in GROUP)].append(row)
    out = []
    for key, values in sorted(groups.items()):
        seeds = sorted(v["seed"] for v in values)
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate seed: {key}")
        result = dict(zip(GROUP, key))
        result.update(n_seeds=len(seeds), seeds=" ".join(map(str, seeds)),
                      drivers="; ".join(sorted({v["driver_version"] for v in values})))
        for metric in METRICS:
            mean, sd, _ = mean_sd([v[metric] for v in values])
            result[f"{metric}_mean"] = mean
            result[f"{metric}_sd"] = sd
        out.append(result)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables/module_c"))
    args = parser.parse_args()
    rows = collect()
    if not rows:
        parser.error("No matching run records")
    write_csv(str(args.out_dir / "performance_runs.csv"), rows)
    write_csv(str(args.out_dir / "performance_summary.csv"), aggregate(rows))
    print(f"Summarized {len(rows)} runs")


if __name__ == "__main__":
    main()
