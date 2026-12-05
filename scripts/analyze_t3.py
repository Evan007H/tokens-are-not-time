from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path

import pandas as pd
import yaml

from analyze import REPO, load_jobs, load_runs

ROOT = Path(REPO)
WORKLOAD_DEFAULTS = {
    "dataset": "gsm8k", "n_questions": 30, "subset_seed": 0, "seed": 0,
    "topology": "dense_mad", "n_agents": 6, "rounds": 3, "layout": "baseline",
    "routing": "ring", "degree": 2, "dispatch": "sequential", "concurrency": 1,
    "arrival_rate": None, "warmup_requests": 20, "profile": False,
}
METRICS = (
    "gpu_s_per_q", "gpu_s_per_q_steady", "accuracy", "kv_usage_max",
    "srv_preemptions", "jct_mean_s", "completion_tok_per_q", "n_errors",
)
ENV_KEYS = (
    "gpu_name", "gpu_memory_gb", "gpu_power_limit_w", "driver_version",
    "cuda_runtime", "vllm", "torch", "transformers", "flashinfer",
)


def kv_kind(engine: dict) -> str | None:
    # 1. Identify KV precision from the engine settings
    dtype = str(engine.get("kv_cache_dtype", "auto")).lower()
    if dtype.startswith("fp8"):
        return "fp8"
    if dtype in ("auto", "bfloat16") and engine.get("dtype") == "bfloat16":
        return "bf16"
    return None


def engine_without_kv(engine: dict) -> dict:
    # Backend is checked separately, including automatically selected backends.
    return {k: v for k, v in engine.items()
            if k not in ("tag", "kv_cache_dtype", "attention_backend")}


def backend_evidence(run: Path, engine: dict) -> str:
    # 1. Read the backend selected in the server logs
    selected = set()
    for path in (run.parent / "server.log", run.parent / "server.log.gz"):
        if not path.exists():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", errors="replace") as stream:
            for line in stream:
                selected.update(re.findall(r"Using\s+([A-Z][A-Z0-9_]*)\s+attention backend", line))
    if selected:
        return "log:" + ",".join(sorted(selected))
    # 2. Use the configured backend when selection logs are unavailable
    requested = engine.get("attention_backend")
    return "config:" + str(requested).upper() if requested else "unknown"


def find_run(df: pd.DataFrame, suite: str, engine: dict, workload: dict):
    # 1. Select candidate runs with the same engine and workload
    if df.empty:
        return None
    candidates = df[(df["suite"] == suite) & (df["engine"] == engine["tag"])]
    for key in ("dataset", "topology", "n_agents", "rounds", "dispatch", "layout",
                "concurrency", "n_questions", "seed"):
        candidates = candidates[candidates[key] == workload[key]]
    # 2. Check the saved workload settings, including the seed
    matches = []
    for _, row in candidates.iterrows():
        cfg = json.loads((ROOT / row["run_dir"] / "config.json").read_text())
        if all(cfg.get(k, default) == workload[k] for k, default in WORKLOAD_DEFAULTS.items()):
            matches.append((row, cfg))
    # 3. Return a unique match; never substitute a different seed
    if len(matches) > 1:
        raise ValueError(f"Ambiguous runs: {suite}/{engine['tag']}, {workload}")
    return matches[0] if matches else None


def compare_pair(bf, fp, expected_bf: dict, expected_fp: dict, sampling: dict) -> dict:
    # 1. Check backend, engine configuration, sampling, and request errors
    result = {}
    issues = []
    for kind, found, expected in (("bf16", bf, expected_bf), ("fp8", fp, expected_fp)):
        row, cfg = found
        result[kind + "_run_dir"] = row["run_dir"]
        evidence = backend_evidence(ROOT / row["run_dir"], cfg["engine"])
        result[kind + "_backend_evidence"] = evidence
        if evidence not in ("log:FLASHINFER", "config:FLASHINFER"):
            issues.append(kind + " backend is not confirmed as FlashInfer")
        if cfg["engine"] != expected or cfg["sampling"] != sampling:
            issues.append(kind + " saved configuration differs from suite YAML")
        if row.get("n_errors", 0) != 0 or cfg.get("n_gpus") != 1:
            issues.append(kind + " has request errors or is not a single-GPU run")
        for metric in METRICS:
            result[kind + "_" + metric] = row.get(metric)
    # 2. Check the hardware/software settings and warm-up counts
    bcfg, fcfg = bf[1], fp[1]
    if engine_without_kv(bcfg["engine"]) != engine_without_kv(fcfg["engine"]):
        issues.append("engine settings differ beyond KV dtype/backend")
    for key in ENV_KEYS:
        if bcfg["env"].get(key) != fcfg["env"].get(key):
            issues.append("environment differs: " + key)
    if bcfg.get("warmup_jobs") != fcfg.get("warmup_jobs"):
        issues.append("warmup job counts differ")
    # 3. Check question counts, IDs, and gold answers
    for kind, found in (("bf16", bf), ("fp8", fp)):
        jobs = load_jobs(found[0]["run_dir"])
        if jobs["qid"].duplicated().any() or len(jobs) != found[1]["n_questions"]:
            issues.append(kind + " question IDs duplicated or question count incomplete")
        if kind == "bf16":
            bjobs = jobs.set_index("qid")
        else:
            fjobs = jobs.set_index("qid")
    if set(bjobs.index) != set(fjobs.index):
        issues.append("question ID sets differ")
    elif not bjobs["gold"].sort_index().equals(fjobs["gold"].sort_index()):
        issues.append("gold answers differ")
    # 4. Calculate differences only after the pair passes the checks
    result["status"] = "invalid_pair" if issues else "paired"
    result["notes"] = "; ".join(issues)
    if not issues:
        for metric, output in (("gpu_s_per_q", "time_reduction_pct"),
                               ("gpu_s_per_q_steady", "steady_time_reduction_pct")):
            b, f = result["bf16_" + metric], result["fp8_" + metric]
            if pd.notna(b) and pd.notna(f) and math.isfinite(b) and math.isfinite(f) and b > 0:
                result[output] = 100 * (b - f) / b
        result["accuracy_delta_pp"] = 100 * (result["fp8_accuracy"] - result["bf16_accuracy"])
        result["paired_questions"] = len(bjobs)
    return result


def main():
    # 1. Read the suite configuration and expected seeds
    parser = argparse.ArgumentParser(description="Compare saved FlashInfer BF16/FP8 KV runs.")
    parser.add_argument("--suite-config", type=Path, default=ROOT / "configs/midterm_fp8kv.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/tables")
    args = parser.parse_args()
    spec = yaml.safe_load(args.suite_config.read_text())
    engines = [{**spec["engine"], **e} for e in spec["engines"]]
    # 2. Match each FP8 engine to a BF16 FlashInfer control with the same settings
    controls = [e for e in engines if kv_kind(e) == "bf16"
                and str(e.get("attention_backend", "")).upper() == "FLASHINFER"]
    variants = [e for e in engines if kv_kind(e) == "fp8"]
    pairs = []
    for fp in variants:
        matches = [b for b in controls if engine_without_kv(b) == engine_without_kv(fp)]
        if len(matches) != 1:
            parser.error(f"Expected one matching FlashInfer BF16 control for {fp['tag']}")
        pairs.append((matches[0], fp))
    if not pairs:
        parser.error("No BF16/FP8 engine pairs found in suite configuration")
    # 3. Load existing records; this does not launch GPU experiments
    df = load_runs(str(ROOT / "results/runs"))
    rows, missing = [], []
    # 4. Compare matching seeds and record any missing runs
    for bf_engine, fp_engine in pairs:
        for workload_spec in spec["workloads"]:
            for seed in sorted(set(args.seeds)):
                w = {**WORKLOAD_DEFAULTS, **spec.get("defaults", {}), **workload_spec, "seed": seed}
                cap = bf_engine.get("kv_cache_memory_bytes")
                meta = {"suite": spec["suite"], "dataset": w["dataset"], "topology": w["topology"],
                        "layout": w["layout"], "dispatch": w["dispatch"], "n_agents": w["n_agents"],
                        "rounds": w["rounds"], "concurrency": w["concurrency"],
                        "n_questions": w["n_questions"], "seed": seed,
                        "kv_budget": f"{cap / 2**30:g} GiB" if cap else "full",
                        "bf16_engine": bf_engine["tag"], "fp8_engine": fp_engine["tag"]}
                bf = find_run(df, spec["suite"], bf_engine, w)
                fp = find_run(df, spec["suite"], fp_engine, w)
                absent = []
                for kind, found, engine in (("bf16", bf, bf_engine), ("fp8", fp, fp_engine)):
                    if found is None:
                        absent.append(kind)
                        missing.append({**meta, "missing_kind": kind, "missing_engine": engine["tag"]})
                if absent:
                    rows.append({**meta, "status": "missing_" + "_and_".join(absent),
                                 "notes": "Matching seed required; no cross-seed substitution"})
                else:
                    rows.append({**meta, **compare_pair(bf, fp, bf_engine, fp_engine, spec["sampling"])})
    # 5. Save the per-seed comparison and missing-run list
    table = pd.DataFrame(rows)
    missing_columns = [*meta, "missing_kind", "missing_engine"]
    missing_table = pd.DataFrame(missing, columns=missing_columns)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("t3_pairs.csv", table), ("t3_missing_runs.csv", missing_table)):
        path = args.output_dir / name
        data.to_csv(path, index=False, float_format="%.6g")
        print(f"Wrote {path}")
    # 6. Print the results (positive time reduction means faster FP8)
    print(f"\nExpected pairs: {len(table)}; valid pairs: {(table.status == 'paired').sum()}; "
          f"invalid pairs: {(table.status == 'invalid_pair').sum()}; missing runs: {len(missing)}")
    columns = ["topology", "layout", "kv_budget", "seed", "status", "bf16_gpu_s_per_q_steady",
               "fp8_gpu_s_per_q_steady", "steady_time_reduction_pct", "accuracy_delta_pp"]
    print(table[[c for c in columns if c in table]].to_string(index=False))
    invalid = table[table.status == "invalid_pair"]
    if not invalid.empty:
        print("\nInvalid pairs:\n" + invalid[["topology", "layout", "kv_budget", "seed", "notes"]].to_string(index=False))
    print("\nPositive reduction = faster FP8. Accuracy delta = FP8 - BF16 (percentage points).")
    print("Descriptive comparison only; accuracy equivalence requires the team's statistics tools.")


if __name__ == "__main__":
    main()
