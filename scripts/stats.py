#!/usr/bin/env python
"""Compute paired statistics from saved experiment runs without a GPU."""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from analyze import load_jobs, mcnemar


FAMILIES = {"T1", "T2", "FlashInfer", "FP8", "Quorum", "Routing"}
N_SEEDS = 3
BACKEND_LOG = re.compile(r"Using (\w+) attention backend")
# When a config leaves attention_backend unset, vLLM picks one at startup. These are
# the choices that the server logs of every such run on the lab A100 record. Server
# logs are not committed, so the table stands in for them on other machines.
AUTO_BACKEND = {("0.32.0", "auto"): "FLASH_ATTN", ("0.32.0", "fp8"): "FLASHINFER"}


def effective_engine(engine, env, engine_dir):
    """Return the engine settings with the attention backend and KV dtype vLLM used."""
    engine = {key: value for key, value in engine.items() if key != "seed"}
    engine["kv_cache_dtype"] = engine.get("kv_cache_dtype") or "auto"
    if engine.get("attention_backend"):
        return engine
    log = engine_dir / "server.log"
    found = set(BACKEND_LOG.findall(log.read_text(errors="replace"))) if log.exists() else set()
    if len(found) > 1:
        raise ValueError(f"{log}: several attention backends {sorted(found)}")
    if found:
        engine["attention_backend"] = found.pop()
    elif "A100" in env["gpu_name"]:
        engine["attention_backend"] = AUTO_BACKEND.get((env["vllm"], engine["kv_cache_dtype"]), "auto")
    else:
        engine["attention_backend"] = "auto"
    return engine


def load_arm(pattern, root):
    """Load exactly one set of runs, with one directory for each seed."""
    runs = {}
    settings = []
    for path in sorted(glob.glob(str(root / pattern))):
        directory = Path(path)
        with (directory / "config.json").open() as handle:
            config = json.load(handle)
        seed = config["seed"]
        if seed in runs:
            raise ValueError(f"{pattern}: multiple runs for seed {seed}")
        engine = effective_engine(config["engine"], config["env"], directory.parent)
        setting = {key: value for key, value in config.items()
                   if key not in {"seed", "env", "engine"}}
        setting.update(engine=engine, gpu=config["env"]["gpu_name"],
                       vllm=config["env"]["vllm"])
        settings.append(setting)
        jobs = load_jobs(str(directory.resolve())).set_index("qid", verify_integrity=True)
        if len(jobs) < 2 or len(jobs) != config["n_questions"] or jobs.index.hasnans:
            raise ValueError(f"{directory}: expected a complete set of question IDs")
        if jobs["correct"].isna().any() or not jobs["correct"].isin([True, False]).all():
            raise ValueError(f"{directory}: invalid correctness values")
        with (directory / "summary.json").open() as handle:
            runs[seed] = (jobs, json.load(handle))
    if len(runs) != N_SEEDS:
        raise ValueError(f"{pattern}: expected {N_SEEDS} seeds, found {len(runs)}")
    if any(setting != settings[0] for setting in settings[1:]):
        raise ValueError(f"{pattern}: matched more than one configuration")
    return runs, settings[0]


def bootstrap_ci(values, draws, rng):
    """Resample one row per question, with all its seeds kept together."""
    estimates = np.empty(draws)
    for start in range(0, draws, 256):
        block = estimates[start:start + 256]
        indices = rng.integers(len(values), size=(len(block), len(values)))
        block[:] = values[indices].mean(axis=1)
    return np.quantile(estimates, [0.025, 0.975])


def equivalence_p(differences, margin):
    """Paired t-based TOST on question-level differences averaged over seeds."""
    mean = differences.mean()
    se = differences.std(ddof=1) / np.sqrt(len(differences))
    if se == 0:
        return float(abs(mean) >= margin)
    lower_p = t.sf((mean + margin) / se, df=len(differences) - 1)
    upper_p = t.cdf((mean - margin) / se, df=len(differences) - 1)
    return max(lower_p, upper_p)


def holm_by_family(frame, column):
    """Adjust one type of test at a time within each optimization family."""
    adjusted = pd.Series(index=frame.index, dtype=float)
    for _, group in frame.groupby("family"):
        ordered = group[column].sort_values()
        scaled = ordered.to_numpy() * np.arange(len(ordered), 0, -1)
        adjusted.loc[ordered.index] = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted


def compare(spec, root, margin, draws, rng):
    baseline, base_config = load_arm(spec["baseline"], root)
    variant, var_config = load_arm(spec["variant"], root)
    family = spec["family"]
    # The suite only names the folder that holds the records; every setting is compared.
    run_keys = (set(base_config) | set(var_config)) - {"engine", "suite"}
    run_changes = {k for k in run_keys if base_config.get(k) != var_config.get(k)}
    engine_keys = (set(base_config["engine"]) | set(var_config["engine"])) - {"tag"}
    engine_changes = {k for k in engine_keys
                      if base_config["engine"].get(k) != var_config["engine"].get(k)}
    expected_changes = {"T1": {"dispatch"}, "T2": {"layout"}, "Routing": {"routing"},
                        "FlashInfer": {"attention_backend"}, "FP8": {"kv_cache_dtype"},
                        "Quorum": {"dispatch", "quorum_k"}}[family]
    if run_changes | engine_changes != expected_changes:
        raise ValueError(f"{family}: expected changes {sorted(expected_changes)}, "
                         f"found {sorted(run_changes | engine_changes)}")
    if family == "Routing" and (
            base_config["topology"] != "sparse_mad" or base_config.get("routing") != "ring"
            or var_config.get("routing") != "random" or engine_changes):
        raise ValueError("Routing requires sparse MAD ring vs random with the same engine")
    if family == "Quorum":
        k = var_config["quorum_k"]
        if (engine_changes or base_config["topology"] != "moa" or base_config["rounds"] != 2
                or base_config["dispatch"] != "dag" or base_config.get("quorum_k") is not None
                or var_config["dispatch"] != "quorum" or type(k) is not int
                or not 1 <= k < base_config["n_agents"]):
            raise ValueError("Quorum requires a matched all-parent MoA DAG and a k-of-N variant")
    if baseline.keys() != variant.keys():
        raise ValueError("baseline and variant have different seeds")

    seed_rows = []
    job_metrics = {"accuracy": "correct", "jct_mean_s": "jct",
                   "total_tok_per_q": "total_tokens"}
    base_values = {metric: [] for metric in job_metrics}
    var_values = {metric: [] for metric in job_metrics}
    question_ids = None
    gold = None
    for seed in sorted(baseline):
        a, _ = baseline[seed]
        b, _ = variant[seed]
        if question_ids is None:
            question_ids = a.index.sort_values()
            gold = a.loc[question_ids, "gold"]
        for jobs in (a, b):
            if len(jobs) != len(question_ids) or not question_ids.isin(jobs.index).all():
                raise ValueError(f"seed {seed}: question sets do not match")
            if not jobs.loc[question_ids, "gold"].equals(gold):
                raise ValueError(f"seed {seed}: reference answers do not match")
            jobs["total_tokens"] = jobs["prompt_tokens"] + jobs["completion_tokens"]
        for metric, column in job_metrics.items():
            base_values[metric].append(a.loc[question_ids, column].to_numpy(dtype=float))
            var_values[metric].append(b.loc[question_ids, column].to_numpy(dtype=float))
        seed_rows.append({"label": spec["label"], "family": spec["family"],
                          "seed": seed, **mcnemar(a["correct"], b["correct"])})

    rows = []
    run_metrics = ("gpu_s_per_q", "gpu_s_per_q_steady")
    for metric in (*job_metrics, *run_metrics):
        if metric in job_metrics:
            a = np.stack(base_values[metric])
            b = np.stack(var_values[metric])
            qa, qb = a.mean(axis=0), b.mean(axis=0)
            a, b = a.mean(axis=1), b.mean(axis=1)
            a_ci = bootstrap_ci(qa, draws, rng)
            b_ci = bootstrap_ci(qb, draws, rng)
            delta_ci = bootstrap_ci(qb - qa, draws, rng)
        else:
            try:
                a = np.array([baseline[s][1][metric] for s in sorted(baseline)], dtype=float)
                b = np.array([variant[s][1][metric] for s in sorted(variant)], dtype=float)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid or missing run summary metric {metric}") from exc
            a_ci = b_ci = delta_ci = (np.nan, np.nan)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"{metric}: non-finite observations")
        rows.append({"label": spec["label"], "family": spec["family"], "metric": metric,
                     "suite": base_config["suite"], "gpu": base_config["gpu"],
                     "baseline_engine": base_config["engine"]["tag"],
                     "variant_engine": var_config["engine"]["tag"],
                     "baseline_backend": base_config["engine"].get("attention_backend", "auto"),
                     "variant_backend": var_config["engine"].get("attention_backend", "auto"),
                     "baseline_kv_dtype": base_config["engine"].get("kv_cache_dtype", "auto"),
                     "variant_kv_dtype": var_config["engine"].get("kv_cache_dtype", "auto"),
                     "kv_cap_bytes": base_config["engine"].get("kv_cache_memory_bytes"),
                     "dataset": base_config["dataset"], "topology": base_config["topology"],
                     "concurrency": base_config["concurrency"], "n_questions": len(question_ids),
                     "n_seeds": len(a), "baseline_mean": a.mean(), "baseline_sd": a.std(ddof=1),
                     "variant_mean": b.mean(), "variant_sd": b.std(ddof=1),
                     "delta": (b - a).mean(), "delta_sd": (b - a).std(ddof=1),
                     "baseline_ci_low": a_ci[0], "baseline_ci_high": a_ci[1],
                     "variant_ci_low": b_ci[0], "variant_ci_high": b_ci[1],
                     "delta_ci_low": delta_ci[0], "delta_ci_high": delta_ci[1]})
        if metric == "accuracy":
            rows[-1]["margin_pp"] = 100 * margin
            rows[-1]["tost_p"] = equivalence_p(qb - qa, margin)
    return rows, seed_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", type=Path, help="CSV with label,family,baseline,variant")
    parser.add_argument("--margin-pp", type=float, required=True, help="prespecified TOST margin")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--rng-seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 < args.margin_pp < 100 or args.bootstrap < 1000 or args.rng_seed < 0:
        parser.error("use a margin between 0 and 100 pp, at least 1000 draws and a nonnegative seed")

    specs = pd.read_csv(args.comparisons, dtype=str, keep_default_na=False)
    columns = ["label", "family", "baseline", "variant"]
    if (specs.empty or not set(columns).issubset(specs)
            or specs[columns].eq("").any().any() or specs["label"].duplicated().any()
            or not set(specs["family"]).issubset(FAMILIES)):
        parser.error("supply unique labels, valid families and two path patterns for every comparison")

    rows, seed_rows = [], []
    rng = np.random.default_rng(args.rng_seed)
    root = Path(__file__).resolve().parents[1]
    for spec in specs.to_dict("records"):
        try:
            metrics, tests = compare(spec, root, args.margin_pp / 100, args.bootstrap, rng)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(f"{spec['label']}: {exc}")
        rows.extend(metrics)
        seed_rows.extend(tests)

    summary = pd.DataFrame(rows)
    accuracy = summary.loc[summary["metric"] == "accuracy"].copy()
    accuracy["tost_p_holm"] = holm_by_family(accuracy, "tost_p")
    accuracy["equivalent"] = accuracy["tost_p_holm"] < 0.05
    tests = pd.DataFrame(seed_rows)
    tests["mcnemar_p_holm"] = holm_by_family(tests, "p_value")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("summary", summary), ("accuracy", accuracy), ("mcnemar", tests)):
        frame.to_csv(args.out_dir / f"{name}.csv", index=False)
    columns = ["label", "metric", "baseline_mean", "baseline_sd", "variant_mean",
               "variant_sd", "delta", "delta_ci_low", "delta_ci_high"]
    tables = {"summary": summary[columns], "accuracy": accuracy[
        ["label", "margin_pp", "tost_p", "tost_p_holm", "equivalent"]], "mcnemar": tests}
    for name, frame in tables.items():
        frame.to_latex(args.out_dir / f"{name}.tex", index=False, escape=True,
                       float_format="%.4g", na_rep="--")


if __name__ == "__main__":
    main()
