#!/usr/bin/env python3
"""Estimate GPU seconds per question from recorded closed-loop experiments."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
TARGET = "gpu_s_per_q"
NUMERIC = (
    "uncached_prompt_tok_per_q",
    "completion_tok_per_q",
    "mean_decode_context",
    "concurrency",
)
CATEGORICAL = ("dispatch", "attention_backend", "kv_cache_dtype", "kv_cache_cap")
BASELINES = {"total_tokens": "total_tok_per_q", "api_price": "price_tok_per_q"}
MEASUREMENTS = (TARGET, *NUMERIC, *BASELINES.values())
SCORES = ("cost_model", *BASELINES)
RIDGE_PENALTY = 1.0


def mean_decode_context(calls_path: Path) -> float:
    """Approximate the mean KV context across generated tokens."""
    output_tokens = 0
    context_sum = 0
    with gzip.open(calls_path, "rt") as records:
        for line in records:
            call = json.loads(line)
            prompt = call["prompt_tokens"]
            completion = call["completion_tokens"]
            output_tokens += completion
            # For this call the context grows from prompt to prompt + completion - 1.
            context_sum += completion * (prompt + (completion - 1) / 2)
    if output_tokens == 0:
        raise ValueError("no recorded output tokens for the decode context estimate")
    return context_sum / output_tokens


def configuration_keys(cfg: dict) -> tuple[str, str]:
    """Identify a configuration and a group that differs only in topology."""
    settings = {k: v for k, v in cfg.items() if k not in {"suite", "seed", "env", "engine"}}
    settings["engine"] = {k: v for k, v in cfg["engine"].items() if k not in {"tag", "seed"}}
    settings["gpu"] = cfg["env"]["gpu_name"]
    settings["vllm"] = cfg["env"]["vllm"]
    config = json.dumps(settings, sort_keys=True)
    del settings["topology"]
    return hashlib.sha256(config.encode()).hexdigest(), json.dumps(settings, sort_keys=True)


def load_run_features(runs: Path, gpu: str | None) -> pd.DataFrame:
    rows = []
    for path in sorted(runs.glob("*/*/*/config.json")):
        try:
            cfg = json.loads(path.read_text())
            hardware = cfg["env"]["gpu_name"]
            if (cfg["suite"] == "smoke" or cfg.get("profile")
                    or cfg.get("arrival_rate") is not None or (gpu and gpu != hardware)):
                continue

            summary = json.loads(path.with_name("summary.json").read_text())
            features = {k: float(summary[k]) for k in (TARGET, NUMERIC[0], NUMERIC[1], *BASELINES.values())}
            features["concurrency"] = int(cfg["concurrency"])
            features["mean_decode_context"] = mean_decode_context(path.with_name("calls.jsonl.gz"))
            if not all(np.isfinite(v) and v >= 0 for v in features.values()):
                raise ValueError("non-finite or negative measurements")
            if any(features[name] <= 0 for name in (TARGET, "concurrency", *BASELINES.values())):
                raise ValueError("GPU time, concurrency and baseline values must be positive")

            engine = cfg["engine"]
            config_id, condition_key = configuration_keys(cfg)
            rows.append(dict(
                features,
                config_id=config_id,
                condition_key=condition_key,
                seed=cfg["seed"],
                run_dir=path.parent.relative_to(runs).as_posix(),
                dataset=cfg["dataset"],
                topology=cfg["topology"],
                gpu=hardware,
                n_agents=cfg["n_agents"],
                rounds=cfg["rounds"],
                n_questions=cfg["n_questions"],
                dispatch=cfg["dispatch"],
                layout=cfg["layout"],
                attention_backend=engine.get("attention_backend") or "auto",
                kv_cache_dtype=engine.get("kv_cache_dtype") or "auto",
                kv_cache_cap=str(engine.get("kv_cache_memory_bytes") or "default"),
            ))
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.parent}: {exc}") from exc
    if not rows:
        raise ValueError(f"no matching closed-loop runs in {runs}")
    frame = pd.DataFrame(rows)
    if frame["gpu"].nunique() != 1:
        raise ValueError("select one hardware platform with --gpu")
    return frame


def average_configs(runs: pd.DataFrame) -> pd.DataFrame:
    # Give every seed equal weight even when a configuration was rerun.
    values = list(MEASUREMENTS)
    per_seed = runs.groupby(["config_id", "seed"])[values].mean()
    grouped = per_seed.groupby(level="config_id")
    metadata = runs.drop(columns=[*values, "seed", "run_dir"]).groupby("config_id").first()
    metadata["n_seeds"] = grouped.size()
    metadata["n_runs"] = runs.groupby("config_id").size()
    metadata["run_dirs"] = runs.groupby("config_id")["run_dir"].agg("|".join)
    return metadata.join(grouped.mean()).reset_index()


def split_configs(configs: pd.DataFrame, split_seed: int) -> pd.Series:
    counts = configs.groupby("condition_key").size()
    keys = sorted(counts.index)
    if len(keys) < 2:
        raise ValueError("need at least two comparison groups for a held-out split")
    Random(split_seed).shuffle(keys)
    # Keep entire comparison groups together, so test rankings have no training rows.
    sizes = counts.loc[keys].to_numpy()
    cut = int(np.argmin(np.abs(2 * np.cumsum(sizes)[:-1] - sizes.sum()))) + 1
    return configs["condition_key"].isin(keys[:cut])


def fit_predict_cost(train: pd.DataFrame, configs: pd.DataFrame) -> np.ndarray:
    """Fit a log-linear ridge model using training-only feature scales and levels."""
    training_numeric = np.log1p(train[list(NUMERIC)].to_numpy())
    center = training_numeric.mean(axis=0)
    scale = training_numeric.std(axis=0)
    scale[scale == 0] = 1
    levels = [
        (field, value)
        for field in CATEGORICAL
        for value in sorted(train[field].unique())
    ]

    def design(frame: pd.DataFrame) -> np.ndarray:
        numeric = (np.log1p(frame[list(NUMERIC)].to_numpy()) - center) / scale
        categories = [(frame[field] == value).to_numpy(dtype=float) for field, value in levels]
        return np.column_stack([np.ones(len(frame)), numeric, *categories])

    x = design(train)
    penalty = np.eye(x.shape[1]) * np.sqrt(RIDGE_PENALTY)
    penalty[0, 0] = 0  # Leave the intercept unpenalized.
    y = np.concatenate([np.log(train[TARGET].to_numpy()), np.zeros(x.shape[1])])
    coefficients, *_ = np.linalg.lstsq(np.vstack([x, penalty]), y, rcond=None)
    return np.exp(design(configs) @ coefficients)


def ranking_scores(test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition_id, group in test.groupby("condition_id"):
        if len(group) < 2:
            continue
        actual_order = " < ".join(group.sort_values([TARGET, "topology"])["topology"])
        for model in SCORES:
            # The baseline calibration is a positive scale, so the raw score has the same order.
            estimate = BASELINES.get(model, model)
            tau = kendalltau(group[TARGET], group[estimate], variant="b").statistic
            rows.append({
                "condition_id": condition_id,
                "dataset": group["dataset"].iloc[0],
                "n_topologies": len(group),
                "method": model,
                "kendall_tau": tau,
                "measured_order": actual_order,
                "estimated_order": " < ".join(group.sort_values([estimate, "topology"])["topology"]),
            })
    return pd.DataFrame(rows, columns=[
        "condition_id", "dataset", "n_topologies", "method", "kendall_tau",
        "measured_order", "estimated_order",
    ])


def evaluate(configs: pd.DataFrame, split_seed: int):
    configs = configs.copy()
    training = split_configs(configs, split_seed)
    train = configs.loc[training]
    configs["split"] = np.where(training, "train", "test")
    configs["condition_id"] = configs["condition_key"].map(
        lambda key: hashlib.sha256(key.encode()).hexdigest()
    )
    configs["cost_model"] = fit_predict_cost(train, configs)
    for method, column in BASELINES.items():
        # Convert each baseline to seconds using only the training configurations.
        scale = np.exp(np.mean(np.log(train[TARGET]) - np.log(train[column])))
        configs[method] = configs[column] * scale
    if not np.isfinite(configs[list(SCORES)].to_numpy()).all():
        raise ValueError("the model produced non-finite predictions")

    test = configs.loc[~training]
    ranks = ranking_scores(test)
    actual = test[TARGET].to_numpy()
    total_variation = np.sum((actual - actual.mean()) ** 2)
    metrics = []
    for model in SCORES:
        residual = test[model].to_numpy() - actual
        taus = ranks.loc[ranks["method"] == model, "kendall_tau"].dropna()
        metrics.append({
            "method": model,
            "n_train_configs": len(train),
            "n_test_configs": len(test),
            "mape_pct": 100 * np.mean(np.abs(residual / actual)),
            "r_squared": 1 - np.sum(residual**2) / total_variation if total_variation else np.nan,
            "mean_kendall_tau": taus.mean(),
            "n_rank_groups": len(taus),
        })
    return configs.drop(columns="condition_key"), pd.DataFrame(metrics), ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--gpu", help="exact GPU name to select when the records mix GPUs")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/tables/cost_model")
    args = parser.parse_args()
    try:
        runs = load_run_features(args.runs, args.gpu)
        predictions, metrics, rankings = evaluate(average_configs(runs), args.split_seed)
    except ValueError as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out_dir / "predictions.csv", index=False)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    rankings.to_csv(args.out_dir / "rankings.csv", index=False)
    print(f"{len(runs)} runs, {len(predictions)} configurations")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
