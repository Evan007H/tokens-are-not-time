"""Analyze the complete E2 MoA suite, including A1's paired accuracy tests."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import yaml

from analyze import load_calls, load_jobs


ROOT = Path(__file__).resolve().parents[1]
SUITE = "final_e2_quorum"
LOADS = {1: 30, 32: 300}
SEEDS = (0, 1, 2)
PRIMARY = {1: "jct_mean_s", 32: "gpu_s_per_q"}


def validate_records(path, summary, n_questions, k):
    jobs = load_jobs(str(path))
    calls = load_calls(str(path))
    if (len(jobs) != n_questions or jobs["qid"].nunique() != n_questions
            or jobs["job_id"].nunique() != n_questions or summary["n_jobs"] != n_questions
            or len(calls) != 7 * n_questions or summary["n_calls"] != len(calls)
            or summary["n_errors"] != 0 or not jobs["n_errors"].eq(0).all()
            or not jobs["n_calls"].eq(7).all() or calls["error"].notna().any()):
        raise ValueError(f"{path}: expected complete error-free jobs with seven calls each")
    qids = jobs.set_index("job_id")["qid"]
    if not calls["job_id"].map(qids).eq(calls["qid"]).all():
        raise ValueError(f"{path}: call and job IDs disagree")
    kept, omitted = [], []
    for job_id, group in calls.groupby("job_id"):
        proposers = group[group["role"] == "proposer"].set_index("agent")
        proposals = proposers["t_end"]
        aggregator = group[group["role"] == "aggregator"]
        if sorted(proposals.index) != list(range(6)) or len(aggregator) != 1:
            raise ValueError(f"{path}: incomplete MoA call trace for {job_id}")
        selected = proposals.index
        if k != 6:
            selected = aggregator.iloc[0]["quorum_sources"]
            if (not isinstance(selected, list) or len(selected) != k
                    or selected != sorted(set(selected)) or not set(selected) <= set(proposals.index)):
                raise ValueError(f"{path}: invalid quorum_sources for {job_id}")
            last_selected = proposals.loc[selected].max()
            if last_selected > min(aggregator.iloc[0]["t_submit"], proposals.drop(selected).min()):
                raise ValueError(f"{path}: quorum did not use first {k} completed proposals for {job_id}")
        for agent, tokens in proposers["completion_tokens"].items():
            (kept if agent in selected else omitted).append(tokens)
    # The single GPU is occupied through the final outstanding proposer, even
    # when the aggregator has already answered and the last job's JCT has ended.
    finish = max(jobs["t_end"].max(), calls["t_end"].max())
    cost = (finish - jobs["t_start"].min()) / n_questions
    if not math.isclose(cost, summary["gpu_s_per_q"], abs_tol=1e-8):
        raise ValueError(f"{path}: GPU cost does not match the full measured window")
    if (not math.isclose(summary["accuracy"], jobs["correct"].mean())
            or not math.isclose(summary["jct_mean_s"], jobs["jct"].mean())
            or not math.isfinite(summary["gpu_s_per_q"]) or summary["gpu_s_per_q"] <= 0
            or not jobs["jct"].gt(0).all() or not math.isfinite(summary["jct_mean_s"])):
        raise ValueError(f"{path}: invalid latency, cost or accuracy in saved records")
    aggregators = calls[calls["role"] == "aggregator"]
    return dict(aggregator_prompt_tokens=aggregators["prompt_tokens"].mean(),
                kept_proposal_tokens=sum(kept) / len(kept),
                omitted_proposal_tokens=sum(omitted) / len(omitted) if omitted else math.nan,
                length_limited_calls_pct=100 * calls["finish_reason"].eq("length").mean(),
                length_limited_aggregators_pct=100 * aggregators["finish_reason"].eq("length").mean())


def paired_savings(runs):
    """Compare each threshold with the same seed and load before averaging."""
    metric = runs["jct_mean_s"].where(runs["concurrency"] == 1, runs["gpu_s_per_q"])
    keys = [runs["concurrency"], runs["seed"]]
    control = metric.where(runs["k"] == 6).groupby(keys).transform("first")
    return 100 * (1 - metric / control)


def read_runs(runs):
    spec = yaml.safe_load((ROOT / "configs" / f"{SUITE}.yaml").read_text())
    engine = {**spec["engine"], **spec["engines"][0]}
    run_root = runs.resolve() / SUITE / engine["tag"]
    try:
        manifest_root = run_root.relative_to(ROOT)
    except ValueError:
        manifest_root = run_root

    comparisons, rows = [], []
    for concurrency, n_questions in LOADS.items():
        patterns = {}
        for k in (6, 4, 5):
            dispatch = "dag" if k == 6 else "quorum"
            suffix = "" if k == 6 else f"-k{k}"
            prefix = f"gsm8k-moa-N6R2-{dispatch}-baseline-C{concurrency}-q{n_questions}-s"
            patterns[k] = (manifest_root / f"{prefix}[012]{suffix}").as_posix()
            for seed in SEEDS:
                path = run_root / f"{prefix}{seed}{suffix}"
                config = json.loads((path / "config.json").read_text())
                expected = dict(spec["defaults"], suite=SUITE, engine=engine, sampling=spec["sampling"],
                                dataset="gsm8k", topology="moa", n_agents=6, rounds=2,
                                layout="baseline", n_gpus=1, concurrency=concurrency,
                                n_questions=n_questions, seed=seed, dispatch=dispatch,
                                quorum_k=k if k != 6 else None, arrival_rate=None)
                for key, value in expected.items():
                    if config.get(key) != value:
                        raise ValueError(f"{path}: unexpected {key}: {config.get(key)!r}")
                env = config["env"]
                git_info = env.get("git")
                commit = git_info.get("commit") if isinstance(git_info, dict) else None
                if isinstance(git_info, dict) and git_info.get("dirty"):
                    raise ValueError(f"{path}: dirty source tree in formal measurements")
                if not isinstance(commit, str) or not commit.strip():
                    raise ValueError(f"{path}: missing env.git.commit")
                summary = json.loads((path / "summary.json").read_text())
                diagnostics = validate_records(path, summary, n_questions, k)
                rows.append(dict(k=k, concurrency=concurrency, n_questions=n_questions, seed=seed,
                                 git_commit=commit, gpu=env["gpu_name"], vllm=env["vllm"],
                                 backend=engine["attention_backend"],
                                 kv_dtype=engine["dtype"] if engine["kv_cache_dtype"] == "auto"
                                 else engine["kv_cache_dtype"], dataset=config["dataset"],
                                 jct_mean_s=summary["jct_mean_s"], gpu_s_per_q=summary["gpu_s_per_q"],
                                 accuracy=summary["accuracy"], run_dir=(manifest_root / path.name).as_posix(),
                                 **diagnostics))
        for k in (4, 5):
            comparisons.append(dict(label=f"MoA k={k} vs k=6, C={concurrency}", family="Quorum",
                                    baseline=patterns[6], variant=patterns[k]))
    runs_frame = pd.DataFrame(rows)
    if len(runs_frame[["gpu", "vllm"]].drop_duplicates()) != 1:
        raise ValueError("E2 formal conditions must share a GPU model and vLLM version")
    if runs_frame["git_commit"].nunique() != 1:
        raise ValueError("E2 formal conditions must use the same env.git.commit in all 18 runs")
    runs_frame["primary_savings_pct"] = paired_savings(runs_frame)
    return runs_frame, pd.DataFrame(comparisons)


def make_figure(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.15))
    fig.subplots_adjust(left=.082, right=.986, top=.743, bottom=.16, wspace=.29)
    panels = [(1, "Mean job latency (s)", "#25538a"),
              (32, "GPU-seconds per question", "#b54d19")]
    for ax, (concurrency, ylabel, color) in zip(axes, panels):
        metric = PRIMARY[concurrency]
        data = runs.loc[runs["concurrency"] == concurrency]
        by_k = data.groupby("k")[metric]
        means = by_k.mean()
        for seed, offset in zip(SEEDS, (-.24, -.14, -.04)):
            observations = data.loc[data["seed"] == seed]
            ax.scatter(observations["k"] + offset, observations[metric], s=15, facecolor="white",
                       edgecolor=color, linewidth=.95, zorder=3)
        ax.errorbar(means.index + .16, means, yerr=by_k.std(), fmt="D", markersize=4.5,
                    color=color, capsize=4, linewidth=1.4, capthick=1.4, zorder=3)
        ax.set_xticks([4, 5, 6], ["k = 4", "k = 5", "k = 6 (all)"])
        ax.set_xlim(3.52, 6.48)
        ax.margins(y=.12)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(f"C = {concurrency}  ·  {LOADS[concurrency]} GSM8K questions",
                     fontsize=8.5, fontweight="bold", color=color)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#aab4c2")
        ax.tick_params(labelsize=8, length=0, pad=4)
        ax.grid(axis="y", color="#dce3eb", linewidth=.6)
    style = dict(color="#263648", linestyle="none", markersize=4)
    handles = [Line2D([], [], marker="o", markerfacecolor="white", label="Individual seeds", **style),
               Line2D([], [], marker="D", label="Mean ± 1 SD across three seeds", **style)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8,
               handletextpad=.25, borderaxespad=.15)
    metadata = {"CreationDate": None} if path.suffix.lower() == ".pdf" else None
    fig.savefig(path, metadata=metadata)
    plt.close(fig)


def report_table(conditions, stats_dir):
    """Render a complete IEEE table float using the A1-adjusted results."""
    accuracy = pd.read_csv(stats_dir / "accuracy.csv").set_index("label")
    mcnemar = pd.read_csv(stats_dir / "mcnemar.csv").groupby("label")
    metadata = conditions.iloc[0]
    # Escape run metadata before inserting it in a LaTeX caption.
    escapes = str.maketrans({c: "\\" + c for c in "#$%&_{}"} |
                            {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}",
                             "^": r"\textasciicircum{}"})
    setup = ", ".join(str(metadata[key]).translate(escapes)
                      for key in ("gpu", "backend", "kv_dtype")) + " KV"
    setup = setup.replace("FLASHINFER", "FlashInfer").replace("bfloat16 KV", "BF16 KV")
    margin = accuracy["margin_pp"].iloc[0]
    # Keep the two figures quoted in the text synchronized with the table.
    k4 = conditions[conditions["k"] == 4].set_index("concurrency")
    commands = []
    for load, name in [(1, "Latency"), (32, "Cost")]:
        row = k4.loc[load]
        value = (rf"{row.primary_savings_pct_mean:.2f}\,\mathord{{\pm}}\,"
                 rf"{row.primary_savings_pct_std:.2f}\%")
        commands.append(rf"\newcommand{{\EQuorum{name}Saving}}{{${value}$}}")
    for k, name in [(4, "Four"), (6, "All")]:
        row = conditions[(conditions["concurrency"] == 32) & (conditions["k"] == k)].iloc[0]
        context = rf"{row.aggregator_prompt_tokens_mean:.1f} \pm {row.aggregator_prompt_tokens_std:.1f}"
        commands.append(rf"\newcommand{{\EQuorum{name}Context}}{{$ {context}$}}")
    lines = [*commands, r"\newcommand{\QuorumTable}{", r"\begin{table*}[t]", r"\centering",
             rf"\caption{{MoA quorum on GSM8K ({setup}). Means $\pm$ sample SD across three seeds. "
             r"Savings compare each seed with its $k=6$ control at the same load.}",
             r"\label{tab:e2-quorum}", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{lcrrrrr}", r"\toprule",
             r"Load (questions) & $k$ & Primary metric & Savings (\%) & Accuracy (\%) & "
             r"McNemar & TOST adj.\ $p$ \\", r"\midrule"]
    for concurrency, n_questions in LOADS.items():
        metric = PRIMARY[concurrency]
        digits = 3 if concurrency == 1 else 4
        unit = "s/job" if concurrency == 1 else "GPU-s/q"
        by_k = conditions[conditions["concurrency"] == concurrency].set_index("k")
        for k in (6, 4, 5):
            row = by_k.loc[k]
            count = pvalue = savings = "---"
            if k != 6:
                label = f"MoA k={k} vs k=6, C={concurrency}"
                count = f"{(mcnemar.get_group(label)['mcnemar_p_holm'] < 0.05).sum()}/3"
                test = accuracy.loc[label]
                p = test["tost_p_holm"]
                pvalue = "<0.001" if p < 0.001 else f"{p:.4g}"
                if test["equivalent"]:
                    pvalue += "^{*}"
                pvalue = "$" + pvalue + "$"
                savings = rf"${row.primary_savings_pct_mean:.2f} \pm {row.primary_savings_pct_std:.2f}$"
            load = f"$C={concurrency}$ ({n_questions})" if k == 6 else ""
            lines.append(rf"{load} & {k} & $"
                         rf"{row[metric + '_mean']:.{digits}f} \pm {row[metric + '_std']:.{digits}f}$ "
                         rf"{unit} & {savings} & ${100 * row.accuracy_mean:.2f} \pm {100 * row.accuracy_std:.2f}$ "
                         rf"& {count} & {pvalue} \\")
        if concurrency == 1:
            lines.append(r"\midrule")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}\par\smallskip",
                      r"\parbox{0.96\linewidth}{\footnotesize McNemar counts seeds with adjusted "
                      r"$p<0.05$. Holm correction covers 12 paired McNemar tests and four TOST "
                      r"comparisons separately. $^{*}$Accuracy is equivalent to the control within "
                      rf"$\pm {margin:g}$ percentage points (adjusted $p<0.05$).}}",
                      r"\end{table*}", "}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/tables/e2_quorum")
    parser.add_argument("--figure", type=Path, default=ROOT / "report/figures/e2_quorum.pdf")
    parser.add_argument("--table", type=Path, default=ROOT / "report/tables/e2_quorum.tex")
    parser.add_argument("--margin-pp", type=float, required=True,
                        help="A1 equivalence margin in percentage points; choose before viewing outcomes")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    try:
        runs, comparisons = read_runs(args.runs)
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp)
            manifest = staged / "comparisons.csv"
            comparisons.to_csv(manifest, index=False)
            subprocess.run([sys.executable, str(ROOT / "scripts/stats.py"), str(manifest),
                            "--margin-pp", str(args.margin_pp), "--bootstrap", str(args.bootstrap),
                            "--out-dir", str(staged)], check=True)
            runs.to_csv(staged / "per_seed.csv", index=False)
            grouped = runs.groupby(["gpu", "vllm", "backend", "kv_dtype", "dataset", "concurrency",
                                    "n_questions", "k"])
            metrics = ["jct_mean_s", "gpu_s_per_q", "accuracy", "primary_savings_pct",
                       "aggregator_prompt_tokens", "kept_proposal_tokens", "omitted_proposal_tokens",
                       "length_limited_calls_pct", "length_limited_aggregators_pct"]
            table = grouped[metrics].agg(["mean", "std"])
            table.columns = ["_".join(pair) for pair in table.columns]
            table["n_seeds"] = grouped.size()
            table.to_csv(staged / "conditions.csv")
            plot = staged / ("e2_quorum" + args.figure.suffix)
            make_figure(runs, plot)
            tex = staged / "e2_quorum_table.tex"
            tex.write_text(report_table(table.reset_index(), staged), encoding="utf-8")
            args.out_dir.mkdir(parents=True, exist_ok=True)
            args.figure.parent.mkdir(parents=True, exist_ok=True)
            args.table.parent.mkdir(parents=True, exist_ok=True)
            destinations = {plot: args.figure, tex: args.table}
            for output in staged.glob("*.csv"):
                shutil.copyfile(output, args.out_dir / output.name)
            for output, destination in destinations.items():
                shutil.copyfile(output, destination)
    except (OSError, EOFError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"E2 analysis: {exc}\n")
    print(f"Wrote E2 and A1 results to {args.out_dir}, {args.figure} and {args.table}")


if __name__ == "__main__":
    main()
