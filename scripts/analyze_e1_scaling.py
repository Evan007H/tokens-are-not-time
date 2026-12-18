"""Generate the E1 plots, IEEE table and paired A1 results from saved runs."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUITE = "final_t1_scaling"
POINTS = [(4, 3), (6, 3), (8, 3), (6, 2), (6, 4)]
KEYS = ["topology", "N", "R"]
SEEDS = (0, 1, 2)
PHASES = ("prefill", "decode", "idle")
MARKS = {"dense_mad": ("Dense", "#25538a", "o"), "sparse_mad": ("Sparse", "#b54d19", "s")}


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_traces(path, n, rounds, summary):
    jobs = sorted(read_rows(path / "jobs.jsonl.gz"), key=lambda j: j["job_id"])
    calls = read_rows(path / "calls.jsonl.gz")
    require(len(jobs) == len({j["job_id"] for j in jobs}) == len({j["qid"] for j in jobs})
            == summary["n_jobs"] == 30 and len(calls) == summary["n_calls"] == 30 * n * rounds
            and not summary["n_errors"], f"Unexpected counts or errors in {path}")
    by_job = defaultdict(dict)
    for c in calls:
        require(not c["error"] and c["t_submit"] <= c["t_first"] <= c["t_end"],
                f"Call timing or error in {path}")
        by_job[c["job_id"]][c["round"], c["agent"]] = c
    seeds, overlap = [], []
    nodes = [(t, i) for t in range(rounds) for i in range(n)]
    for j in jobs:
        rows = by_job[j["job_id"]]
        require(set(rows) == set(nodes) and j["n_calls"] == len(nodes) and not j["n_errors"]
                and j["jct"] > 0 and math.isclose(j["jct"], j["t_end"] - j["t_start"], abs_tol=1e-6)
                and all(c["qid"] == j["qid"] for c in rows.values()), f"Bad job in {path}")
        seeds.extend(rows[node]["seed"] for node in nodes)
        for t in range(1, rounds):
            # How early did any next-round call start relative to the last prior finish?
            last = max(rows[t - 1, i]["t_end"] for i in range(n))
            first = min(rows[t, i]["t_submit"] for i in range(n))
            overlap.append(max(0., last - first))
    jct = mean(j["jct"] for j in jobs)
    acc = mean(float(j["correct"]) for j in jobs)
    phases = {p: summary[f"phase_{p}_s"] for p in PHASES}
    require(math.isclose(jct, summary["jct_mean_s"]) and math.isclose(acc, summary["accuracy"])
            and min(phases.values()) >= 0 and math.isclose(sum(phases.values()), jct, abs_tol=1e-6),
            f"Summary mismatch in {path}")
    metrics = dict(jct_s=jct, accuracy_pct=100 * acc, overlap_s=mean(overlap), n_calls=len(calls),
                   at_length_limit=sum(c["finish_reason"] == "length" for c in calls))
    metrics.update({p + "_pct": 100 * value / jct for p, value in phases.items()})
    return tuple((j["qid"], j["gold"]) for j in jobs), seeds, metrics


def collect(repo):
    spec = yaml.safe_load((repo / "configs" / (SUITE + ".yaml")).read_text(encoding="utf-8"))
    eng = {**spec["engine"], **spec["engines"][0]}
    root = Path("results/runs") / SUITE / eng["tag"]
    require(spec["suite"] == SUITE and eng["attention_backend"] == "FLASHINFER"
            and eng["model"] == "Qwen/Qwen3-4B-Instruct-2507"
            and eng["dtype"] == "bfloat16" and eng["kv_cache_dtype"] == "auto"
            and eng["enable_prefix_caching"], "Unexpected engine settings")
    defaults = dict(dataset="gsm8k", n_questions=30, concurrency=1, subset_seed=0,
                    layout="baseline", routing="ring", degree=2)
    require(defaults.items() <= spec["defaults"].items(), "Unexpected workload settings")
    settings, questions, call_seeds = set(), set(), {}
    runs, manifest = [], []
    for topology in MARKS:
        for n, r in POINTS:
            comp = dict(label=f"{topology} N{n}R{r}", family="T1")
            for policy, arm in (("sequential", "baseline"), ("dag", "variant")):
                w = dict(topology=topology, n_agents=n, rounds=r, dispatch=policy)
                require(w in spec["workloads"], f"{w} missing from suite")
                stem = f"gsm8k-{topology}-N{n}R{r}-{policy}-baseline-C1-q30-s"
                comp[arm] = (root / (stem + "[012]")).as_posix()
                for seed in SEEDS:
                    path = repo / root / (stem + str(seed))
                    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
                    env = cfg["env"]
                    expected = {**spec["defaults"], **w, "seed": seed, "suite": SUITE,
                                "engine": eng, "sampling": spec["sampling"], "n_gpus": 1,
                                "arrival_rate": None}
                    require(all(cfg[k] == v for k, v in expected.items()), f"Config mismatch in {path}")
                    commit = env["git"]["commit"]
                    require(commit and commit.strip() and not env["git"]["dirty"]
                            and env["gpu_name"] == "NVIDIA A100-SXM4-80GB" and env["vllm"] == "0.32.0",
                            f"Source or platform mismatch in {path}")
                    settings.add((env["hostname"], env["gpu_index"], commit))
                    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
                    qids, seeds, metrics = check_traces(path, n, r, summary)
                    questions.add(qids)
                    pair = (topology, n, r, seed)
                    require(call_seeds.setdefault(pair, seeds) == seeds, f"Seed mismatch in {path}")
                    runs.append(dict(topology=topology, N=n, R=r, dispatch=policy, seed=seed,
                                     **metrics, gpu=env["gpu_name"], vllm=env["vllm"],
                                     backend=eng["attention_backend"], kv_dtype=eng["dtype"],
                                     dataset=cfg["dataset"], n_questions=cfg["n_questions"],
                                     concurrency=cfg["concurrency"], commit=commit,
                                     path=path.relative_to(repo).as_posix()))
            manifest.append(comp)
    require(len(settings) == len(questions) == 1, "GPU, source or question mismatch")
    return pd.DataFrame(runs), pd.DataFrame(manifest)


def summarize(runs, folder):
    runs.to_csv(folder / "per_seed.csv", index=False)
    metrics = ["jct_s", "accuracy_pct", "prefill_pct", "decode_pct", "idle_pct", "overlap_s"]
    stats = runs.groupby(KEYS + ["dispatch"], sort=False)[metrics].agg(["mean", "std"])
    stats.columns = ["_".join(x) for x in stats.columns]
    stats.to_csv(folder / "conditions.csv")
    pairs = runs.pivot(index=KEYS + ["seed"], columns="dispatch", values="jct_s")
    pairs["speedup"] = pairs["sequential"] / pairs["dag"]
    pairs.to_csv(folder / "paired_times.csv")
    avg = pairs.groupby(KEYS)["speedup"].agg(["mean", "std"])
    avg.to_csv(folder / "speedup.csv")
    return avg, stats


def save_plots(avg, stats, figures):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": "#bdcad6",
                         "axes.spines.right": False, "axes.spines.top": False})
    metrics = [
        ("e1_scaling", avg.reset_index(), "", "Speedup (×)", (2.5, 6.1)),
        ("e1_phases", stats.xs("dag", level="dispatch").reset_index(),
         "prefill_pct_", "Waiting for first token (%)", (0, 24)),
    ]
    for name, data, prefix, ylabel, limits in metrics:
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(3.47, 1.95))
        fig.subplots_adjust(left=.15, right=.985, top=.80, bottom=.23, wspace=.12)
        for ax, x, other, val, xlabel in [
            (axes[0], "N", "R", 3, "Agents (R = 3)"),
            (axes[1], "R", "N", 6, "Rounds (N = 6)"),
        ]:
            for top, (label, color, marker) in MARKS.items():
                sub = data[(data[other] == val) & (data.topology == top)].sort_values(x)
                ax.errorbar(sub[x], sub[prefix + "mean"], yerr=sub[prefix + "std"],
                            fmt=marker + "-", label=label, ms=3.6, lw=1.2,
                            elinewidth=1, capsize=2, color=color)
            ax.set_xticks(sub[x])
            ax.set_ylim(*limits)
            ax.set_xlabel(xlabel)
            ax.margins(x=.12)
            ax.tick_params(length=0, pad=3)
            ax.grid(axis="y", lw=.55, color="#dde5ec")
            ax.set_axisbelow(True)
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
                   frameon=False, handlelength=1.6, columnspacing=1.4)
        fig.savefig(figures / (name + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)


def report_table(avg, stats, folder):
    accuracy = pd.read_csv(folder / "accuracy.csv").set_index("label")
    tests = pd.read_csv(folder / "mcnemar.csv")
    require(len(accuracy) == 10 and len(tests) == 30, "Incomplete A1 output")

    def estimate(row, prefix="", unit="", digits=2):
        value = rf"{row[prefix + 'mean']:.{digits}f} \pm {row[prefix + 'std']:.{digits}f}"
        return "$(" + value + ")" + unit + "$" if unit else "$" + value + "$"

    sparse = ("sparse_mad", 8, 3)
    overlap = estimate(stats.loc[sparse + ("dag",)], "overlap_s_", r"\,\mathrm{s}")
    speed = estimate(avg.loc[sparse], unit=r"\times")
    dense = stats.loc[("dense_mad", 8, 3, "dag")]
    decode = estimate(dense, "decode_pct_", r"\%")
    idle = estimate(dense, "idle_pct_", r"\%", digits=4)
    lines = [
        "% Generated by scripts/analyze_e1_scaling.py.",
        rf"\newcommand{{\ESparseSpeedup}}{{{speed}}}",
        rf"\newcommand{{\ESparseOverlap}}{{{overlap}}}",
        rf"\newcommand{{\EDenseDecode}}{{{decode}}}",
        rf"\newcommand{{\EDenseIdle}}{{{idle}}}",
        r"\newcommand{\ScalingTable}{", r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Single-job debate on one A100-SXM4-80GB (FlashInfer, BF16 KV, "
        r"30 GSM8K questions, $C=1$). Times, speedups and T1 phase shares show mean $\pm$ "
        r"sample SD across three seeds. Accuracy differences use paired 95\% bootstrap "
        r"intervals over questions.}",
        r"\label{tab:final-e1-scaling}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccrrrrrrr}",
        r"\toprule",
        r"Debate & $N$ & $R$ & Sequential (s) & T1 (s) & Speedup ($\times$) & "
        r"Wait (\%) & Decode (\%) & Idle (\%) & $\Delta$ Accuracy (pp) \\",
    ]
    for top, (label, _, _) in MARKS.items():
        lines.append(r"\midrule")
        for n, r in POINTS:
            key = (top, n, r)
            serial = stats.loc[key + ("sequential",)]
            dag = stats.loc[key + ("dag",)]
            a = accuracy.loc[f"{top} N{n}R{r}"]
            delta = (rf"$ {100*a.delta:.1f}\;[{100*a.delta_ci_low:.1f},"
                     rf"{100*a.delta_ci_high:.1f}]$")
            cells = [label, str(n), str(r), estimate(serial, "jct_s_"), estimate(dag, "jct_s_"),
                     estimate(avg.loc[key]), estimate(dag, "prefill_pct_"),
                     estimate(dag, "decode_pct_"), estimate(dag, "idle_pct_", digits=4), delta]
            lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}\par\smallskip",
        r"\parbox{0.96\linewidth}{\footnotesize Wait includes queueing and prefill whenever "
        r"any call awaits its first token. Decode counts intervals with only decoding calls. "
        r"Idle means no call in flight. Accuracy is T1 minus sequential in percentage points.}",
        r"\end{table*}", "}", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/tables/t1_scaling")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "report/figures")
    parser.add_argument("--table", type=Path, default=ROOT / "report/tables/e1_scaling.tex")
    parser.add_argument("--margin-pp", type=float, required=True,
                        help="Exploratory A1 margin in percentage points for E1")
    args = parser.parse_args()
    try:
        runs, comparisons = collect(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp)
            manifest = staged / "comparisons.csv"
            comparisons.to_csv(manifest, index=False)
            subprocess.run([sys.executable, str(ROOT / "scripts/stats.py"), str(manifest),
                            "--margin-pp", str(args.margin_pp), "--out-dir", str(staged),
                            "--bootstrap", "10000"], cwd=ROOT, check=True)
            avg, stats = summarize(runs, staged)
            save_plots(avg, stats, staged)
            table = report_table(avg, stats, staged)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            args.figures_dir.mkdir(parents=True, exist_ok=True)
            args.table.parent.mkdir(parents=True, exist_ok=True)
            for suffix, destination in [("*.csv", args.out_dir), ("*.pdf", args.figures_dir)]:
                for output in staged.glob(suffix):
                    shutil.copyfile(output, destination / output.name)
            args.table.write_text(table, encoding="utf-8")
    except (OSError, EOFError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"E1 analysis: {exc}\n")
    print(f"Wrote E1 and A1 results to {args.out_dir}, {args.figures_dir} and {args.table}")


if __name__ == "__main__":
    main()
