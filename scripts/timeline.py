"""Reproduce the E3 replay and the matching three-seed E1 comparison.

The replay keeps the original example's question and sampling seed. Every
measurement comes from final_t1_scaling, including the server counters.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from analyze import load_calls, load_jobs
from run_records import load_json
from stats import effective_engine

ROOT = Path(__file__).resolve().parents[1]
SUITE = "final_t1_scaling"
ENGINE = "apc_on_flashinfer_bf16"
RUNS = ROOT / "results/runs" / SUITE / ENGINE
FIGURES = ROOT / "report/figures"
SEEDS = (0, 1, 2)
REPLAY_SEED = 1
REPLAY_QID = "gsm8k-1101"
N_QUESTIONS = 30
INK, MUTED, GRID = "#14283e", "#425970", "#dce4eb"
WAIT, DECODE = "#e47824", "#116684"


@dataclass
class Trace:
    seconds: float
    spans: np.ndarray
    tokens: int


def load_run(run, policy, seed):
    config = load_json(str(run / "config.json"))
    summary = load_json(str(run / "summary.json"))
    jobs = load_jobs(str(run)).sort_values("job_id")
    calls = load_calls(str(run)).sort_values(["job_id", "round", "agent"])
    env = config["env"]
    engine = effective_engine(config["engine"], env, run.parent)
    expected = dict(suite=SUITE, dataset="gsm8k", topology="dense_mad", dispatch=policy,
                    n_agents=6, rounds=3, layout="baseline", seed=seed, subset_seed=0,
                    concurrency=1, arrival_rate=None, n_questions=N_QUESTIONS, n_gpus=1)
    kv = engine["kv_cache_dtype"]
    if kv == "auto":
        kv = engine["dtype"]
    commit = env.get("git", {}).get("commit") or ""
    if (not commit.strip() or env["git"].get("dirty") or "A100" not in env["gpu_name"]
            or engine["tag"] != ENGINE or engine["attention_backend"] != "FLASHINFER"
            or engine["model"] != "Qwen/Qwen3-4B-Instruct-2507" or kv != "bfloat16"
            or not engine.get("enable_prefix_caching")
            or any(config[k] != v for k, v in expected.items())):
        raise ValueError(f"Unexpected E3 run settings in {run}")

    # Check each job before using its duration in a seed mean.
    keys = [(j.job_id, j.qid, r, a) for j in jobs.itertuples()
            for r in range(3) for a in range(6)]
    if (len(jobs) != N_QUESTIONS or jobs.qid.nunique() != N_QUESTIONS
            or jobs.job_id.nunique() != N_QUESTIONS or summary["n_jobs"] != N_QUESTIONS
            or summary["n_errors"] or jobs.n_errors.any() or calls.error.notna().any()
            or not jobs.n_calls.eq(18).all() or summary["n_calls"] != len(keys)
            or list(zip(calls.job_id, calls.qid, calls["round"], calls.agent)) != keys
            or calls.completion_tokens.isna().any() or calls.seed.isna().any()
            or not np.array_equal(calls.groupby("job_id").completion_tokens.sum(), jobs.completion_tokens)
            or not np.isfinite(jobs.jct).all() or not jobs.jct.gt(0).all()
            or not np.allclose(jobs.jct, jobs.t_end - jobs.t_start, rtol=0, atol=1e-6)
            or not np.isclose(jobs.jct.mean(), summary["jct_mean_s"], rtol=0, atol=1e-6)):
        raise ValueError(f"Incomplete or inconsistent job records in {run}")
    metrics = np.array([jobs.jct.mean(), 1000 * summary["srv_queue_s_per_q"],
                        1000 * summary["srv_prefill_s_per_q"]])
    if not np.isfinite(metrics).all() or np.any(metrics < 0):
        raise ValueError(f"Invalid server counters in {run}")
    settings = ({k: v for k, v in config.items() if k not in ("dispatch", "seed", "env")},
                env["hostname"], env["gpu_index"], env["gpu_name"], env["vllm"], commit,
                list(zip(jobs.job_id, jobs.qid, jobs.gold)))
    trace = None
    if seed == REPLAY_SEED:
        job = jobs.iloc[0]
        if job.qid != REPLAY_QID:
            raise ValueError(f"Expected the first question to be {REPLAY_QID} in {run}")
        rows = calls[calls.job_id == job.job_id]
        spans = rows[["t_submit", "t_first", "t_end"]].to_numpy() - job.t_start
        if (not np.isfinite(spans).all() or np.any(np.diff(spans) < 0)
                or spans.min() < 0 or spans.max() > job.jct + 1e-6):
            raise ValueError(f"Invalid call timing in {run}")
        trace = Trace(job.jct, spans, int(job.completion_tokens))
    conditions = (f"{env['gpu_name']}  ·  vLLM {env['vllm']}  ·  {engine['attention_backend']}  ·  "
                  f"BF16 KV  ·  concurrency {config['concurrency']}")
    return trace, metrics, settings, list(calls.seed), conditions


def load_pair(root=RUNS):
    reference = None
    traces, samples = [], []
    for seed in SEEDS:
        pair, call_seeds = [], None
        for policy in ("sequential", "dag"):
            name = f"gsm8k-dense_mad-N6R3-{policy}-baseline-C1-q{N_QUESTIONS}-s{seed}"
            trace, metrics, settings, seeds, conditions = load_run(root / name, policy, seed)
            if reference is None:
                reference = settings
            if settings != reference or (call_seeds is not None and seeds != call_seeds):
                raise ValueError(f"Unpaired questions, call seeds, engine, GPU or revision in {name}")
            call_seeds = seeds
            pair.append(metrics)
            if trace is not None:
                traces.append(trace)
        samples.append(pair)
    return conditions, traces, np.array(samples)


def mean_sd(values):
    return f"{np.mean(values):,.2f} ± {np.std(values, ddof=1):,.2f}"


def speedups(samples):
    # A paired ratio of the two 30-question means for each sampling seed.
    return samples[:, 0, 0] / samples[:, 1, 0]


def render(conditions, traces, samples, output):
    plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 4.5), dpi=180)
    fig.subplots_adjust(left=.065, right=.985, bottom=.40, top=.77, wspace=.18)
    fig.text(.019, .948, f"Dense debate   /   {REPLAY_QID}   /   seed {REPLAY_SEED}",
             weight="bold", fontsize=10.5)
    fig.text(.019, .904, conditions, color=MUTED, fontsize=7.6)
    fig.legend(handles=[Patch(color=WAIT, label="To first token (queue + prefill + overhead)"),
                        Patch(color=DECODE, label="First token to stream end (decode)")],
               loc="center", bbox_to_anchor=(.5, .30), frameon=False, ncol=2, fontsize=7.5)
    fig.text(.019, .222, f"{N_QUESTIONS} GSM8K questions   /   mean ± SD across {len(SEEDS)} seeds",
             fontsize=8, weight="bold")
    fig.text(.985, .222, f"T1 speedup   {mean_sd(speedups(samples))}×", ha="right",
             fontsize=8, color=DECODE, weight="bold")
    fig.text(.019, .16, "Dispatch", color=MUTED, fontsize=7.6)
    columns = (.44, .69, .985)
    for x, label in zip(columns, ("Job time (s)", "Queue (ms/job)", "Prefill (ms/job)")):
        fig.text(x, .16, label, ha="right", color=MUTED, fontsize=7.6)
    for i, (name, y) in enumerate((("Sequential", .10), ("T1", .04))):
        fig.text(.019, y, name, weight="bold", fontsize=7.8)
        for j, x in enumerate(columns):
            fig.text(x, y, mean_sd(samples[:, i, j]), ha="right", fontsize=7.8)
    duration = max(t.seconds for t in traces)
    xmax = int(np.ceil(duration * 1.04))
    bars, cursors = [], []
    for ax, name, trace in zip(axes, ("Sequential baseline", "T1 dependency-aware"), traces):
        end, spans, tokens = trace.seconds, trace.spans, trace.tokens
        ax.set_title(name, loc="left", fontsize=9.2, pad=19, weight="bold")
        ax.set_title(f"{end:.2f} s", loc="right", fontsize=9.2, pad=19, color=DECODE, weight="bold")
        ax.text(0, 1.035, f"{tokens:,} output tokens across {len(spans)} calls",
                transform=ax.transAxes, fontsize=7.6, color=MUTED)
        ax.set(xlim=(0, xmax), ylim=(5.6, -1.22), xticks=range(0, xmax + 1, 5))
        ax.set_yticks(range(6), [f"A{i+1}" for i in range(6)])
        ax.tick_params(length=0, labelsize=7.5)
        ax.set_xlabel("Elapsed time (s)", fontsize=7.5, labelpad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.spines[:].set_visible(False)
        for agent in range(6):
            ax.axhline(agent, color="#eff3f6", lw=8, zorder=0)
        for r, layer in enumerate(spans.reshape(3, 6, 3)):
            left, right = min(layer[:, 0]), max(layer[:, 2])
            ax.text((left + right) / 2, -.85, f"R{r+1}", ha="center", va="center", fontsize=6.6)
            for agent, (submit, first, finish) in enumerate(layer):
                for start, stop, color in ((submit, first, WAIT), (first, finish, DECODE)):
                    bar, = ax.barh(agent, stop - start, left=start, height=.55,
                                   linewidth=0, color=color)
                    bars.append((bar, start, stop))
        ax.axvline(end, color=INK, lw=.75, ls=(0, (2, 2)))
        cursors.append((ax.axvline(0, color="#ba3b33", lw=1, visible=False), end))

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "e3_timeline.pdf", metadata={"CreationDate": None})
    clock = fig.text(.985, .948, "", ha="right", fontsize=9, color="#ba3b33", weight="bold")
    frames = []
    # Both panels advance on the same clock. Freeze each cursor when its job finishes.
    for t in np.linspace(0, duration, 101):
        clock.set_text(f"Replay    {t:05.2f} s")
        for bar, start, stop in bars:
            bar.set_width(max(0, min(t, stop) - start))
        for line, end in cursors:
            line.set_visible(t < end)
            line.set_xdata([t, t])
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
        frames.append(image.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    frames[0].save(output / "e3_timeline.gif", save_all=True, append_images=frames[1:],
                   duration=[100] * (len(frames) - 1) + [2300], loop=0)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    conditions, traces, samples = load_pair()
    render(conditions, traces, samples, args.out_dir)
    print(f"{REPLAY_QID}: baseline {traces[0].seconds:.3f} s, T1 {traces[1].seconds:.3f} s")
    print(f"Paired speedup, mean and sample SD over {len(SEEDS)} seeds: {mean_sd(speedups(samples))}x")
    print(f"Wrote e3_timeline.pdf and e3_timeline.gif to {args.out_dir}")
