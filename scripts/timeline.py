"""Reproduce the E3 report figure and slide replay from one paired Dense MAD job.

Run python scripts/timeline.py from the repository root. Both panels show the
first question in the seed-1 runs, the first seed with both arms on card 3.
Client spans cannot separate queue from prefill. Their individual server totals
are available only as averages over the full workload.
"""
from __future__ import annotations

import argparse
import math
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
RUNS = ROOT / "results/runs/midterm_latency/apc_on"
FIGURES = ROOT / "report/figures"
INK, MUTED, GRID = "#14283e", "#425970", "#dce4eb"
WAIT, DECODE = "#e47824", "#116684"


def load_pair():
    traces = []
    settings = []
    for policy in ("sequential", "dag"):
        run = RUNS / f"gsm8k-dense_mad-N6R3-{policy}-baseline-C1-q50-s1"
        config = load_json(str(run / "config.json"))
        summary = load_json(str(run / "summary.json"))
        jobs = load_jobs(str(run)).sort_values("job_id")
        calls = load_calls(str(run))
        env = config["env"]
        engine = effective_engine(config["engine"], env, run.parent)
        expected = dict(suite="midterm_latency", dataset="gsm8k", topology="dense_mad",
                        dispatch=policy, n_agents=6, rounds=3, layout="baseline", seed=1,
                        concurrency=1, arrival_rate=None, n_questions=50, n_gpus=1)
        if not engine.get("enable_prefix_caching") or any(config[k] != v for k, v in expected.items()):
            raise ValueError(f"Unexpected E3 run settings in {run}")
        if (len(jobs) != 50 or jobs.qid.nunique() != 50 or summary["n_jobs"] != 50
                or summary["n_errors"] or len(calls) != 50 * 18):
            raise ValueError(f"Incomplete workload in {run}")
        job = jobs.iloc[0]
        rows = calls[calls.job_id == job.job_id].sort_values(["round", "agent"])
        keys = [(r, a) for r in range(3) for a in range(6)]
        if (list(zip(rows["round"], rows.agent)) != keys or job.n_calls != len(keys)
                or not rows.qid.eq(job.qid).all() or rows.error.notna().any()
                or rows.completion_tokens.isna().any()
                or rows.completion_tokens.sum() != job.completion_tokens
                or not math.isclose(job.jct, job.t_end - job.t_start, abs_tol=1e-6)):
            raise ValueError(f"Invalid job, token count or agent trace in {run}")
        spans = rows[["t_submit", "t_first", "t_end"]].to_numpy() - job.t_start
        if (not np.isfinite(spans).all() or np.any(np.diff(spans) < 0)
                or spans.min() < 0 or spans.max() > job.jct + 1e-6):
            raise ValueError(f"Invalid call timing in {run}")
        settings.append(({k: v for k, v in config.items() if k not in ("dispatch", "env")},
                         env["hostname"], env["gpu_index"], env["gpu_name"], env["vllm"],
                         engine, list(jobs.qid), job.gold, list(rows.seed)))
        traces.append((job.jct, spans, summary, int(job.completion_tokens)))
    if settings[0] != settings[1]:
        raise ValueError("Expected matching questions, seeds, engine, host and GPU index")
    kv = engine["kv_cache_dtype"]
    if kv == "auto":
        kv = engine["dtype"]
    conditions = (f"{env['gpu_name']}  ·  vLLM {env['vllm']}  ·  {engine['attention_backend']}  ·  "
                  f"{kv.replace('bfloat16', 'BF16')} KV  ·  concurrency 1  ·  one seed (1)")
    return job.qid, conditions, traces


def render(qid, conditions, traces, output):
    plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.85), dpi=180)
    fig.subplots_adjust(left=.065, right=.985, bottom=.315, top=.727, wspace=.18)
    fig.text(.019, .945, f"Dense debate   /   {qid}", weight="bold", fontsize=11)
    fig.text(.019, .891, conditions, color=MUTED, fontsize=7.6)
    fig.legend(handles=[Patch(color=WAIT, label="To first token (queue + prefill + overhead)"),
                        Patch(color=DECODE, label="First token to stream end (decode)")],
               loc="center", bbox_to_anchor=(.5, .193), frameon=False, ncol=2, fontsize=7.5)
    fig.text(.019, .115, "Server time per question, summed across calls and averaged over 50 jobs",
             fontsize=7.7, weight="bold")
    duration = max(trace[0] for trace in traces)
    xmax = math.ceil(duration * 1.04)
    bars, cursors = [], []
    for ax, name, trace in zip(axes, ("Sequential baseline", "T1 dependency-aware"), traces):
        end, spans, summary, tokens = trace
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
        queue_ms = 1000 * summary["srv_queue_s_per_q"]
        prefill_ms = 1000 * summary["srv_prefill_s_per_q"]
        fig.text(ax.get_position().x0, .053, f"Queue  {queue_ms:,.2f} ms     Prefill  {prefill_ms:,.2f} ms",
                 fontsize=7.7, color=MUTED)

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "e3_timeline.pdf", metadata={"CreationDate": None})
    clock = fig.text(.985, .945, "", ha="right", fontsize=9, color="#ba3b33", weight="bold")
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
    qid, conditions, traces = load_pair()
    render(qid, conditions, traces, args.out_dir)
    print(f"{qid}: baseline {traces[0][0]:.3f} s, T1 {traces[1][0]:.3f} s")
    print(f"Wrote e3_timeline.pdf and e3_timeline.gif to {args.out_dir}")
