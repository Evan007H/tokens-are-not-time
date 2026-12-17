#!/usr/bin/env python3
"""Build the curated W&B workspace view and the course-staff report.

The project's auto-generated workspace plots every summary metric against the
training step. Our runs log one summary value per metric, so those charts are
empty. This script writes:

  * a saved workspace view with scatter plots of per-question cost, open-loop
    latency and energy, plus the gauge and NVML time series, and
  * a report with one section per team module, each with its own run set.

Runs are coloured by topology in both. Rerun with --view-url / --report-url to
update the existing view and report in place instead of creating new ones.

    python scripts/wandb_dashboard.py --entity <entity> --project <project> [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

PROJECT_TITLE = "HPML Final Project, Team 21: Tokens Are Not Time"
TEAM = ("Xinyan Hu, Haoxiang Guo, Forrest Zhu, Chenrui Yan, Tuo Zhang and Zixuan Lu "
        "(Columbia University, HPML Fall 2026, Team 21)")
TOPOLOGY_COLORS = {          # one fixed colour per topology, used everywhere
    "sc": "#1f77b4",
    "dense_mad": "#d62728",
    "sparse_mad": "#2ca02c",
    "moa": "#9467bd",
}
OTHER_COLOR = "#7f7f7f"
COLOR_KEY = ("Colours: **blue** self-consistency, **red** dense debate, "
             "**green** sparse debate, **purple** Mixture-of-Agents.")

MODULES = [
    ("midterm", "Midterm sweep: tokens versus GPU time",
     "Closed-loop sweep on the A100 of all four topologies under the dispatch, layout, attention "
     "backend and KV precision settings, on GSM8K and MMLU-Pro. These runs feed the cost model. "
     "Compare total tokens per question with GPU seconds per question: configurations with similar "
     "token counts can differ several-fold in GPU time."),
    ("E", "T1: scale and dispatch (E1, E2)",
     "E1 scales the number of debate agents and compares sequential with dependency-aware dispatch. "
     "E2 changes Mixture-of-Agents aggregation: instead of waiting for all six proposers, the "
     "aggregator starts once the first four or five responses arrive."),
    ("C", "T2: layout and prefix cache (C2, C3)",
     "C2 compares the shared prompt layout with two variants that add a revision cue or a "
     "concise-answer request. C3 compares random with ring routing in sparse debate at 32 "
     "concurrent jobs. Compare GPU seconds with uncached prompt tokens per question."),
    ("D", "T3: attention backend, KV cache and the L4",
     "Profiling of the attention backends, BF16 against FP8 KV cache and the 11 GiB KV cap on the "
     "A100, and the same configurations on an NVIDIA L4 for latency and throughput."),
    ("B", "Open-loop goodput and energy",
     "Poisson arrivals at fixed fractions of each configuration's closed-loop capacity, 3 seeds per "
     "point, with 1.2x and 1.4x capacity added for configurations that still met the 60 s SLO at 1.0x. "
     "Tail latency rises with the arrival rate, and energy per question roughly halves between 0.4x "
     "and 1.0x capacity because the idle power floor is shared by more questions."),
]

COST_PANELS = [  # (x, y, title, log_x, log_y)
    ("total_tok_per_q", "gpu_s_per_q", "GPU seconds vs tokens per question", True, True),
    ("uncached_prompt_tok_per_q", "gpu_s_per_q", "GPU seconds vs uncached prompt tokens", True, True),
    ("gpu_s_per_q", "energy_j_per_q", "Energy vs GPU seconds per question", True, True),
    ("total_tok_per_q", "energy_j_per_q", "Energy vs tokens per question", True, True),
]
SERVER_PANELS = [
    ("srv_prefix_hit_rate", "gpu_s_per_q", "GPU seconds vs prefix-cache hit rate", False, True),
    ("kv_usage_max", "gpu_s_per_q", "GPU seconds vs peak KV-cache use", False, True),
    ("gpu_util_mean", "power_mean_w", "Mean power vs GPU utilisation", False, False),
    ("srv_tokens_per_step", "gpu_s_per_q", "GPU seconds vs tokens per engine step", True, True),
]
OPENLOOP_PANELS = [
    ("arrival_rate", "jct_p95_s", "p95 job completion time vs arrival rate (q/s)", True, True),
    ("arrival_rate", "jct_mean_s", "Mean job completion time vs arrival rate (q/s)", True, True),
    ("arrival_rate", "waiting_mean", "Mean queued requests vs arrival rate (q/s)", True, False),
    ("arrival_rate", "energy_j_per_q", "Energy per question vs arrival rate (q/s)", True, True),
]
SYSTEM_PANELS = [
    ("gpu_util_mean", "questions_per_min", "Throughput (questions/min) vs mean GPU utilisation", False, True),
    ("mem_used_max_gb", "gpu_util_mean", "Mean GPU utilisation vs peak GPU memory (GB)", False, False),
    ("total_tok_per_q", "questions_per_min", "Throughput (questions/min) vs tokens per question", True, True),
    ("srv_tokens_per_step", "srv_achieved_tflops", "Achieved TFLOP/s vs tokens per engine step", True, True),
]
CURVES = [  # (x, y, title): per-run curves logged from each record
    ("progress/questions_done", "progress/accuracy", "Running accuracy vs questions completed"),
    ("progress/questions_done", "progress/questions_per_min", "Cumulative throughput (questions/min)"),
    ("throughput/elapsed_s", "throughput/generation_tok_per_s", "Generation tokens/s over time"),
    ("throughput/elapsed_s", "throughput/prompt_tok_per_s", "Prompt tokens/s over time"),
]
BASELINE_COLOR, OPTIMIZED_COLOR = "#7f7f7f", "#ff7f0e"
GAUGES = ["running", "waiting", "kv_usage", "preemptions"]
NVML = ["power_w", "util_gpu", "mem_used_gb", "sm_clock_mhz"]
TABLE_COLUMNS = ["config:suite.value", "config:topology.value", "config:seed.value",
                 "summary:total_tok_per_q", "summary:gpu_s_per_q", "summary:energy_j_per_q",
                 "summary:accuracy"]


def run_colors(api, path: str, cache: str | None) -> dict[str, str]:
    """Map every run id to its topology colour (cached, since listing is slow)."""
    if cache and os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    colors = {}
    for r in api.runs(path, per_page=500):
        colors[r.id] = TOPOLOGY_COLORS.get(r.config.get("topology"), OTHER_COLOR)
    if cache:
        with open(cache, "w") as f:
            json.dump(colors, f)
    return colors


def scatter(wr, spec):
    x, y, title, lx, ly = spec
    return wr.ScatterPlot(title=title, x=(wr.Config(x) if x == "arrival_rate" else wr.SummaryMetric(x)),
                          y=wr.SummaryMetric(y), log_x=lx, log_y=ly)


def build_workspace(ws, wr, entity, project, colors, report_url=None):
    intro = wr.MarkdownPanel(markdown=(
        f"## {PROJECT_TITLE}: run records\n"
        f"**Team:** {TEAM}\n\n"
        "Every run here was uploaded from the run records in the GitHub repository, one W&B run per "
        "record, with fixed ids so reruns update rather than duplicate. Each run logs one summary "
        "value per metric, so compare runs with the scatter plots below rather than step charts.\n\n"
        "* Filter by **group** (one experiment suite) or by tag (`module-B`, `open-loop`, ...). "
        "Tag `baseline` marks runs with no optimization on (sequential dispatch, per-agent layout, "
        "default attention backend, BF16 KV cache); `optimized` runs also carry `opt-T1-dispatch`, "
        "`opt-T2-layout`, `opt-T3-flashinfer` or `opt-T3-fp8-kv`.\n"
        "* There is no training: the per-run curves are running accuracy (the validation counterpart) "
        "and throughput as questions complete.\n"
        "* Key metrics: `gpu_s_per_q` (GPU seconds per question), `total_tok_per_q`, "
        "`energy_j_per_q`, `jct_p95_s` (open-loop tail latency), `accuracy`.\n"
        "* Time series inside a run: `gauges/*` (vLLM scheduler) and `nvml/*` (power, utilisation), "
        "plotted against seconds since the run started.\n"
        "* Each chart shows at most 500 runs. The per-module report has one run set per module, "
        f"each under that limit: {report_url or '(report link)'}\n\n" + COLOR_KEY))
    grid = dict(layout_settings=ws.SectionLayoutSettings(columns=2, rows=2))
    sections = [
        ws.Section(name="Read me", panels=[intro], is_open=True, pinned=True,
                   layout_settings=ws.SectionLayoutSettings(columns=1, rows=2)),
        ws.Section(name="Cost per question", panels=[scatter(wr, s) for s in COST_PANELS], is_open=True, **grid),
        ws.Section(name="Open-loop load (module B)", panels=[scatter(wr, s) for s in OPENLOOP_PANELS],
                   is_open=True, **grid),
        ws.Section(name="System metrics: GPU utilisation, memory, throughput",
                   panels=[scatter(wr, s) for s in SYSTEM_PANELS], is_open=True, **grid),
        ws.Section(name="Per-run curves: accuracy and throughput", panels=[
            wr.LinePlot(title=t, x=x, y=[y], max_runs_to_show=20) for x, y, t in CURVES], is_open=True, **grid),
        ws.Section(name="Server internals", panels=[scatter(wr, s) for s in SERVER_PANELS], **grid),
        ws.Section(name="vLLM scheduler over time", panels=[
            wr.LinePlot(title=g, x="gauges/elapsed_s", y=[f"gauges/{g}"], max_runs_to_show=20) for g in GAUGES], **grid),
        ws.Section(name="GPU power and utilisation over time", panels=[
            wr.LinePlot(title=n, x="nvml/elapsed_s", y=[f"nvml/{n}"], max_runs_to_show=20) for n in NVML], **grid),
    ]
    return ws.Workspace(
        entity=entity, project=project, name="Team 21 project overview", sections=sections,
        settings=ws.WorkspaceSettings(x_axis="Step", max_runs=600),
        runset_settings=ws.RunsetSettings(
            pinned_columns=TABLE_COLUMNS,
            run_settings={rid: ws.RunSettings(color=c) for rid, c in colors.items()}),
        auto_generate_panels=False)


def build_report(wr, entity, project, colors, workspace_url, baseline_ids=frozenset()):
    def runset(module, name):
        return wr.Runset(entity=entity, project=project, name=name,
                         filters=f"Config('module') = '{module}'",
                         pinned_columns=TABLE_COLUMNS,
                         run_settings={rid: wr.RunSettings(color=c) for rid, c in colors.items()})

    blocks = [
        wr.MarkdownBlock(text=(
            "This report collects the runs behind each part of the final report. Each section below "
            "has its own run set, filtered to one team module; the table under each grid lists those "
            "runs with their key metrics, and every chart point is one run. Every run was uploaded "
            "from the run records in the GitHub repository (Evan007H/tokens-are-not-time). "
            f"The full workspace with all runs is here: {workspace_url}\n\n" + COLOR_KEY)),
        wr.TableOfContents(),
    ]
    # One run set coloured by tag: W&B does not apply per-run colours across two run sets in one
    # grid. Open-loop runs (module B) all use optimized settings and are left out to stay under
    # W&B's 500-run limit per chart.
    compare = wr.Runset(entity=entity, project=project, name="Baseline (grey) and optimized (orange)",
                        filters="Config('module') != 'B'",
                        pinned_columns=["run:tags"] + TABLE_COLUMNS,
                        run_settings={rid: wr.RunSettings(color=BASELINE_COLOR if rid in baseline_ids
                                                          else OPTIMIZED_COLOR) for rid in colors})
    blocks += [
        wr.H1(text="Baseline versus optimized"),
        wr.P(text=("Runs tagged baseline (grey) have no optimization on: sequential dispatch, per-agent "
                   "prompt layout, the default attention backend and a BF16 KV cache. Runs tagged "
                   "optimized (orange) have at least one of T1 dependency-aware dispatch, T2 shared "
                   "layout, T3 FlashInfer or T3 FP8 KV cache, named in their opt- tags. Compare runs of "
                   "the same suite and topology: other settings also vary across the project. The "
                   "open-loop runs are left out here because all of them use optimized settings.")),
        wr.PanelGrid(runsets=[compare],
                     panels=[scatter(wr, COST_PANELS[0]), scatter(wr, SYSTEM_PANELS[2]),
                             scatter(wr, COST_PANELS[3]), scatter(wr, SYSTEM_PANELS[0])]),
        wr.H1(text="System metrics and per-run curves"),
        wr.P(text=("GPU utilisation, memory and power are sampled by NVML during every run; throughput is "
                   "questions per minute and server tokens per second. The project is inference only, so "
                   "in place of training curves each run logs its running accuracy as questions complete.")),
        wr.PanelGrid(runsets=[wr.Runset(entity=entity, project=project, name="All runs",
                                        run_settings={rid: wr.RunSettings(color=c) for rid, c in colors.items()})],
                     panels=[scatter(wr, s) for s in SYSTEM_PANELS[:3]]
                     + [wr.LinePlot(title=t, x=x, y=[y], max_runs_to_show=30) for x, y, t in CURVES[:3]]),
    ]
    for module, title, text in MODULES:
        panels = [scatter(wr, COST_PANELS[0]), scatter(wr, COST_PANELS[1])]
        if module == "B":
            panels = [scatter(wr, s) for s in OPENLOOP_PANELS]
        elif module in ("D", "midterm"):
            panels.append(scatter(wr, COST_PANELS[2]))
        blocks += [wr.H1(text=title), wr.P(text=text),
                   wr.PanelGrid(runsets=[runset(module, title)], panels=panels)]
    return wr.Report(entity=entity, project=project,
                     title=f"{PROJECT_TITLE}: experiment records",
                     description=f"Team: {TEAM}.",
                     width="fluid", blocks=blocks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entity", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--view-url", help="update this saved view instead of creating one")
    ap.add_argument("--report-url", help="update this report instead of creating one")
    ap.add_argument("--color-cache", help="JSON file caching run-id -> colour")
    ap.add_argument("--skip-report", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build both objects but do not save")
    a = ap.parse_args()

    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws

    path = f"{a.entity}/{a.project}"
    colors = run_colors(wandb.Api(timeout=120), path, a.color_cache)
    print(f"{len(colors)} runs coloured by topology")

    view = build_workspace(ws, wr, a.entity, a.project, colors, a.report_url)
    if a.view_url:
        old = ws.Workspace.from_url(a.view_url)
        old.sections, old.runset_settings, old.settings = view.sections, view.runset_settings, view.settings
        old.name = view.name
        view = old
    if a.dry_run:
        print("dry run: workspace has", [s.name for s in view.sections])
    else:
        view.save()
        print("workspace:", view.url)

    if a.skip_report:
        return 0
    view_url = a.view_url or (view.url if not a.dry_run else "(workspace url)")
    baseline_ids = {r.id for r in wandb.Api(timeout=120).runs(path, filters={"tags": "baseline"}, per_page=200)}
    print(f"{len(baseline_ids)} baseline runs")
    report = build_report(wr, a.entity, a.project, colors, view_url, baseline_ids)
    if a.report_url:
        old = wr.Report.from_url(a.report_url)
        old.blocks, old.title, old.description = report.blocks, report.title, report.description
        report = old
    if a.dry_run:
        print("dry run: report has", len(report.blocks), "blocks")
    else:
        report.save()
        print("report:", report.url, "(rerun with --report-url to link it from the workspace)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
