#!/usr/bin/env python
"""Module B figures and tables for the final report, built from the run records.

Outputs (each one is the source of one report element; the report shows a
placeholder until the file exists):

* Table B1  report/tables/b1_openloop_design.tex   open-loop design: mu, offered rates,
            questions per rate, seeds, per configuration (suite files + closed-loop runs)
* Fig. B2   report/figures/b2_slo_attainment.pdf   SLO attainment vs lambda/mu, full KV | 11 GiB
* Table B2  report/tables/b2_ranking.tex           tokens, GPU time, lambda*, goodput, energy, ranks
* Fig. B3a  report/figures/b3a_energy_vs_tokens.pdf  closed-loop J/question vs tokens/question
* Fig. B3b  report/figures/b3b_energy_vs_load.pdf    open-loop J/question vs lambda/mu, static floor shaded
* CSVs      results/tables/b_*.csv                 the numbers behind each element

Elements whose data does not exist yet (no open-loop runs) are skipped with a
note. Optionally logs every table and figure to W&B as one "analysis" run, so
each checkpoint (S0, S1, S2) keeps a timestamped version of the results.

Needs the analysis environment (matplotlib, PyYAML; wandb only for --wandb):

    python scripts/b_figures.py                          # everything that has data
    python scripts/b_figures.py --stage S1 --wandb       # also log an analysis run to W&B
    python scripts/b_figures.py --self-test              # synthetic records, asserts
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy as en  # noqa: E402
import goodput as gp  # noqa: E402
from run_records import (REPO, RUNS, TOPO_LABEL, find_runs, kendall_tau_b, mean_sd, opt_label, pm,  # noqa: E402
                         write_csv)

SUITE_FILES = {  # suite file -> planned seeds
    "final_openloop.yaml": 3, "final_openloop_kv11g.yaml": 3, "final_openloop_ext.yaml": 3,
    "final_openloop_ext_kv11g.yaml": 3, "final_openloop_baseline.yaml": 1}
OPEN_SUITE = "final_openloop"
MU_SUITES = ["midterm_fp8kv", "midterm_throughput"]
SLO = "60"
TIGHT_SLO = "30"
# Categorical slots 1-4 of the validated default palette (light mode), fixed per topology.
TOPO_COLOR = {"sc": "#257de0", "dense_mad": "#f47230", "sparse_mad": "#00b894", "moa": "#f2a600"}
OPT_STYLE = {"T1": ("o", "-"), "T1+T2": ("s", "-"), "baseline": ("^", "--")}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
ENGINE_TEXT = {"apc_on_flashinfer_bf16": ("FlashInfer", "full"),
               "apc_on_flashinfer_bf16_kv11g": ("FlashInfer", "11 GiB"),
               "apc_on": ("FA2", "full")}


def ckey(engine, topology, dispatch, layout, n_agents=6, rounds=3, dataset="gsm8k"):
    """Configuration key shared by open-loop and closed-loop runs (no suite, no load)."""
    return (engine, dataset, topology, n_agents, rounds, dispatch, layout)


def key_of(r: dict):
    return ckey(r["engine"], r["topology"], r["dispatch"], r["layout"], r["n_agents"], r["rounds"], r["dataset"])


def label_of(k) -> str:
    eng, _, topo, n, rr, disp, lay = k
    lab = f"{TOPO_LABEL.get(topo, topo)} {opt_label(disp, lay)}"
    if ENGINE_TEXT.get(eng, ("", "full"))[1] != "full":
        lab += f", {ENGINE_TEXT[eng][1]}"
    return lab


def style(k):
    _, _, topo, _, _, disp, lay = k
    marker, ls = OPT_STYLE.get(opt_label(disp, lay), ("D", ":"))
    return TOPO_COLOR.get(topo, INK2), marker, ls


def kv_panel(k) -> int:
    return 1 if ENGINE_TEXT.get(k[0], ("", "full"))[1] != "full" else 0


# ------------------------------------------------------------------ inputs
def suite_design(cfg_dir: str) -> dict:
    """Open-loop design from the suite files: key -> {rates, n_questions, planned_seeds}."""
    out = {}
    for fname, seeds in SUITE_FILES.items():
        p = os.path.join(cfg_dir, fname)
        if not os.path.exists(p):
            continue
        y = yaml.safe_load(open(p))
        dflt = y.get("defaults", {})
        for eng in y["engines"]:
            for w in y["workloads"]:
                w = {**dflt, **w}
                k = ckey(eng["tag"], w["topology"], w.get("dispatch", "dag"), w.get("layout", "baseline"),
                         w.get("n_agents", 6), w.get("rounds", 3), w.get("dataset", "gsm8k"))
                d = out.setdefault(k, {"rates": {}, "planned_seeds": seeds, "files": set()})
                d["rates"][float(w["arrival_rate"])] = int(w["n_questions"])
                d["files"].add(fname)
    return out


def closed_loop(root: str) -> dict:
    """key -> closed-loop stats at 32 jobs (pooled over the midpoint suites)."""
    rows = [r for r in (en.run_row(d) for d in find_runs(root, suites=MU_SUITES)) if r]
    acc = defaultdict(list)
    for r in rows:
        if r["concurrency"] == 32 and not r["arrival_rate"]:
            acc[key_of(r)].append(r)
    out = {}
    for k, rs in acc.items():
        c = {"n_seeds": len(rs)}
        for m in ("gpu_s_per_q", "energy_j_per_q", "energy_j_per_tok", "total_tok_per_q", "power_mean_w"):
            c[m], c[m + "_sd"], _ = mean_sd([r[m] for r in rs])
        c["mu"] = 1.0 / c["gpu_s_per_q"]
        out[k] = c
    return out


def open_loop(root: str):
    """goodput analysis of the open-loop suite (None if no runs) and per-run energy rows."""
    if not find_runs(root, suites=[OPEN_SUITE]):
        return None, []
    res = gp.analyze(root, [OPEN_SUITE], [SLO, "30", "120", "3x"], "midterm_latency", "apc_on", MU_SUITES, 32)
    erows = [r for r in (en.run_row(d) for d in find_runs(root, suites=[OPEN_SUITE])) if r]
    return res, erows


# ------------------------------------------------------------------ Table B1
def table_b1(design: dict, closed: dict, res, path: str, csv_path: str) -> list[dict]:
    seeds_done = defaultdict(set)
    for r in (res or {}).get("runs", []):
        seeds_done[key_of(r)].add(r["seed"])
    rows = []
    for k, d in design.items():
        c = closed.get(k, {})
        rates = sorted(d["rates"])
        rows.append({"config": label_of(k), "engine": k[0], "topology": k[2], "dispatch": k[5], "layout": k[6],
                     "mu": c.get("mu", math.nan), "mu_seeds": c.get("n_seeds", 0),
                     "rates": " ".join(f"{x:g}" for x in rates),
                     "rate_lo": rates[0], "rate_hi": rates[-1], "n_rates": len(rates),
                     "questions": "/".join(str(n) for n in sorted(set(d["rates"].values()))),
                     "seeds_planned": d["planned_seeds"], "seeds_done": len(seeds_done.get(k, ())),
                     "optional": "final_openloop_baseline.yaml" in d["files"]})
    order = {"sc": 0, "dense_mad": 1, "sparse_mad": 2, "moa": 3}
    rows.sort(key=lambda r: (r["optional"], r["engine"].endswith("kv11g"), order.get(r["topology"], 9),
                             r["layout"]))
    write_csv(csv_path, rows)
    any_done = any(r["seeds_done"] for r in rows)
    if any_done:  # once runs exist, list only configurations that were run
        rows = [r for r in rows if r["seeds_done"]]
    extended = any(r["rate_hi"] > 1.05 * r["mu"] for r in rows if r["mu"] == r["mu"])
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Open-loop design. Each configuration is offered five Poisson arrival rates, "
             r"0.4, 0.55, 0.7, 0.85 and 1.0 times its closed-loop throughput $\mu$ (32 jobs in flight, "
             r"mean of three seeds), with 100 questions at the lowest rate and 200 at the others "
             r"(GSM8K, six agents, three rounds, A100-80GB, BF16). "
             + (r"Configurations that still met the 60~s SLO at $\mu$ were also offered 1.2 and 1.4 $\mu$ "
                r"(200 questions). " if extended else "")
             + ("Seeds: completed runs." if any_done else "Seeds: planned.") + r"}",
             r"\label{tab:b-design}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"Configuration & KV cache & $\mu$ (q/s) & Rates (q/s) & Seeds \\", r"\midrule"]
    prev_opt = False
    for r in rows:
        if r["optional"] and not prev_opt:
            lines.append(r"\midrule")
        prev_opt = r["optional"]
        name = r["config"].split(",")[0]
        seeds = r["seeds_done"] if any_done else r["seeds_planned"]
        lines.append(f"{name} & {ENGINE_TEXT.get(r['engine'], ('', 'full'))[1]} & {r['mu']:.3g} & "
                     f"{r['rate_lo']:.3f}--{r['rate_hi']:.3f} & {seeds}"
                     + (r"$^\dagger$" if r["optional"] else "") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\\[2pt]{\footnotesize $^\dagger$ Unoptimized baselines (sequential dispatch, FlashAttention~2), run only if GPU time allows.}"
              if any(r["optional"] for r in rows) else "", r"\end{table}"]
    _write(path, "\n".join(lines) + "\n")
    return rows


# ------------------------------------------------------------------ Fig. B2
def fig_b2(res, closed: dict, path: str, csv_path: str, slos=(SLO, TIGHT_SLO)) -> list[dict]:
    """Rows: the pre-set 60 s SLO and the tighter 30 s sensitivity SLO. Columns: full KV | 11 GiB."""
    pts = defaultdict(list)
    for r in res["by_rate"]:
        if r["slo_spec"] not in slos or not r["arrival_rate"]:
            continue
        k = key_of(r)
        mu = closed.get(k, {}).get("mu")
        if not mu:
            continue
        pts[(r["slo_spec"], k)].append({"slo": r["slo_spec"], "config": label_of(k), "load": r["arrival_rate"] / mu,
                                        "attainment": r["attainment"], "attainment_sd": r["attainment_sd"],
                                        "n_seeds": r["n_seeds"], "arrival_rate": r["arrival_rate"]})
    stars = {(r["slo_spec"], key_of(r)): r for r in res["max_rate"] if r["slo_spec"] in slos}
    fig, axes = plt.subplots(len(slos), 2, figsize=(7.0, 2.3 * len(slos)), sharey=True, sharex=True, squeeze=False)
    titles = ["Full KV cache", "KV cache capped at 11 GiB"]
    for i, slo in enumerate(slos):
        for p in range(2):
            ax = axes[i][p]
            _axes(ax)
            ax.set_title(f"{titles[p]}, {slo} s SLO" + (" (pre-set)" if slo == SLO else " (sensitivity)"),
                         fontsize=8.5, color=INK, loc="left")
            ax.axhline(0.9, color=INK2, lw=0.8, ls=(0, (4, 3)))
            for (sl, k), ps in sorted(pts.items(), key=lambda kv: label_of(kv[0][1])):
                if sl != slo or kv_panel(k) != p:
                    continue
                ps.sort(key=lambda q: q["load"])
                col, mk, ls = style(k)
                x = [q["load"] for q in ps]
                y = [q["attainment"] for q in ps]
                sd = [0 if q["attainment_sd"] != q["attainment_sd"] else q["attainment_sd"] for q in ps]
                ax.fill_between(x, [a - s for a, s in zip(y, sd)], [min(1.0, a + s) for a, s in zip(y, sd)],
                                color=col, alpha=0.15, lw=0)
                ax.plot(x, y, color=col, lw=1.6, ls=ls, marker=mk, ms=4, mec="white", mew=0.6,
                        label=label_of(k).split(",")[0])
                s = stars.get((slo, k))
                mu = closed.get(k, {}).get("mu")
                if s and mu and s["lambda_star_interp"] > 0 and not s["censored"]:
                    ax.plot([s["lambda_star_interp"] / mu], [0.9], marker="v", ms=7, color=col, mec=INK, mew=0.6)
            if i == len(slos) - 1:
                ax.set_xlabel(r"Offered load $\lambda/\mu$", fontsize=8)
            if i == 0:
                ax.legend(fontsize=6.5, frameon=False, loc="lower left")
        axes[i][0].set_ylabel(f"Jobs within {slo} s", fontsize=8)
    axes[0][0].set_ylim(0.5, 1.02)
    seeds = sorted({q["n_seeds"] for ps in pts.values() for q in ps})
    fig.text(0.995, 0.005, f"seeds per point: {'/'.join(map(str, seeds))}; band = ±1 SD; ▼ = λ* (no marker: "
             "still ≥ 90% at the highest rate)", ha="right", va="bottom", fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _save(fig, path)
    rows = [q for ps in pts.values() for q in ps]
    write_csv(csv_path, rows)
    return rows


# ------------------------------------------------------------------ Table B2
def table_b2(res, closed: dict, path: str, csv_path: str) -> list[dict]:
    rows = []
    for r in res["max_rate"]:
        if r["slo_spec"] != SLO:
            continue
        k = key_of(r)
        c = closed.get(k, {})
        rows.append({"config": label_of(k), "engine": k[0], "n_seeds": r["n_seeds"],
                     "tokens_per_q": c.get("total_tok_per_q", r["total_tok_per_q"]),
                     "gpu_s_per_q": c.get("gpu_s_per_q", math.nan), "gpu_s_per_q_sd": c.get("gpu_s_per_q_sd", math.nan),
                     "closed_seeds": c.get("n_seeds", 0),
                     "lambda_star": r["lambda_star_interp"], "lambda_star_sd": r["lambda_star_interp_sd"],
                     "lambda_star_over_mu": r["lambda_star_over_mu"], "censored": r["censored"],
                     "goodput_max": r["goodput_max"], "goodput_max_sd": r["goodput_max_sd"],
                     "energy_j_per_q": c.get("energy_j_per_q", math.nan),
                     "energy_j_per_q_sd": c.get("energy_j_per_q_sd", math.nan)})
    if not rows:
        return rows
    tight = {key_of(r): r for r in res["max_rate"] if r["slo_spec"] == TIGHT_SLO}
    eng_of = {label_of(key_of(r)) + r["engine"]: key_of(r) for r in res["max_rate"] if r["slo_spec"] == SLO}
    for r in rows:
        t = tight.get(eng_of.get(r["config"] + r["engine"]), {})
        r["lambda_star_30"] = t.get("lambda_star_interp", math.nan)
        r["lambda_star_30_over_mu"] = t.get("lambda_star_over_mu", math.nan)
        r["censored_30"] = t.get("censored", "")
    from run_records import ranks
    for name, col, desc in (("rank_tokens", "tokens_per_q", False), ("rank_gpu_s", "gpu_s_per_q", False),
                            ("rank_lambda_star", "lambda_star", True), ("rank_lambda_star_30", "lambda_star_30", True)):
        for r, v in zip(rows, ranks([r[col] for r in rows], descending=desc)):
            r[name] = v
    rows.sort(key=lambda r: r["rank_lambda_star"])
    lam = [r["lambda_star"] for r in rows]
    tau_tok = kendall_tau_b(lam, [-r["tokens_per_q"] for r in rows])
    tau_gpu = kendall_tau_b(lam, [-r["gpu_s_per_q"] for r in rows])
    lam30 = [r["lambda_star_30"] for r in rows]
    tau_tok30 = kendall_tau_b(lam30, [-r["tokens_per_q"] for r in rows])
    tau_gpu30 = kendall_tau_b(lam30, [-r["gpu_s_per_q"] for r in rows])
    write_csv(csv_path, rows + [{"config": "tau_b(lambda*, fewer tokens)", "lambda_star": tau_tok},
                                {"config": "tau_b(lambda*, less GPU time)", "lambda_star": tau_gpu},
                                {"config": "tau_b(lambda*30, fewer tokens)", "lambda_star": tau_tok30},
                                {"config": "tau_b(lambda*30, less GPU time)", "lambda_star": tau_gpu30}])
    ns = sorted({r["n_seeds"] for r in rows})
    cens = any(r["censored"] for r in rows)
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Rankings by tokens, by GPU time and by sustainable load. Tokens, full-run GPU time and energy per "
             r"question: closed loop, 32 jobs in flight, 300 questions, three seeds. $\lambda^*$: highest Poisson "
             r"arrival rate with at least 90\% of jobs within the 60~s SLO (interpolated); peak goodput: correct "
             r"answers within the SLO per second; open loop, "
             + f"{'/'.join(map(str, ns))} seed{'s' if ns != [1] else ''}"
             + r". Mean $\pm$ SD over seeds; ranks: 1 = best. Kendall $\tau_b$ between the $\lambda^*$ ranking and "
             + f"the token ranking: {tau_tok:.2f} (60~s) and {tau_tok30:.2f} (30~s); and the GPU-time ranking: "
             + f"{tau_gpu:.2f} (60~s) and {tau_gpu30:.2f} (30~s)"
             + (r". $^\ddagger$ Still met the SLO at the highest tested rate in at least one seed, so the mean is a lower bound." if cens else ".")
             + r" A100-80GB, vLLM, BF16 weights and KV cache, GSM8K, six agents, three rounds.}",
             r"\label{tab:b-ranking}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{llrrrrrrrcccc}", r"\toprule",
             r" & & Tokens & GPU-s & $\lambda^*$, 60~s & & Peak goodput & Energy & $\lambda^*$, 30~s & "
             r"\multicolumn{4}{c}{Rank by} \\",
             r"Configuration & KV & /q & /q & (q/s) & $\lambda^*/\mu$ & (q/s) & (J/q) & $/\mu$ & tokens & GPU "
             r"& $\lambda^*_{60}$ & $\lambda^*_{30}$ \\", r"\midrule"]
    for r in rows:
        star = pm(r["lambda_star"], r["lambda_star_sd"], r["n_seeds"]) + (r"$^\ddagger$" if r["censored"] else "")
        lines.append(" & ".join([
            r["config"].split(",")[0], ENGINE_TEXT.get(r["engine"], ("", "full"))[1],
            f"{r['tokens_per_q'] / 1000:.1f}k", pm(r["gpu_s_per_q"], r["gpu_s_per_q_sd"], r["closed_seeds"]),
            star, f"{r['lambda_star_over_mu']:.2f}", pm(r["goodput_max"], r["goodput_max_sd"], r["n_seeds"]),
            pm(r["energy_j_per_q"], r["energy_j_per_q_sd"], r["closed_seeds"]),
            f"{r['lambda_star_30_over_mu']:.2f}" + (r"$^\ddagger$" if r["censored_30"] else ""),
            f"{r['rank_tokens']:g}", f"{r['rank_gpu_s']:g}", f"{r['rank_lambda_star']:g}",
            f"{r['rank_lambda_star_30']:g}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    _write(path, "\n".join(lines).replace("±", r"$\pm$") + "\n")
    return rows


# ------------------------------------------------------------------ Fig. B3
def fig_b3a(design: dict, closed: dict, path: str, csv_path: str) -> list[dict]:
    rows = []
    for k in design:
        c = closed.get(k)
        if c:
            rows.append({"key": k, "config": label_of(k), **c})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    _axes(ax)
    xmax = max(r["total_tok_per_q"] for r in rows) / 1000 * 1.32
    ymax = max(r["energy_j_per_q"] for r in rows) * 1.12
    jpt = sorted(r["energy_j_per_tok"] for r in rows)
    for v in (jpt[0], jpt[-1]):  # iso-energy-per-token guides: the range spans no single line
        ax.plot([0, xmax], [0, v * xmax * 1000], color=GRID, lw=1.0, zorder=0)
        if v * xmax * 1000 < 0.97 * ymax:
            ax.text(0.99 * xmax, v * 0.99 * xmax * 1000, f"{v * 1000:.0f} mJ/token", fontsize=6, color=INK2,
                    ha="right", va="top")
        else:
            ax.text(0.97 * ymax / (v * 1000), 0.97 * ymax, f" {v * 1000:.0f} mJ/token", fontsize=6, color=INK2,
                    ha="left", va="center")
    for r in rows:
        col, mk, _ = style(r["key"])
        x, y = r["total_tok_per_q"] / 1000, r["energy_j_per_q"]
        hollow = kv_panel(r["key"]) == 1
        ax.errorbar(x, y, yerr=r["energy_j_per_q_sd"], fmt=mk, color=col, ms=6, elinewidth=1, capsize=0,
                    mec=col if hollow else "white", mew=1.3 if hollow else 0.8, mfc="white" if hollow else col)
        left = r["key"][2] in ("dense_mad", "sparse_mad")  # debate labels left, the rest right
        lifted = hollow and r["key"][2] == "dense_mad"
        ax.annotate(r["config"].replace("Dense MAD", "Dense").replace("Sparse MAD", "Sparse"), (x, y),
                    xytext=(8 if lifted else (-5 if left else 5), 8 if lifted else 0), textcoords="offset points", fontsize=5.8, color=INK,
                    ha="right" if left else "left", va="center")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Tokens per question (thousands)", fontsize=8)
    ax.set_ylabel("Energy per question (J)", fontsize=8)
    ax.text(0.99, 0.02, "(a) closed loop, 32 jobs\nopen marker = 11 GiB KV cache", transform=ax.transAxes,
            fontsize=6.2, color=INK2, va="bottom", ha="right")
    fig.tight_layout()
    _save(fig, path)
    write_csv(csv_path, [{k: v for k, v in r.items() if k != "key"} for r in rows])
    return rows


def fig_b3b(erows: list[dict], closed: dict, path: str, csv_path: str) -> list[dict]:
    acc = defaultdict(list)
    for r in erows:
        if r["arrival_rate"]:
            acc[(key_of(r), r["arrival_rate"])].append(r)
    rows = []
    for (k, rate), rs in acc.items():
        mu = closed.get(k, {}).get("mu")
        if not mu:
            continue
        e, esd, n = mean_sd([r["energy_j_per_q"] for r in rs])
        a, asd, _ = mean_sd([r["energy_above_idle_j_per_q"] for r in rs])
        rows.append({"key": k, "config": label_of(k), "arrival_rate": rate, "load": rate / mu, "n_seeds": n,
                     "energy_j_per_q": e, "energy_j_per_q_sd": esd, "above_floor_j_per_q": a,
                     "above_floor_j_per_q_sd": asd, "static_share": 1 - a / e if e and a == a else math.nan})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for p, ax in enumerate(axes):
        _axes(ax)
        ax.set_title(["Full KV cache", "KV cache capped at 11 GiB"][p], fontsize=8.5, color=INK, loc="left")
        for k in sorted({r["key"] for r in rows}, key=label_of):
            if kv_panel(k) != p:
                continue
            rs = sorted((r for r in rows if r["key"] == k), key=lambda r: r["load"])
            col, mk, ls = style(k)
            x = [r["load"] for r in rs]
            y = [r["energy_j_per_q"] for r in rs]
            yb = [r["above_floor_j_per_q"] for r in rs]
            if all(v == v for v in yb):
                ax.fill_between(x, yb, y, color=col, alpha=0.18, lw=0)
            ax.plot(x, y, color=col, lw=1.6, ls=ls, marker=mk, ms=4, mec="white", mew=0.6,
                    label=label_of(k).split(",")[0])
        ax.set_yscale("log")
        ax.set_xlabel(r"Offered load $\lambda/\mu$", fontsize=8)
        ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.13), ncol=3, columnspacing=.9)
    axes[0].set_ylabel("Energy per question (J)", fontsize=8)
    fig.text(0.995, 0.01, "(b) open loop; shaded = static power × run time", ha="right", va="bottom",
             fontsize=6, color=INK2)
    fig.tight_layout()
    _save(fig, path)
    write_csv(csv_path, [{k: v for k, v in r.items() if k != "key"} for r in rows])
    return rows


# ------------------------------------------------------------------ helpers
def _axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=7, width=0.6)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


from wandb_from_records import private_settings  # noqa: E402


def log_wandb(outputs: dict, stage: str, project: str, entity, mode=None, wdir=None) -> str:
    """One W&B run of job type 'analysis' with every table (as wandb.Table) and figure (as image)."""
    import wandb
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    run = wandb.init(project=project, entity=entity, group="final_openloop_analysis", job_type="analysis",
                     name=f"B-analysis-{stage}-{stamp}", config={"stage": stage, "slo_s": float(SLO), "module": "B"},
                     tags=["module-B", "analysis"], mode=mode, dir=wdir, reinit=True,
                     **private_settings(wandb))
    for name, (kind, obj) in outputs.items():
        if kind == "table" and obj:
            cols = sorted({c for r in obj for c in r if c != "key"}, key=lambda c: list(obj[0]).index(c)
                          if c in obj[0] else 999)
            run.log({name: wandb.Table(columns=cols, data=[[_plain(r.get(c)) for c in cols] for r in obj])})
        elif kind == "figure" and os.path.exists(obj):
            run.log({name: wandb.Image(os.path.splitext(obj)[0] + ".png")})
    art = wandb.Artifact(f"b-analysis-{stage}", type="analysis")
    for kind, obj in outputs.values():
        if kind == "file" and os.path.exists(obj):
            art.add_file(obj)
    run.log_artifact(art)
    url = getattr(run, "url", None) or "(offline)"
    run.finish()
    return url


def _plain(v):
    if isinstance(v, float) and math.isnan(v):
        return None
    return v if isinstance(v, (int, float, str, bool)) or v is None else str(v)


# ------------------------------------------------------------------ driver
def build(root: str, cfg_dir: str, fig_dir: str, tab_dir: str, csv_dir: str) -> dict:
    design = suite_design(cfg_dir)
    closed = closed_loop(root)
    res, erows = open_loop(root)
    out = {}
    p = lambda d, f: os.path.join(d, f)  # noqa: E731
    out["table_b1"] = ("table", table_b1(design, closed, res, p(tab_dir, "b1_openloop_design.tex"),
                                         p(csv_dir, "b_table_b1.csv")))
    out["file_b1"] = ("file", p(tab_dir, "b1_openloop_design.tex"))
    out["fig_b3a_data"] = ("table", fig_b3a(design, closed, p(fig_dir, "b3a_energy_vs_tokens.pdf"),
                                            p(csv_dir, "b_fig_b3a.csv")))
    out["fig_b3a"] = ("figure", p(fig_dir, "b3a_energy_vs_tokens.pdf"))
    if res is None:
        print("no open-loop runs yet: Fig. B2, Table B2 and Fig. B3(b) skipped (placeholders stay)")
        return out
    out["fig_b2_data"] = ("table", fig_b2(res, closed, p(fig_dir, "b2_slo_attainment.pdf"),
                                          p(csv_dir, "b_fig_b2.csv")))
    out["fig_b2"] = ("figure", p(fig_dir, "b2_slo_attainment.pdf"))
    out["table_b2"] = ("table", table_b2(res, closed, p(tab_dir, "b2_ranking.tex"), p(csv_dir, "b_table_b2.csv")))
    out["file_b2"] = ("file", p(tab_dir, "b2_ranking.tex"))
    out["goodput_by_rate"] = ("table", res["by_rate"])
    out["goodput_max_rate"] = ("table", res["max_rate"])
    out["goodput_rank"] = ("table", res["rank"])
    if erows:
        out["fig_b3b_data"] = ("table", fig_b3b(erows, closed, p(fig_dir, "b3b_energy_vs_load.pdf"),
                                                p(csv_dir, "b_fig_b3b.csv")))
        out["fig_b3b"] = ("figure", p(fig_dir, "b3b_energy_vs_load.pdf"))
    return out


# ------------------------------------------------------------------ self-test
def _fake(root, suite, engine, topo, rate, seed, n, jct_fn, tokens, gpu_s, power, concurrency=None):
    gp._fake_run(root, suite, engine, topo, rate, seed, n, jct_fn, lambda k: k % 5 != 0, tokens, concurrency)
    wl = f"gsm8k-{topo}-N6R3-dag-baseline-{'rate%g' % rate if rate else 'C%d' % concurrency}-q{n}-s{seed}"
    d = os.path.join(root, suite, engine, wl)
    jobs = gp.load_jobs(d)
    t0, t1 = min(j["t_start"] for j in jobs), max(j["t_end"] for j in jobs)
    busy = gpu_s * n if concurrency else min(gpu_s * n, t1 - t0)
    energy = 95.0 * (t1 - t0) + (power - 95.0) * busy
    s = json.load(open(os.path.join(d, "summary.json")))
    s.update({"n_jobs": n, "energy_j": energy, "energy_j_per_q": energy / n, "gpu_s_per_q": gpu_s,
              "completion_tok_per_q": tokens / 8, "power_mean_w": energy / (t1 - t0)})
    json.dump(s, open(os.path.join(d, "summary.json"), "w"))
    with gzip.open(os.path.join(d, "nvml.csv.gz"), "wt") as f:
        f.write("t,power_w,util_gpu,util_mem,mem_used_gb,energy_j,sm_clock_mhz\n")
        t = t0 - 0.2
        while t <= t1 + 1.2:
            f.write(f"{t},{95.0 if t > t1 else power},50,10,70,0,1400\n")
            t += 0.05


def self_test(with_wandb: bool = True) -> None:
    tmp = tempfile.mkdtemp(prefix="b_figures_selftest_")
    try:
        root, cfg = os.path.join(tmp, "runs"), os.path.join(tmp, "configs")
        os.makedirs(cfg)
        # three configurations: SC (full), dense (full), sparse (11 GiB); mu = 1/gpu_s
        spec = [("apc_on_flashinfer_bf16", "sc", 0.25, 2600, 380), ("apc_on_flashinfer_bf16", "dense_mad", 2.5, 43600, 385),
                ("apc_on_flashinfer_bf16_kv11g", "sparse_mad", 2.0, 26300, 365)]
        mult = [0.4, 0.55, 0.7, 0.85, 1.0]
        suites = {"apc_on_flashinfer_bf16": "final_openloop.yaml", "apc_on_flashinfer_bf16_kv11g":
                  "final_openloop_kv11g.yaml"}
        for eng, fname in suites.items():
            wls = [{"topology": t, "dispatch": "dag", "arrival_rate": round(m / g, 4), "n_questions": 40}
                   for e, t, g, _, _ in spec if e == eng for m in mult]
            yaml.safe_dump({"suite": OPEN_SUITE, "defaults": {"dataset": "gsm8k", "n_agents": 6, "rounds": 3},
                            "engines": [{"tag": eng}], "workloads": wls}, open(os.path.join(cfg, fname), "w"))
        for eng, topo, g, tok, pw in spec:
            for seed in range(3):
                _fake(root, "midterm_fp8kv", eng, topo, None, seed, 20, lambda k: 5.0, tok, g * (1 + 0.01 * seed),
                      pw, concurrency=32)
                for m in mult:
                    # SC never misses; dense misses from 0.7 mu; sparse from 0.85 mu
                    lim = {"sc": 9, "dense_mad": 0.7, "sparse_mad": 0.85}[topo]
                    _fake(root, OPEN_SUITE, eng, topo, round(m / g, 4), seed, 40,
                          lambda k, m=m, lim=lim: 10.0 if m < lim or k % 3 else 90.0, tok, g, pw)
        fig, tab, csvd = (os.path.join(tmp, x) for x in ("fig", "tab", "csv"))
        out = build(root, cfg, fig, tab, csvd)
        for f in ("b2_slo_attainment.pdf", "b3a_energy_vs_tokens.pdf", "b3b_energy_vs_load.pdf",
                  "b2_slo_attainment.png"):
            assert os.path.getsize(os.path.join(fig, f)) > 1000, f
        b1 = out["table_b1"][1]
        assert len(b1) == 3 and all(r["n_rates"] == 5 and r["seeds_done"] == 3 for r in b1), b1
        assert abs(b1[0]["mu"] - 1 / (0.25 * 1.01)) < 1e-3, b1[0]  # mean of 0.25, 0.2525, 0.255
        t1 = open(os.path.join(tab, "b1_openloop_design.tex")).read()
        assert r"\label{tab:b-design}" in t1 and "11 GiB" in t1 and "_" not in t1, t1
        b2 = {r["config"]: r for r in out["table_b2"][1]}
        assert b2["SC T1"]["rank_lambda_star"] == 1 and b2["SC T1"]["censored"] == "above_highest", b2["SC T1"]
        assert b2["Dense MAD T1"]["lambda_star_over_mu"] < b2["Sparse MAD T1, 11 GiB"]["lambda_star_over_mu"]
        t2 = open(os.path.join(tab, "b2_ranking.tex")).read()
        assert r"\label{tab:b-ranking}" in t2 and r"$\pm$" in t2 and "_" not in t2.replace(r"\tau_b", "").replace(r"^*_{", ""), t2
        b3b = out["fig_b3b_data"][1]
        sc = sorted((r for r in b3b if r["config"] == "SC T1"), key=lambda r: r["load"])
        assert sc[0]["static_share"] > sc[-1]["static_share"] > 0, [r["static_share"] for r in sc]  # H3 shape
        assert sc[0]["energy_j_per_q"] > sc[-1]["energy_j_per_q"]
        msg = "self-test passed: Table B1, Fig. B2, Table B2 (lambda*, ranks, tau), Fig. B3(a,b), CSVs"
        if with_wandb:
            try:
                import wandb  # noqa: F401
            except ImportError:
                msg += "; wandb not installed, W&B logging not tested"
            else:
                os.environ["WANDB_SILENT"] = "true"
                log_wandb(out, "selftest", "b-selftest", None, mode="offline", wdir=tmp)
                assert any(d.startswith("offline-run") for d in os.listdir(os.path.join(tmp, "wandb"))), \
                    os.listdir(os.path.join(tmp, "wandb"))
                msg += "; W&B analysis run logged offline"
        print(msg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=RUNS)
    ap.add_argument("--configs", default=os.path.join(REPO, "configs"))
    ap.add_argument("--figures", default=os.path.join(REPO, "report", "figures"))
    ap.add_argument("--tables", default=os.path.join(REPO, "report", "tables"))
    ap.add_argument("--csv", default=os.path.join(REPO, "results", "tables"))
    ap.add_argument("--stage", default="adhoc", help="checkpoint label for W&B, e.g. S0, S1, S2")
    ap.add_argument("--wandb", action="store_true", help="log tables and figures as one W&B analysis run")
    ap.add_argument("--wandb-project", default="tokens-are-not-time")
    ap.add_argument("--wandb-entity", default=None, help="team or user; default: your W&B default entity")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    out = build(args.root, args.configs, args.figures, args.tables, args.csv)
    for name, (kind, obj) in out.items():
        if kind in ("figure", "file"):
            print("wrote", os.path.relpath(obj, REPO) if obj.startswith(REPO) else obj)
    if args.wandb:
        wdir = os.path.join(REPO, "results", "wandb")  # git-ignored
        os.makedirs(wdir, exist_ok=True)
        print("W&B analysis run:", log_wandb(out, args.stage, args.wandb_project, args.wandb_entity, wdir=wdir))


if __name__ == "__main__":
    main()
