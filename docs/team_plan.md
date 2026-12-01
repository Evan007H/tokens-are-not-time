# Team plan after the midpoint checkpoint

> Superseded on 2026-11-30 by [final_plan_zh.md](final_plan_zh.md) (final-phase
> modules, owners, and schedule, in Chinese). This version is kept for the record.

Midpoint status: the lead built the shared infrastructure (vLLM server control,
MAS driver for four topologies, metric collection, per-run records, W&B logging,
analysis scripts) and ran the baseline, profiling, and first-optimization
experiments on the A100. The second half splits the remaining work into five
packages that can proceed in parallel. Each package has one owner, a concrete
deliverable, and a GPU plan, because only the lead has an A100 available at
any time.

## Ground rules

* **GPU access.** Final numbers for the report come from the lab A100
  (A100-SXM4-80GB, vLLM 0.32.0) so that before/after comparisons share
  hardware. Owners develop on CPU (analysis), on free notebooks (Colab or
  Kaggle, small runs), or on a GCP L4 paid with the class credits, then hand
  the lead a suite file in `configs/` that the lead launches on the A100. The
  lead returns the run directories within a day.
* **Code.** Work on a branch, open a pull request, and ask one teammate for
  review. Commit your own modules under your own GitHub account; the commit
  history is part of the contribution record.
* **Experiments.** Every run goes through `scripts/run_suite.py` so it records
  hardware, dtype, batch/concurrency, warm-up, repetitions, and the baseline.
  No numbers from ad hoc scripts in the report.
* **Meetings.** Weekly check-in on WeChat (Sundays), plus a short written update
  in the repo issue tracker. Disagreements are settled by the smallest
  experiment that decides them; otherwise the package owner decides and the lead
  breaks ties.

## Work packages

| Package | Owner | Deliverable | GPU needs |
|---|---|---|---|
| A. Cost model and statistics | Haoxiang Guo (hg2825) | `scripts/cost_model.py`: regression of GPU-seconds per question on uncached prefill tokens, decode tokens, decode context length, and concurrency, fitted on half the configurations and tested on the rest; Kendall's tau between token-based and measured rankings; `scripts/stats.py`: paired McNemar tests and bootstrap CIs over three seeds; final figure pipeline | None (uses run records) |
| B. Dispatch and latency studies (T1) | Forrest Zhu (fz2426) | Latency-setting sweeps over N in {4, 6, 8} and rounds in {2, 3, 4}; breakdown of idle time between dependent calls; prototype of streaming partial proposer outputs into the MoA aggregator (staircase-style), measured against T1 | Develop on L4/Colab; final sweeps on the A100 |
| C. Cache-aware layout (T2) and prefix-cache study | Chenrui Yan (cy2829) | Accuracy validation of T2 (300 questions x 3 seeds, GSM8K and MMLU-Pro, McNemar vs baseline layout); layout variants (answer order, how an agent's own answer is marked); prefix-cache hit rate and KV usage under the 11 GiB cap; whether a canonical peer order helps sparse MAD | A100 runs via suite files |
| D. Profiling and the third optimization | Tuo Zhang (tz2735) | Nsight Systems kernel attribution (GEMM vs attention vs other, prefill vs decode) for each topology; achieved bandwidth vs roofline; choose and implement the third optimization from the profile (FP8 KV cache if decode bandwidth or KV capacity limits, otherwise the candidate the profile supports) with a quality check; optional L4 cross-platform runs on GCP | A100 for profiles; GCP L4 optional |
| E. Load generation, tracking, energy | Zixuan Lu (zl3796) | W&B team project and dashboard shared with the teaching staff (sync the offline runs); open-loop Poisson arrivals and goodput under a job-level latency target; concurrency sweep (1 to 64 jobs); joules per question for every main configuration; three-seed sweep automation | A100 runs via suite files |
| Integration, runs, report | Xinyan Hu (xh2773) | Code review and merges; launching A100 suites; T1 and T2 core implementation (done); report and presentation structure; contribution statement | A100 |

Report sections follow the same split: A writes the cost-model and statistics
subsections, B the dispatch results, C the layout results, D the profiling
methodology and third optimization, E the experiment-tracking and energy
subsections; the lead writes the introduction, setup, and conclusion and edits
the whole report. Everyone presents the part they own.

## Timeline

| Dates | Milestone |
|---|---|
| Nov 13 | Midpoint checkpoint (baseline, profile, T1 results, first T2 results) |
| Nov 14 to 16 | Kickoff call; everyone runs `configs/smoke.yaml` on a GPU they can reach (or reads the code and run records); owners post a one-paragraph plan in their issue |
| Nov 17 to 29 | Package work; first suite files from B, C, E to the lead by Nov 22; D's profile-based choice of the third optimization by Nov 24 |
| Nov 30 | Code freeze for final runs |
| Dec 1 to 6 | Final three-seed runs on the A100; results frozen Dec 6 |
| Dec 7 to 11 | Report (IEEE LaTeX), README, contribution statement; submission Dec 11 |
| Dec 12 to 16 | Slides and rehearsal |
| Dec 17 to 23 | Presentation and demo |

## Risks

* **Only one GPU owner.** If A100 time becomes the bottleneck, runs go to GCP
  L4s, and the report states which platform each number comes from.
* **T2 changes accuracy.** If McNemar shows a significant drop, T2 is reported as
  a negative result and C moves to the prefix-cache study.
* **Scope creep.** Multi-GPU routing, CacheBlend, and Qwen3-8B stay optional and
  start only after the final runs are frozen.
