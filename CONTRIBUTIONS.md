# Contributions

One section per team member: module and sub-questions, code, report sections,
presentation part. See the team plan for the module definitions.

## Forrest Zhu (fz2426)

*Draft, 2026-12-10; items marked (pending) depend on the final runs.*

**Module B: goodput and energy under open-loop load. Shared duty: experiment
tracking and W&B.**

- **B1, open-loop experiments.** Designed the open-loop matrix: nine GSM8K
  configurations (SC, dense MAD T1 and T1+T2, sparse MAD T1, MoA T1 on
  FlashInfer; dense MAD T1+T2 and sparse MAD T1 with an 11 GiB KV cache; the
  sequential dense and sparse MAD baselines on FlashAttention 2), Poisson
  arrivals at 0.4-1.0x each configuration's closed-loop throughput, 100-200
  questions per rate, 3 seeds for the FlashInfer configurations (about 14 A100
  hours; cut on 12/10 from a 37-hour design to meet the results deadline).
  Checked the arrival semantics against `mas/driver.py`. Files:
  `configs/final_openloop.yaml`, `final_openloop_kv11g.yaml`,
  `final_openloop_baseline.yaml`, `final_openloop_smoke.yaml`. The runs were
  executed on the lab A100 by the team lead. (pending: run counts)
- **B2, goodput.** Fixed the SLO (60 s JCT; sensitivity 30 s, 120 s, 3x unloaded
  JCT), the goodput definition (correct answers within the SLO) and the
  sustainable-rate criterion (SLO attainment >= 90%) before the open-loop runs.
  Wrote `scripts/goodput.py`: per-run SLO attainment, goodput and JCT
  percentiles; a check that the arrival generator follows its seeded schedule;
  maximum sustainable arrival rate per configuration (mean ± SD over seeds); and
  the Kendall tau between that ranking and the token ranking. (pending: results)
- **B3, energy.** Wrote `scripts/energy.py`: J/question, J/token, idle power and
  above-idle energy from the NVML energy counter, and the agreement of energy,
  GPU-time and token rankings. On the midpoint records, the energy ranking
  follows the GPU-time ranking (Kendall tau 0.8-1.0 in all 12 comparison
  groups) more closely than the token ranking (tau 0.24-1.0). (pending:
  open-loop energy)
- **Experiment tracking and W&B.** Wrote `scripts/wandb_from_records.py`, which
  uploads run directories to W&B with fixed run ids so that repeated uploads do
  not duplicate runs, and uploads runs made without W&B access (pending: L4 runs,
  dashboard, TA access check).
- **Shared helpers:** `scripts/run_records.py` (record loading, mean ± SD,
  Kendall tau).
- **Report:** Model and data (`report/sections/final/model_data.tex`); load
  generation, run records, W&B and energy measurement in the methodology
  (`report/sections/final/parts/b_load.tex`, `b_tracking_energy.tex`); the
  Goodput and energy results (`parts/b_results.tex`, energy part written,
  goodput pending) and the energy table (`report/tables/energy_midterm.tex`).
- **Presentation:** part 4, goodput and energy under load. (pending)

## Chenrui Yan (cy2829)

- **E1, single-job debate scaling.** Designed the paired sequential and DAG
  sweep. Wrote `scripts/analyze_e1_scaling.py` to check the final A100 traces
  and quantify speedup, phase shares, and overlap between rounds.
- **E2, MoA quorum.** Implemented first-k dispatch and straggler accounting.
  Analyzed both loads, including the final 300-question runs at concurrency
  32. Added regression tests for selection, provenance, and paired savings.
- **E1 and E2 reporting.** Used the team's saved A100 measurements, checked
  the W&B run links, ran A1 paired tests, and integrated the generated
  figures and tables with the English methods and results. The team lead
  ran the experiments with the shared E1 midpoint and revised E2 load.
  The presentation covers T1 scaling, quorum, and the E3 timeline.

- **E3, T1 dispatch timeline.** Wrote `scripts/timeline.py` to pair the
  sequential and dependency-aware Dense MAD traces for one GSM8K question.
  Checked the question IDs, sampling seeds, engine settings, timestamps,
  and output token counts against the saved measurements. Updated the
  replay to use the final E1 records and computed paired speedups from
  all three seeds at six agents and three rounds.
- **Report.** Wrote `report/sections/final/parts/e3_timeline.tex` and generated
  `report/figures/e3_timeline.pdf`. The figure distinguishes per-call
  client timings from workload averages measured by the server.
- **Presentation.** Created `report/figures/e3_timeline.gif` for the T1 demo.
  Both traces advance on the same clock so the audience can see which
  calls overlap and when each round finishes.

## Zixuan Lu (zl3796)

**Module C: cache-aware layout, quality validation and prefix-cache analysis.
Shared duty: technical blog.**

- C1: prepared matched three-seed GSM8K and MMLU-Pro T2 comparisons and
  exploratory accuracy-equivalence analysis using the existing statistics tool.
- C2: implemented two opt-in revision-aware layouts in `mas/prompts.py` and
  `mas/topologies.py`, added the CPU prefix-check script, regression checks,
  and matched A100 experiment configuration. Verified prefixes with the pinned
  Qwen tokenizer and prepared a resumable Colab workflow. GPU results pending.
- C3: analyzed saved 11 GiB BF16 FlashInfer records and prepared the
  matched ring/random routing configuration; routing results pending.
- Report: prepared the T2 methodology, results, accuracy table and cache figure
  from recorded runs.
- Shared duty: prepared a technical blog draft and README reuse instructions.
  Publication pending team review.
