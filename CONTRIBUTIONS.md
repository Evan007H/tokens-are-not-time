# Contributions

One section per team member: module and sub-questions, code, report sections,
presentation part. See the team plan for the module definitions.

## Xinyan Hu (xh2773)

**Project lead, measurement harness, T1 dispatch, T2 prompt layout and final presentation.**

- **Research direction and project outline.** Defined the central question of
  the project: how well do token counts predict the GPU time needed to serve
  different multi-agent workflows? Developed the project outline around a
  common baseline, profiling, controlled optimization experiments and checks
  on answer quality.
- **Team coordination.** Divided the work into five modules covering cost
  modeling, load and energy, prompt layout, GPU profiling and dispatch.
  Assigned responsibilities and coordinated the shared A100 experiments
  through GitHub issues. Each module owner designed the comparisons for
  that module and requested the runs needed for analysis.
- **Measurement harness.** Built the shared infrastructure for running
  multi-agent workloads and recording results in a consistent format.
  The harness linked each run's configuration to per-call timings, job
  completion times, token counts and final answers so the team could
  compare workflows using the same measurements.
- **T1 and T2 implementation.** Implemented dependency-aware dispatch (T1)
  so independent calls could run together as soon as their inputs were
  ready. Implemented the shared-prefix prompt layout (T2), placing common
  debate history before agent-specific instructions so vLLM could reuse
  cached prompt blocks across agents.
- **A100 experiments.** Ran the requested suites on the lab A100 and
  collected the records used by the module owners for paired quality
  checks, cost modeling, load tests, profiling and dispatch comparisons.
- **Final presentation.** Created the team's slide deck. Organized the
  presentation around the dense-versus-sparse debate example, then brought
  together the team's profiling evidence, optimization results, cost model
  and L4 validation. Documented each member's role and the team's shared
  experiment workflow on the teamwork slide.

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
  Qwen tokenizer and prepared a resumable Colab workflow. Validated all 30 formal runs executed by
  the team lead on lab A100 GPU 7 and analyzed the four layouts at both loads.
- C3: analyzed saved 11 GiB BF16 FlashInfer records and prepared the
  matched ring/random routing configuration. Compared baseline sparse routes
  under the 11 GiB cap and evaluated paired accuracy separately from layout.
- Report: wrote the T2 methods and results, built the accuracy table and generated both figures
  from recorded runs.
- Shared duty: updated the technical blog with verified lab results and README reuse instructions.
  Blog publication and a public link remain pending.

## Tuo Zhang (tz2735)

**Module D — GPU profiling and cross-platform validation**

Designed and analyzed experiments on the A100 and L4 to evaluate
FlashInfer and FP8 KV cache performance. The A100 experiments were
executed by the team lead on the lab server. All L4 experiments
were conducted on Google Cloud.

- **D1, GPU profiling.** Designed the profiling experiments in
  `configs/final_d1_t3_profile.yaml` and analyzed three NVIDIA
  Nsight Systems traces of dense MAD. Compared attention and GEMM
  kernel durations across FA2 BF16, FlashInfer BF16, and
  FlashInfer FP8.

- **D2, KV cache precision.** Analyzed 60 A100 runs using
  `scripts/analyze_d2.py` to evaluate the impact of FP8 on GPU
  time, cache capacity, preemptions, and accuracy. Examined the
  interaction between T2 and FP8 under different memory budgets
  and accounted for differences in NVIDIA driver versions.

- **D3, Cross-platform validation.** Set up the L4 environment
  on Google Cloud and conducted 30 throughput and 12 latency
  experiments. Compared workload rankings under different KV
  cache budgets and evaluated T1 speedups across both platforms.
  Experiment configurations: `configs/final_d3_l4_smoke.yaml`,
  `configs/final_d3_l4_throughput.yaml`, and
  `configs/final_d3_l4_latency.yaml`.

- **D4, FP8 on the L4.** Conducted 15 additional experiments using
  `configs/final_d4_l4_fp8.yaml`. Compared FP8 against the
  FlashInfer BF16 runs from D3 to evaluate GPU time savings
  and accuracy changes across five workloads.

- **Reproducibility.** Documented the experimental setup, CUDA
  dependency issues, execution commands, and GPU runtime estimates
  for D1–D4 in `README.md`.

- **Report.** Wrote the hardware and serving configuration in
  `report/sections/final/profiling.tex`, along with the profiling
  methodology, T3 methodology, and experimental results in
  `report/sections/final/parts/`: `d1_profile.tex`,
  `d1_profile_results.tex`, `d2_kv_method.tex`, `d2_kv_results.tex`,
  `d3_cross_platform.tex`, and `d4_l4_fp8.tex`.

- **Report editing (in progress).** Integrating the team's report
  sections, standardizing terminology and figure formatting,
  updating the introduction, and writing the abstract and conclusion.

- **Presentation (planned).** GPU profiling results and
  cross-platform performance comparisons between the A100 and L4.

## Haoxiang Guo (hg2825)

**Module A: statistical validation, GPU cost modeling and visualization.
Shared responsibilities: reproducibility, the final README and submission preparation.**

- **A1, paired statistical evaluation.** Implemented `scripts/stats.py` to
  match answers by question ID and seed, summarize variation across runs
  and compute paired bootstrap confidence intervals. Added exact McNemar
  tests, equivalence tests and Holm correction within each comparison
  family. Exported CSV and LaTeX tables for the team's quality checks.
- **A2, GPU cost model.** Developed `scripts/cost_model.py` to estimate GPU
  seconds per completed question using cache, decoding and serving features.
  Aggregated 352 closed-loop A100 runs into 124 configurations and evaluated
  the model against calibrated token-count and API-price baselines on 62
  held-out configurations.
- **A3, ranking analysis and visualization.** Built
  `scripts/tokens_vs_gpu_time.py` and `notebooks/cost_explorer.ipynb`.
  Used 60 runs to generate the four-panel figure and comparison tables,
  tracking when token counts and GPU time ranked the workflows differently.
- **Reproducibility and GCP validation.** Added and tested the CPU workflow
  in `scripts/reproduce_figures.sh`. Verified a fresh GCP L4 setup with
  three GSM8K questions per backend using FA2 and FlashInfer with BF16 KV.
  Documented the driver and CUDA toolchain fixes, suite commands and
  measured GPU times in `docs/reproduction.md`.
- **Final README.** Edited the full `README.md` to follow the HPML submission
  template. Consolidated the team's setup instructions, profiling procedures,
  baseline and optimized results, W&B links and module-specific reproduction
  guides. Checked the quickstart and paired evaluation commands against
  the saved experiment records.
- **Final submission preparation.** Organized the comparison CSV and figure
  referenced by the README, checked the repository against the course
  submission checklist and added the final presentation PDF to
  `deliverables/` using the required Team 21 filename.
