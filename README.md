# Tokens Are Not Time

Measuring and reducing the serving cost of LLM multi-agent systems.
HPML (COMS 6998, Fall 2026) final project, Team 21.

Work that makes multi-agent systems (MAS) cheaper usually reports cost in
tokens. On a modern serving stack, prompt tokens are processed in parallel
during prefill, output tokens are generated one at a time during decode, and a
shared prompt prefix can be served from the KV cache. This project measures how
much of the token-based cost ranking of four MAS topologies survives on vLLM,
in GPU-seconds per question and goodput at fixed accuracy, and which serving
optimizations recover the most GPU time.

* Topologies: self-consistency (SC), dense multi-agent debate (MAD), sparse MAD
  (ring, two peers), Mixture-of-Agents (MoA).
* Workloads: GSM8K (decode-heavy) and MMLU-Pro with brief answers (prefill-heavy).
* Model and engine: Qwen3-4B-Instruct-2507 in bf16 on vLLM 0.32.0.
* Hardware: one NVIDIA A100-SXM4-80GB for primary measurements and one real
  NVIDIA L4 for cross-platform validation. The A100 11 GiB setting approximates
  the L4 KV-cache budget.
* Optimizations: T1 dependency-aware concurrent dispatch, T2 cache-aware
  context layout; the third is chosen from the profile (see `docs/plan.md`).

Status and plans:

* [docs/plan.md](docs/plan.md): scope, related work, experiment matrix
* [docs/team_plan.md](docs/team_plan.md): work split after the midpoint
* [report/main.pdf](report/main.pdf): IEEE-format midpoint report
* [W&B experiment records](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time/reports/HPML-Final-Project,-Team-21:-Tokens-Are-Not-Time:-experiment-records--VmlldzoxODQ1NDA4MQ==): all 592 runs, one section per module (public, no login)

## Midpoint results (November 7, 2026; one seed)

GSM8K, N = 6 agents, 3 rounds, one A100-SXM4-80GB, vLLM 0.32.0, BF16.
Full tables: `results/tables/all_runs.csv` and the report.

| | Tokens / question | 1 job at a time: job time (s), baseline → T1 | 32 jobs: GPU-s / question, baseline → T1 → +T2 → +FlashInfer |
|---|---|---|---|
| Self-consistency | 2.6k | 13.0 → 2.75 | 0.58 → 0.24 → – → 0.22 |
| Dense debate | 43.4k | 35.0 → 8.86 | 4.85 → 4.50 → 2.55 → 1.47 |
| Sparse debate | 26.3k | 32.9 → 7.86 | 2.99 → 2.02 → – → 1.41 |
| Mixture-of-Agents | 20.3k | 28.2 → 7.90 | 2.55 → 1.31 → – → 0.90 |

* One job at a time, decode at batch 1 dominates (95 to 99% of job time; 77% of
  kernel time in weight-streaming GEMMs). Sparse debate uses 40% fewer tokens than
  dense debate but saves 7% of GPU time. T1 batches a round's calls: 3.6 to 4.7x
  faster jobs.
* Under load the bottleneck moves to the KV cache (57% of kernel time in
  attention; dense debate fills the cache and is preempted under T1). T2 shares
  one prefix across a round's agents and cuts dense debate's GPU time by 43%;
  FlashInfer attention cuts 30 to 42% more; an FP8 KV cache helps only when
  capacity binds.
* With these changes dense debate is within 4% of sparse debate's GPU time
  (1.47 vs 1.41) while using 76% more tokens; with an L4-sized 11 GiB KV cache it
  is 15% cheaper than sparse debate (1.92 vs 2.27, FlashInfer, BF16), because
  sparse debate's per-agent contexts no longer fit.
* No optimization changed accuracy measurably (63 paired McNemar tests, none
  significant after correction).

## Reproduce the final A100 results

Use Python 3.12 with the committed run records. From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
repro_dir="$(mktemp -d)"
bash scripts/reproduce_figures.sh "$repro_dir"
python scripts/cost_model.py --gpu "NVIDIA A100-SXM4-80GB" --split-seed 42 --out-dir "$repro_dir/cost_model"
```

The strict A3 plot covers 20 configurations with three matched seeds each.
The final A2 evaluation uses 352 A100 closed-loop runs and 124 configurations.
Both commands run on CPU and write to the directory created for this check.
For the main figure alone, run `bash scripts/reproduce_figures.sh` and use
the output path it prints. See the [reproduction guide](docs/reproduction.md) for all suite
commands, recorded GPU times, and setup and troubleshooting steps.

For a fresh GCP L4, start with
`configs/final_d3_l4_smoke.yaml` after installing the GPU dependencies and
caching the pinned model and dataset. This check exercises both FA2 and
FlashInfer BF16:

```bash
python scripts/run_suite.py configs/final_d3_l4_smoke.yaml --gpu 0 --repeat 1 --no-wandb --out "$(mktemp -d)"
```

Module D's L4 benchmark records are available. The fresh GCP L4 setup
check passed on Ubuntu 24.04 with three GSM8K questions per backend.
See the [reproduction guide](docs/reproduction.md#gpu-setup-and-fresh-l4-check)
for the validated environment, setup fixes, and results.

## Setup

```bash
conda create -n hpml_mas python=3.12 -y
conda activate hpml_mas
pip install -r requirements.txt
```

`requirements.txt` pins vLLM 0.32.0, which installs PyTorch 2.13 with CUDA 13.0
wheels (NVIDIA driver with CUDA 13 support required). For analysis only, without
a GPU, `pip install -r requirements-analysis.txt` is enough: the scripts that read
`results/runs` (`analyze.py`, `make_tables.py`, `make_figures.py`) do not import
vLLM. The model and datasets
are pinned to Hugging Face revisions:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
hf download openai/gsm8k --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
hf download TIGER-Lab/MMLU-Pro --repo-type dataset --revision b189ec765aa7ed75c8acfea42df31fdae71f97be
```

If the Hugging Face cache sits on a slow network filesystem, copy the model
snapshot to local disk and set `MAS_MODEL_DIR=/path/to/local/copy`.

## Running experiments

Each suite file in `configs/` lists one or more engine configurations and a set
of workloads. The runner starts a fresh vLLM server per engine configuration on
the chosen GPU, runs warm-up jobs (at least 20 requests, discarded), resets the
prefix cache, and then runs the measured jobs while sampling NVML and vLLM
metrics.

```bash
export HF_HUB_OFFLINE=1
python scripts/run_suite.py configs/smoke.yaml --gpu 0                  # 3-question end-to-end check
python scripts/run_suite.py configs/midterm_latency.yaml --gpu 0 --engines apc_off --only sequential
python scripts/run_suite.py configs/midterm_throughput.yaml --gpu 0 --engines apc_on
python scripts/analyze.py                                                # tables in results/
python scripts/make_figures.py                                           # figures in report/figures/
```

Useful flags: `--engines TAG ...` and `--only SUBSTRING ...` select parts of a
suite, `--n-questions` overrides the subset size, `--repeat K` runs K seeds,
`--skip-existing` resumes an interrupted suite, and `--nsys-output PATH` runs
the server under Nsight Systems with a CUDA-profiler capture range around the
measured jobs.

## E1 and E2 final results

[Debate scaling (E1)](docs/e1_scaling.md) compares sequential and DAG dispatch.
[MoA quorum (E2)](docs/e2_quorum.md) compares the first four or five proposals
with all six. The following CPU commands rebuild the IEEE tables, figures
and paired A1 statistics from the 60 E1 and 18 E2 formal A100 runs.

```bash
python -m pip install -r requirements-analysis.txt
python scripts/analyze_e1_scaling.py --margin-pp 3
python scripts/analyze_e2_quorum.py --margin-pp 3
```

The margin is exploratory for E1 and prespecified for E2. The archived
[E1](docs/e1_wandb_runs.csv) and [E2](docs/e2_wandb_runs.csv) W&B links map
each record to its run. See the [report instructions](report/README.md#part-e-files).

## GPU profiling and cross-platform experiments (D1–D4)

These experiments evaluate FlashInfer and FP8 KV cache performance
on an NVIDIA A100 (80 GB) and an NVIDIA L4 (24 GB). Model weights
remain in BF16 across all configurations.

| Experiment | GPU | Runs | Measured time | Directory under `results/runs/` |
|---|---|---:|---:|---|
| D1 — GPU profiling | A100 | 3 | 4.5 min | `final_t3_profile/` |
| D2 — BF16 vs. FP8 KV | A100 | 60 | 7.9 h | `midterm_fp8kv/` |
| D3 — Throughput | L4 | 30 | 11.2 h | `final_t3_l4_throughput/` |
| D3 — Latency | L4 | 12 | 4.5 h | `final_t3_l4_latency/` |
| D4 — FP8 KV | L4 | 15 | 3.8 h | `final_t3_l4_fp8/` |

Measured time excludes model loading, compilation, and warm-up.
Run all commands from the repository root. Use `--out results/reruns`
to preserve the original records and `--skip-existing` to resume
interrupted experiments.

### D1 — GPU profiling with Nsight Systems

Install NVIDIA Nsight Systems and run each configuration separately.

```bash
mkdir -p results/reruns/profiles
for engine in fa2_bf16 flashinfer_bf16 flashinfer_fp8; do
  python scripts/run_suite.py configs/final_d1_t3_profile.yaml --gpu 0 \
    --out results/reruns --engines "$engine" \
    --nsys-output "results/reruns/profiles/$engine"
done
```

Each trace covers 32 GSM8K questions. The kernel breakdown is
available in the [D1 summary](results/tables/final_t3_profile/nsys_summary.json).
Raw traces can be analyzed using `scripts/nsys_summary.py`.
Its default output corresponds to the midpoint summary.

### D2 — BF16 vs. FP8 KV cache

Compare BF16 and FP8 using FlashInfer under the default KV cache
allocation and an 11 GiB cap.

```bash
python scripts/run_suite.py configs/midterm_fp8kv.yaml \
  --gpu 0 --repeat 3 --out results/reruns
```

To regenerate the paired results from the original A100 records:

```bash
python scripts/analyze_d2.py
```

The script reads `results/runs/` and generates `d2_pairs.csv`
and `d2_missing_runs.csv` under `results/tables/`.
Pairs with different NVIDIA driver versions are flagged separately.

### D3 and D4 — L4 experiments

The L4 experiments ran on a Google Cloud VM with Ubuntu 24.04.
Additional compilation dependencies included `build-essential`
and `python3.12-dev`.

To match the CUDA 13.0 runtime used by PyTorch, we installed
`nvidia-cuda-nvcc==13.0.88` and `nvidia-cuda-crt==13.0.88`
in the virtual environment.

Run the smoke test first to verify both attention backends.

```bash
python scripts/run_suite.py configs/final_d3_l4_smoke.yaml \
  --gpu 0 --out results/reruns
```

**D3 — Throughput and latency**

```bash
python scripts/run_suite.py configs/final_d3_l4_throughput.yaml \
  --gpu 0 --repeat 3 --out results/reruns

python scripts/run_suite.py configs/final_d3_l4_latency.yaml \
  --gpu 0 --repeat 3 --out results/reruns
```

**D4 — FP8 KV cache**

```bash
python scripts/run_suite.py configs/final_d4_l4_fp8.yaml \
  --gpu 0 --repeat 3 --out results/reruns
```

Run the suites sequentially on the same GPU. Verify that each
`summary.json` reports `n_errors = 0` and the expected number
of jobs (150 for throughput and FP8, 20 for latency).

For D4, use the matching FlashInfer BF16 runs from D3 as controls.

## E3 dispatch timeline

Install `requirements-analysis.txt` and run `python scripts/timeline.py` on CPU.
This generates the [figure](report/figures/e3_timeline.pdf) and the
[slide replay](report/figures/e3_timeline.gif) from the [E1 suite](configs/final_t1_scaling.yaml).
Pass `--out-dir <directory>` to generate a separate copy.

The panels replay `gsm8k-1101`, the first question at sampling seed 1, in
the six-agent, three-round Dense MAD runs at concurrency 1. Orange spans
submission to first token and blue spans first token to stream end.
The table below the panels uses all 30 questions per run. For each seed,
divide the sequential mean job time by the T1 mean job time. Report the
mean and sample SD of these three ratios. Queue and prefill come from
server counters summed across calls and normalized by job count.

The six [saved runs](results/runs/final_t1_scaling/apc_on_flashinfer_bf16/)
use FlashInfer, BF16 KV and prefix caching. Their W&B records are linked below.

| Sampling seed | Sequential | T1 |
|---|---|---|
| 0 | [Baseline](https://wandb.ai/forrest-zhu-columbia-university/tokens-are-not-time/runs/rec-e3688bc77be6357b) | [DAG](https://wandb.ai/forrest-zhu-columbia-university/tokens-are-not-time/runs/rec-355ea9c0cd00fde6) |
| 1 (replay) | [Baseline](https://wandb.ai/forrest-zhu-columbia-university/tokens-are-not-time/runs/rec-b7f836ab76cab03a) | [DAG](https://wandb.ai/forrest-zhu-columbia-university/tokens-are-not-time/runs/rec-c6a7a606bedec222) |
| 2 | [Baseline](https://wandb.ai/forrest-zhu-columbia-university/tokens-are-not-time/runs/rec-a2a0f7c0706c2f86) | [DAG](https://wandb.ai/forrest-zhu-columbia-university/tokens-are-not-time/runs/rec-6711c85af49306a0) |

## Paired statistics

Install `requirements-analysis.txt`, then list the comparisons in a CSV with
one row per hypothesis. Each path pattern is relative to the repository root
and must match exactly three run directories with distinct seeds. Give the
baseline first so differences are variant minus baseline. The two arms may come
from different suites, but every other setting must match except the one the
family changes. When a config leaves the attention backend unset, the tool uses
the backend that the engine's `server.log` reports, or, without the log, the
backend vLLM 0.32.0 picks on the lab A100 (FlashAttention 2 for BF16 KV,
FlashInfer for FP8 KV).

```csv
label,family,baseline,variant
Dense GSM8K T2,T2,results/runs/midterm_throughput/apc_on/gsm8k-dense_mad-N6R3-dag-baseline-C32-q300-s*,results/runs/midterm_throughput/apc_on/gsm8k-dense_mad-N6R3-dag-shared-C32-q300-s*
```

Save this example as `comparisons.csv` and run the following command. The
3 percentage point margin is an example. Choose and record your margin before
looking at the results.

```bash
python scripts/stats.py comparisons.csv --margin-pp 3 --out-dir results/tables/stats
```

- `summary.csv` and `summary.tex` report means, sample standard deviations across
  seeds, and percentile bootstrap 95% intervals for accuracy, mean job
  completion time, and total tokens per question. The bootstrap resamples
  questions together with their outcomes across all three seeds. The paired
  difference is resampled within each question. The resulting intervals
  describe question variation conditional on these seeds. GPU seconds per
  question is computed from shared run wall time, so it is summarized across
  seeds and has no question-bootstrap interval.
- `mcnemar.csv` and `mcnemar.tex` give one exact paired test per seed.
  `only_a` counts questions only the baseline got right, and `only_b` counts
  questions only the variant got right.
- `accuracy.csv` and `accuracy.tex` include equivalence tests using paired
  t-based TOST on the per-question accuracy differences averaged over seeds.
  Equivalence requires an adjusted TOST p-value below 0.05. Accuracy and
  its intervals are fractions, while `--margin-pp` is in percentage points.
- Include every comparison in the relevant family in the same invocation.
  Holm adjustment is separate for McNemar and TOST within each of T1, T2,
  FlashInfer, FP8, Quorum, and Routing (sparse ring vs random).

## GPU time cost model

Run the analysis with the CPU dependencies from `requirements-analysis.txt`.

```bash
python scripts/cost_model.py --out-dir results/tables/cost_model
```

The target is measured run wall time times the number of GPUs, divided by
completed questions (`gpu_s_per_q`). The script analyzes closed-loop runs on
one GPU type and skips smoke and profiling runs. Use `--gpu` to select an exact
GPU name when the results directory contains multiple GPU types.

The model uses recorded uncached prompt tokens, output tokens, concurrency,
dispatch, attention backend, and KV cache settings. For a call with P prompt
tokens and D output tokens, it estimates the mean decode context as
`P + (D - 1) / 2` and weights the call by D. These features describe work
observed during a run. Estimating cost before a run would also require estimates
for its output length and cache hits.

Runs are averaged by seed and then by configuration. The script splits
matched conditions roughly in half by configuration count, keeping all seeds
of a configuration and all comparable topologies in the same partition.
A ridge regression fits log GPU time. The two baselines each fit one positive
scale in log space using either total tokens or the existing API-price proxy
(one unit per input token and four per output token).

- `predictions.csv` lists measured and predicted GPU seconds per question,
  the split, seed counts and source run directories.
- `metrics.csv` reports held-out MAPE (%), R² and mean Kendall τ-b.
- `rankings.csv` gives Kendall τ-b for each test condition with multiple
  topologies. The two token baselines use their raw scores for ranking.

The [final A100 evaluation](results/tables/cost_model/final/README.md)
contains the held-out scores for the expanded dataset. The
[example metrics](results/tables/cost_model/example_metrics.csv) are from the
midpoint A100 snapshot. Both evaluations use split seed 42.

## Tokens vs. GPU time and cost explorer

The [final figure](report/figures/tokens_vs_gpu_time.pdf) shows four GSM8K
panels with one A100-SXM4-80GB, six agents and three rounds. All 20 series
have seeds 0, 1 and 2. Each marker shows the mean, and error bars show one
sample standard deviation across seeds. The GPU axis uses full-run GPU
seconds per question, matching the A2 target.

The [A3 result note](results/tables/tokens_vs_gpu_time.md) links the
observed ranking reversals to the source data and documents driver
differences in the 11 GiB panel. Pairwise rankings compare means across
shared seed IDs. A reversal occurs when the token difference and GPU time
difference point in opposite directions.

Run `bash scripts/reproduce_figures.sh` to regenerate the full figure and
its points/ranking CSVs. To select other suites, run
`python scripts/tokens_vs_gpu_time.py --panels path/to/panels.json`. The
JSON array contains objects with `label`, `suite`, `engine`,
`dataset`, `concurrency`, and `n_questions`. The
[midpoint preview](report/figures/tokens_vs_gpu_time_preview.svg) remains
available as a historical snapshot.

Open [the cost explorer](notebooks/cost_explorer.ipynb) in Jupyter with the
CPU analysis dependencies and `ipywidgets`. To view the checked-in A2
evaluation, set `prediction_snapshot = "final"` in the first code cell.
The default mode uses the original prediction path. Pick a topology, N,
R and run configuration to see measured tokens, measured GPU time, and
the A2 estimate.

## What each run records

`results/runs/<suite>/<engine>/<workload>/`:

| File | Content |
|---|---|
| `config.json` | Workload, engine flags, sampling, hardware, driver, CUDA, library versions, git commit |
| `summary.json` | Accuracy, GPU-seconds per question, job completion time, tokens, prefix-cache hit rate, KV usage, preemptions, energy, achieved TFLOP/s and GB/s |
| `calls.jsonl.gz` | One record per LLM call: submit, first-token and last-token times, prompt/cached/completion tokens, output text |
| `jobs.jsonl.gz` | One record per question: start, end, prediction, correctness, token totals |
| `nvml.csv.gz`, `gauges.csv.gz` | Power, utilization, energy counter (20 Hz); running/waiting requests and KV usage (4 Hz) |
| `metrics_delta.json` | Change of every vLLM Prometheus counter over the measured window |

The [team W&B project](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time) groups runs by suite. The [project overview view](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time?nw=kvigpukw1w5) plots per-question cost, open-loop latency and energy for all runs, and the [experiment-records report](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time/reports/HPML-Final-Project,-Team-21:-Tokens-Are-Not-Time:-experiment-records--VmlldzoxODQ1NDA4MQ==) has one section per module. Both are rebuilt with `scripts/wandb_dashboard.py`. The tracking owner imports committed records using `scripts/wandb_from_records.py` as described in [issue #9](https://github.com/Evan007H/tokens-are-not-time/issues/9). The runner can also log locally under `results/wandb/` or sync offline logs with `wandb sync`. Use `--no-wandb` for records-only runs.

What each W&B run logs (all 592 runs, public, opens without a login):

| Logged | Where in W&B |
|---|---|
| Model and run configuration | Run config: model and revision, vLLM engine settings (attention backend, KV-cache dtype, prefix caching), sampling, topology, dispatch, layout, concurrency or arrival rate, seed, and the GPU, driver and library versions |
| Accuracy and throughput curves | `progress/*`: running accuracy, completion time and questions per minute as questions complete; `throughput/*`: server prompt and generation tokens per second. The project trains no model, so running accuracy stands in for a validation curve |
| System metrics | `nvml/*` time series: GPU utilization, memory used, power, SM clock and energy; `gauges/*`: running and waiting requests, KV-cache usage, preemptions; summary: mean GPU utilization, peak memory, questions per minute, tokens per engine step, achieved TFLOP/s and GB/s |
| Sweeps | Each suite is a sweep (agents, concurrency, arrival rate, layout, backend, KV dtype); runs are grouped by suite |
| Baseline versus optimized | Tag `baseline` for runs with no optimization on (sequential dispatch, per-agent layout, default attention backend, BF16 KV cache); tag `optimized` plus `opt-T1-dispatch`, `opt-T2-layout`, `opt-T3-flashinfer` or `opt-T3-fp8-kv` for the rest |

## Repository layout

```
mas/            topologies, prompts, async client, dispatch policies, samplers, summaries
scripts/        run_suite.py (experiments), analyze.py (tables), make_figures.py
configs/        experiment suites (YAML)
results/        per-run records, summary tables
report/         IEEE LaTeX report and figures
docs/           plan, team split
```

## Definitions

* **Dispatch.** `sequential`: one call at a time in round order, as in the
  original MAD code (baseline). `round`: all calls of a round at once, then a
  barrier. `dag` (T1): each call starts as soon as the calls it reads finish.
* **Layout.** `baseline`: each agent keeps its own conversation and receives
  peers' answers as a new user turn (original MAD code). `shared` (T2, dense
  MAD only): question and all earlier answers first in a fixed order, agent
  instruction last, so all agents of a round share one cached prefix.
* **GPU-seconds per question.** Measured wall time of the run times the number
  of GPUs, divided by questions completed. The steady-state variant uses the
  span between the 10th and 90th percentile of job completions.
* **Phases of a job.** "Prefill" is time when at least one call of the job
  waits for its first token (includes queueing), "decode" is time when only
  decoding calls are in flight, and "idle" is time with no call in flight.

## Module C: cache-aware prompt layout

Read the [technical blog](docs/technical_blog.md) or [reproduce the analysis](docs/module_c.md). All 30 formal A100 runs are in the repository. The [lab request](docs/module_c_run_request.md) and [Colab backup](docs/module_c_colab.md) document the experiment setup.

With 32 concurrent GSM8K jobs, concise revision used 0.740 full-run GPU-seconds per question versus 1.562 for shared T2. Mean job latency fell from 45.71 to 21.59 seconds. These are three-seed FlashInfer results with the default KV budget, separate from the one-seed midpoint table.

## Benchmark your own multi-agent workflow

Install the GPU environment above and run the smoke suite. Inspect
`mas/topologies.py` for the topology interface (`nodes`, `messages` and
`final_outputs`) and register a new topology in `build_topology`. Use
`mas/prompts.py` for prompt construction and copy a YAML suite from
`configs/`, replacing its workload topology and settings with your own.
Keep the dataset, GPU, backend, cache precision and sampling settings matched
when comparing variants.

```bash
python scripts/run_suite.py configs/smoke.yaml --gpu 0
# Replace your_suite with the suite you created.
python scripts/run_suite.py configs/your_suite.yaml --gpu 0 --repeat 3 --skip-existing
python scripts/analyze.py
```

Saved records support CPU-only analysis using `requirements-analysis.txt`.
Compare GPU-seconds per question, latency, answer quality, prompt/output
tokens, cache reuse, preemptions and energy under the same workload. See
the paired statistics section for comparisons on identical questions.

## Team

Xinyan Hu (xh2773, lead), Haoxiang Guo (hg2825), Forrest Zhu (fz2426),
Chenrui Yan (cy2829), Tuo Zhang (tz2735), Zixuan Lu (zl3796). Individual
contributions will be recorded in `CONTRIBUTIONS.md` for the final submission.
