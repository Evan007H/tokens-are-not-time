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
* Hardware: one NVIDIA A100-SXM4-80GB (an 11 GiB KV-cache cap reproduces the
  KV budget of a 24 GB L4).
* Optimizations: T1 dependency-aware concurrent dispatch, T2 cache-aware
  context layout; the third is chosen from the profile (see `docs/plan.md`).

Status and plans: [docs/plan.md](docs/plan.md) (scope, related work, experiment
matrix), [docs/team_plan.md](docs/team_plan.md) (work split after the
midpoint), [report/main.pdf](report/main.pdf) (IEEE-format midpoint report).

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

The [E2 MoA quorum experiment](docs/e2_quorum.md) compares aggregation after
four, five, or all six proposals. It includes the A100 smoke request, formal
suite, and commands to reproduce the report figure and paired accuracy tests.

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

After installing `requirements-analysis.txt`, run `python scripts/timeline.py`
from the repository root. The script uses the saved
[latency suite](configs/midterm_latency.yaml) records and runs on CPU.
It produces the [report figure](report/figures/e3_timeline.pdf) and a
[looping replay](report/figures/e3_timeline.gif) for slides.
Pass `--out-dir <directory>` to generate a separate copy.

Both panels follow the first Dense MAD question in sampling seed 1 with
prefix caching enabled. The [original W&B sync log](results/logs/wandb_sync.log)
identifies the [sequential run](https://forge.coreweave.com/wandb/xinyanhu2773-columbia-university/tokens-are-not-time/runs/yfzx2bi7)
and [T1 run](https://forge.coreweave.com/wandb/xinyanhu2773-columbia-university/tokens-are-not-time/runs/drhe5nej).
The red replay cursor uses a shared clock. Orange covers submission to first
token, including queueing and prefill. Blue covers the rest of the stream.
The separate queue and prefill counters summarize all 50 questions in each run.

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
  FlashInfer, FP8, and Quorum.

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

[`example_metrics.csv`](results/tables/cost_model/example_metrics.csv) uses the
midpoint A100 snapshot and split seed 42. Regenerate the results when the final
runs are available.

## Tokens vs. GPU time and cost explorer

Run the A3 figure on the midpoint snapshot:

```bash
python scripts/tokens_vs_gpu_time.py --preview
```

The script writes PDF, PNG and SVG figures to `report/figures/` and two CSVs
with the plotted means, standard deviations across seeds, and pairwise ranking
comparisons to `results/tables/`. The GPU axis uses full-run GPU seconds per
question, matching the A2 target. Pairwise rankings use only seeds shared by
both configurations. A reversal means the mean token and GPU time differences
have opposite signs.

The [snapshot figure](report/figures/tokens_vs_gpu_time_preview.svg) has four
GSM8K panels on the lab A100 (N=6, R=3). Three points in the 11 GiB panel
currently have only one seed. The reversals below each have three paired seeds
and describe the observed means.

| Condition | Comparison | Tokens / question | GPU time / question |
| --- | --- | ---: | ---: |
| 1 job · default attention | Sparse MAD vs. MoA | +29.2% | -2.0% |
| 32 jobs · default attention | Dense MAD + T2 vs. Dense MAD | +6.3% | -41.2% |
| 32 jobs · FlashInfer | Dense MAD + T2 vs. Dense MAD | +6.3% | -43.4% |
| 32 jobs · FlashInfer, 11 GiB KV | Dense MAD + T2 vs. Sparse MAD | +75.7% | -15.2% |

For the final figure, remove `--preview` once each plotted series has three
matching seeds. To select final runs stored under different suite names, pass
`--panels` with a JSON array of objects with `label`, `suite`, `engine`,
`dataset`, `concurrency`, and `n_questions`.

Open [`cost_explorer.ipynb`](notebooks/cost_explorer.ipynb) in Jupyter with the CPU
analysis dependencies and `ipywidgets`. Pick the topology, N, R and run
configuration to see measured tokens, measured GPU seconds, and the A2
prediction. The notebook generates the predictions CSV if it is missing.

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

Runs are also logged to Weights & Biases: [W&B project dashboard](https://wandb.ai/xinyanhu2773-columbia-university/tokens-are-not-time) (runs grouped by suite). Without
an API key they are written in offline mode under `results/wandb/`; upload them
with `wandb sync results/wandb/wandb/offline-run-*`.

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

## Team

Xinyan Hu (xh2773, lead), Haoxiang Guo (hg2825), Forrest Zhu (fz2426),
Chenrui Yan (cy2829), Tuo Zhang (tz2735), Zixuan Lu (zl3796). Individual
contributions will be recorded in `CONTRIBUTIONS.md` for the final submission.
