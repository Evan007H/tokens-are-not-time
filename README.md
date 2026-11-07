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
midpoint), [report/](report/) (IEEE-format report).

## Setup

```bash
conda create -n hpml_mas python=3.12 -y
conda activate hpml_mas
pip install -r requirements.txt
```

`requirements.txt` pins vLLM 0.32.0, which installs PyTorch 2.13 with CUDA 13.0
wheels (NVIDIA driver with CUDA 13 support required). The model and datasets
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

Runs are also logged to Weights & Biases (project `tokens-are-not-time`). Without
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
contributions are listed in [docs/team_plan.md](docs/team_plan.md) and will be
finalized in `CONTRIBUTIONS.md` for the final submission.
