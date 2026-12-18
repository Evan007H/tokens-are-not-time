# HPML Final Project: Tokens Are Not Time

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University  
> **Semester:** Fall 2026  
> **Instructor:** Dr. Kaoutar El Maghraoui

With an 11 GiB KV cache, dense debate with a shared prompt prefix used **75.7% more tokens** than sparse debate but took **15.2% less GPU time per question**. The advantage persisted when we measured GPU time per correct answer. [Compare both workflows](#4-results-summary) or [check the result on CPU](#66-quickstart-headline-result).

## Team Information

**Team ID:** 21

| Member | UNI | GitHub | Main contribution |
| --- | --- | --- | --- |
| Xinyan Hu | xh2773 | [@Evan007H](https://github.com/Evan007H) | Team lead, inference harness, dispatch, prompt layout and A100 experiments |
| Haoxiang Guo | hg2825 | [@HaoxiangGGGuo](https://github.com/HaoxiangGGGuo) | A · Paired statistics, GPU cost model, ranking figure and reproducibility |
| Forrest Zhu | fz2426 | [@forrzhu](https://github.com/forrzhu) | B · Open-loop load, goodput, energy and W&B tracking |
| Zixuan Lu | zl3796 | [@LucyZixuanLu](https://github.com/LucyZixuanLu) | C · Prompt variants, cache reuse and quality checks |
| Tuo Zhang | tz2735 | [@TuoZhang0902](https://github.com/TuoZhang0902) | D · Nsight profiling, KV precision, GCP L4 experiments and report integration |
| Chenrui Yan | cy2829 | [@ychenrui](https://github.com/ychenrui) | E · Dispatch scaling, MoA quorum and timeline replay |

### Contribution Statements

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the detailed module records.

- **Xinyan Hu** led the team and built the measurement harness used to compare multi-agent workflows. Hu worked on request dispatch and prompt construction in `mas/driver.py` and `mas/prompts.py` and ran the shared experiments on the lab A100.

- **Haoxiang Guo** implemented paired bootstrap intervals, McNemar tests and equivalence tests with Holm correction in `scripts/stats.py`. Guo used 352 A100 runs to evaluate the GPU-time model in `scripts/cost_model.py` against token and API-price baselines. Guo also built the four-panel comparison in `scripts/tokens_vs_gpu_time.py` and the interactive `notebooks/cost_explorer.ipynb`. For reproducibility, Guo tested `scripts/reproduce_figures.sh` on CPU and documented the fresh GCP L4 check with both attention backends in `docs/reproduction.md`.

- **Forrest Zhu** designed the open-loop workload in `configs/final_openloop.yaml` and defined how to measure sustainable load and on-time correct answers. Zhu implemented `scripts/goodput.py` and `scripts/energy.py` to compare completion times, goodput and energy per question across workflows. Zhu also developed `scripts/wandb_from_records.py` to import saved experiments into W&B without duplicating runs.

- **Zixuan Lu** compared the original and shared prompt layouts on GSM8K and MMLU-Pro using matched seeds and paired accuracy tests. Lu implemented two revision strategies in `mas/prompts.py` and `mas/topologies.py` and verified the shared prefixes with the Qwen tokenizer. Lu also analyzed cache reuse under the 11 GiB limit, prepared the ring-versus-random routing comparison and documented the approach in `docs/technical_blog.md`.

- **Tuo Zhang** designed the Nsight Systems experiments in `configs/final_d1_t3_profile.yaml` and compared attention and matrix multiplication times across three engine configurations. Zhang analyzed 60 A100 runs with `scripts/analyze_d2.py` to assess how FP8 affected cache capacity, preemptions, GPU time and accuracy. Zhang also ran throughput, latency and FP8 experiments on a GCP L4 and integrated the profiling and cross-platform findings into the report.

- **Chenrui Yan** designed the sequential-versus-DAG dispatch sweep and measured speedup and overlap with `scripts/analyze_e1_scaling.py`. Yan implemented early aggregation for Mixture-of-Agents, tracked late responses and evaluated the quality and cost of waiting for fewer proposals with `scripts/analyze_e2_quorum.py`. Yan used `scripts/timeline.py` to align matched traces and produce the animated dispatch comparison for the presentation.

## Submission Links

| Item | Link or status |
| --- | --- |
| GitHub repository | [Evan007H/tokens-are-not-time](https://github.com/Evan007H/tokens-are-not-time) |
| Public experiment tracking | [W&B overview](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time?nw=kvigpukw1w5) · [Experiment records by module][records] |
| Final report | [LaTeX source](report/final_main.tex) · [Final Report (PDF)](deliverables/Team21_HPML_Final_Report.pdf) |
| Final presentation | [Final Presentation](deliverables/Team21_HPML_Final_Presentation.pdf) |

## 1. Problem Statement

We optimize multi-agent LLM inference on one GPU. Counting tokens treats repeated prompt text as fresh work and ignores how independent requests share the GPU. We measured how dispatch, repeated prefill, attention kernels and KV memory capacity affect GPU seconds per completed question, then checked answer quality and performance under load.

## 2. Model and Setup

- **Model and framework.** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), a 4B-parameter causal language model with BF16 weights. Python 3.12, PyTorch 2.13.0, CUDA 13.0 runtime, vLLM 0.32.0, FlashInfer 0.7.0.post1 and Transformers 5.19.0.
- **Data.** [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT) uses longer reasoning outputs. [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (MIT) uses a brief-answer prompt. We sample test questions with a seeded shuffle. The GSM8K ranking figure uses 50 questions per single-job run and 300 per 32-job run. The MMLU-Pro throughput comparison uses 300 questions per run.
- **Changes.** We kept the pretrained weights fixed and built a multi-agent request driver around vLLM. It supports self-consistency, dense debate, sparse debate with two peers, and Mixture-of-Agents. We varied the dispatcher, prompt ordering, attention backend and KV settings.
- **Hardware.** One NVIDIA A100-SXM4-80GB for primary results. An optional 11 GiB KV cap approximates the cache budget of the NVIDIA L4 24 GB used for validation on GCP. It does not reproduce the L4's compute or bandwidth.
- **Main comparison.** Six agents, three debate rounds, 32 concurrent question-level jobs, continuous request batching, 32,768 tokens of context per call including up to 1,024 new tokens. Temperature 0.7, top-p 0.8, top-k 20. [Exact suite](configs/midterm_fp8kv.yaml).

## 3. Baseline, Bottleneck and Optimizations

The system baseline sends one call at a time per job with an agent-specific history and FlashAttention 2 (FA2) with BF16 KV. We isolate each change against its own control. For the main T2 comparison, both arms already use concurrent dispatch, FlashInfer, BF16 KV and automatic prefix caching. The original layout costs **2.742 GPU-s/question**.

At low load, sequential dispatch leaves independent calls waiting. At 32 jobs, Nsight Systems attributed 54.91 of 99.18 cumulative kernel seconds to attention on FA2. The original dense prompt layout also yielded only 28.17% prefix hits in the T2 control.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Independent calls can share a decode batch | T1 launches ready DAG nodes together | Lower single-job latency | [Six-agent dense debate](docs/e1_scaling.md) fell from 36.0 to 8.6 s per question |
| Repeated discussion text can reuse KV blocks | T2 puts the common history first and the agent instructions last | Fewer uncached prompt tokens and lower cost | [Dense debate][full] fell from 27,684 to 5,978 fresh input tokens per question |
| Faster attention can reduce the largest kernel category | T3 switches FA2 to FlashInfer at fixed BF16 KV | Lower cumulative attention time | [Nsight summary](results/tables/final_t3_profile/nsys_summary.json) shows 54.91 → 40.84 s over 32 questions |

## 4. Results Summary

**Controlled layout change.** One A100, GSM8K, 32 concurrent jobs, FlashInfer BF16 and the default KV budget. Each cell averages three seed-level measurements. The baseline and optimized columns use the original and shared Dense MAD layouts respectively.

| Metric | Baseline | Optimized | Change | Source |
| --- | ---: | ---: | ---: | --- |
| Accuracy | 92.89% | 92.56% | −0.33 pp | [Six run summaries][full] |
| GPU-s/question | 2.742 | 1.553 | −43.4% | [Six run summaries][full] |
| Median job latency | 66.39 s | 35.75 s | −46.2% | [Six run summaries][full] |
| Throughput | 21.90 q/min | 38.65 q/min | +76.5% | [Six run summaries][full] |
| Prefix hit rate | 28.17% | 85.19% | +57.02 pp | [Six run summaries][full] |
| Total tokens/question | 43,597 | 46,329 | +6.3% | [Ranking table][ranking] |

**Cross-workflow comparison.** Under an 11 GiB KV cap, we changed both the communication pattern and the prompt layout. The two workflows used driver 620.70.06 across all three seeds. The cost per correct answer divides total GPU seconds by the number of correct final answers, including time spent on mistakes.

| Workflow | Tokens/question | Correct / attempts | Accuracy | GPU-s/question | GPU-s/correct answer | Source |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sparse MAD + T1 | 26,301 | 830 / 900 | 92.22% | 2.257 | 2.447 | [Sparse runs][cap] |
| Dense MAD + T1 + T2 | 46,202 | 831 / 900 | 92.33% | 1.915 | 2.074 | [Shared dense runs][cap] |

**Measurement method.** Each arm covers 300 GSM8K questions per seed (0, 1, 2). We discard at least 20 warm-up requests and reset the prefix cache. The client waits for all jobs to finish and measures wall time from the first job start to the last completion. Full-run GPU-s/question equals elapsed seconds times GPU count divided by completed questions. The [timing code](mas/summarize.py) includes fill and drain. The [profiler summary](results/tables/final_t3_profile/nsys_summary.json) separately sums kernel durations, which can overlap.

**Headline result.** With an 11 GiB KV cache, [dense debate with shared prompts][cap] reduced GPU time per correct answer by 15.3% versus sparse debate, despite processing 75.7% more tokens per question.

[Source CSV](results/tables/team21_comparison.csv) · [Default KV records](results/runs/midterm_fp8kv/apc_on_flashinfer_bf16/) · [11 GiB records](results/runs/midterm_fp8kv/apc_on_flashinfer_bf16_kv11g/)

## 5. Repository Structure

```text
.
├── README.md
├── LICENSE                     # MIT license
├── CONTRIBUTIONS.md
├── requirements.txt            # GPU serving environment
├── requirements-analysis.txt   # CPU analysis
├── configs/                    # workload and engine suites
├── mas/                        # data, prompts, graph execution and timing
├── scripts/                    # runners, profiling and analysis
├── tests/                      # validation
├── notebooks/                  # interactive cost explorer
├── results/                    # runs, logs, tables and ranking figure
├── deliverables/               # Final report and presentation
├── docs/                       # reproduction guide and module notes
└── report/                     # LaTeX sources, figures and tables
```

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/Evan007H/tokens-are-not-time.git
cd tokens-are-not-time
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
```

For the CPU check, skip to Section 6.6. For fresh inference, install the GPU environment with `python -m pip install -r requirements.txt`. Use a CUDA 13-compatible driver. See the [setup guide](docs/reproduction.md) for the tested A100 and GCP L4 environments.

### 6.2 Data

Download the pinned model and datasets into the Hugging Face cache. The runner reads the test splits through [mas/data.py](mas/data.py).

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
hf download openai/gsm8k --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
hf download TIGER-Lab/MMLU-Pro --repo-type dataset --revision b189ec765aa7ed75c8acfea42df31fdae71f97be
export HF_HUB_OFFLINE=1
```

### 6.3 Baseline and Optimized Runs

Run both dense layouts for the controlled comparison, then the two workflows for the capped comparison. The runner selects workloads by substring. A fresh output directory preserves the committed records.

```bash
export RUN_ROOT="$(mktemp -d)"
python scripts/run_suite.py configs/midterm_fp8kv.yaml --gpu 0 --repeat 3 --no-wandb \
  --out "$RUN_ROOT" --engines apc_on_flashinfer_bf16 --only dense_mad
python scripts/run_suite.py configs/midterm_fp8kv.yaml --gpu 0 --repeat 3 --no-wandb \
  --out "$RUN_ROOT" --engines apc_on_flashinfer_bf16_kv11g --only sparse_mad dense_mad-N6R3-dag-shared
```

### 6.4 Evaluation

Use the same shell as Section 6.3. For archived results in a fresh shell the command defaults to `results/runs`. To evaluate the accuracy difference, pair the two dense layouts within each question and seed.

```bash
base="${RUN_ROOT:-results/runs}/midterm_fp8kv/apc_on_flashinfer_bf16"
work="$(mktemp -d)"
cat > "$work/pairs.csv" <<CSV
label,family,baseline,variant
Dense GSM8K T2,T2,$base/gsm8k-dense_mad-N6R3-dag-baseline-C32-q300-s*,$base/gsm8k-dense_mad-N6R3-dag-shared-C32-q300-s*
CSV
python scripts/stats.py "$work/pairs.csv" --margin-pp 3 --out-dir "$work/stats"
cat "$work/stats/accuracy.csv"
```

This single contrast reproduces the point estimate. Bootstrap endpoints can vary slightly with the random draws when running a full family. Family-wide Holm adjustment requires all related comparisons in the same invocation.

### 6.5 Profiling

Install NVIDIA Nsight Systems and run the matched 32-question profile separately from the timing benchmark.

```bash
prof="$(mktemp -d)"
for engine in fa2_bf16 flashinfer_bf16; do
  python scripts/run_suite.py configs/final_d1_t3_profile.yaml --gpu 0 --no-wandb \
    --out "$prof" --engines "$engine" --nsys-output "$prof/$engine"
done
```

Open the traces in Nsight Systems or use `scripts/nsys_summary.py` to aggregate kernel time.

### 6.6 Quickstart: Headline Result

Run this from the repository root with Python 3.12. Reading the twelve saved summaries takes a few seconds on CPU. The same command uses fresh measurements when Section 6.3 has set `RUN_ROOT`. The original twelve runs took about 127 minutes of measured A100 time, excluding startup and warm-up.

```bash
python - <<'PY'
import json, os
from pathlib import Path
from statistics import mean

root = Path(os.getenv("RUN_ROOT", "results/runs")) / "midterm_fp8kv"
for cap, arms in [("", [("dense", "baseline"), ("dense", "shared")]),
                  ("_kv11g", [("sparse", "baseline"), ("dense", "shared")])]:
    engine = root / ("apc_on_flashinfer_bf16" + cap)
    for topology, layout in arms:
        prefix = f"gsm8k-{topology}_mad-N6R3-dag-{layout}-C32-q300-s"
        runs = [json.loads((engine / f"{prefix}{s}" / "summary.json").read_text())
                for s in range(3)]
        assert all(r["n_jobs"] == 300 and r["n_errors"] == 0 for r in runs)
        correct = sum(round(r["accuracy"] * r["n_jobs"]) for r in runs)
        seconds = sum(r["makespan_s"] for r in runs)
        print(engine.name, topology, layout, correct, "/ 900 correct",
              round(seconds / 900, 3), "GPU-s/q",
              round(seconds / correct, 3), "GPU-s/correct")
        for key in ("total_tok_per_q", "jct_p50_s", "questions_per_min", "cache_hit_frac_client"):
            print(key, round(mean(r[key] for r in runs), 5))
PY
```

**Checkpoints.** No training checkpoint is required. Fresh inference uses the pinned Qwen weights in Section 6.2.

<details>
<summary>Module guides, W&B run links, statistical procedures and additional experiments</summary>

#### Reproduce the final A100 results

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

#### Running experiments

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

#### E1 and E2 final results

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

#### GPU profiling and cross-platform experiments (D1–D4)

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

##### D1 — GPU profiling with Nsight Systems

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

##### D2 — BF16 vs. FP8 KV cache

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

##### D3 and D4 — L4 experiments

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

#### E3 dispatch timeline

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

#### Paired statistics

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

#### GPU time cost model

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

#### Tokens vs. GPU time and cost explorer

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

#### What each run records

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

#### Definitions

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

#### Module C: cache-aware prompt layout

Read the [technical blog on Medium](https://medium.com/@lzx201012023/tokens-are-not-time-making-multi-agent-llm-systems-more-efficient-3b9e54f1539e) ([repository version](docs/technical_blog.md)) or [reproduce the analysis](docs/module_c.md). All 30 formal A100 runs are in the repository. The [lab request](docs/module_c_run_request.md) and [Colab backup](docs/module_c_colab.md) document the experiment setup.

With 32 concurrent GSM8K jobs, concise revision used 0.740 full-run GPU-seconds per question versus 1.562 for shared T2. Mean job latency fell from 45.71 to 21.59 seconds. These are three-seed FlashInfer results with the default KV budget, from a separate suite.

#### Benchmark your own multi-agent workflow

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

</details>

## 7. Experiment Tracking

[Weights & Biases project](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time) · [Saved overview](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time?nw=kvigpukw1w5) · [Comparison report][records]

The dashboard groups runs by suite. The global `baseline` tag identifies sequential dispatch, original layout, default attention and BF16 KV. The `optimized` tag accompanies `opt-T1-dispatch`, `opt-T2-layout`, `opt-T3-flashinfer` or `opt-T3-fp8-kv`. For the controlled T2 table, filter by `midterm_fp8kv`, `apc_on_flashinfer_bf16` and `dense_mad`, then compare layouts `baseline` and `shared`. Both use T1 and FlashInfer.

## 8. Correctness, Trade-offs and Observations

**Quality check.** On the matched [dense layout comparison][full], 836 versus 833 of 900 answers were correct. The paired change was −0.33 percentage points (95% bootstrap interval −1.22 to +0.56 pp in the standalone Section 6.4 rerun). We resampled questions 10,000 times after averaging paired differences across seeds. The paired equivalence test supported the prespecified ±3 pp margin. Exact McNemar tests assess disagreement within each seed. We apply Holm correction within each optimization family and test type. The capped comparison in Section 4 is descriptive and makes no claim of equivalence across topologies.

- **Cache reuse.** Under the [11 GiB cap][cap], dense shared prompts achieved 79.84% prefix hits versus 11.27% for sparse debate. The engine processed 8,112 versus 18,888 uncached prompt tokens per question.
- **Where the ranking changes.** With the [default memory budget][full], sparse debate still cost less than shared dense debate (1.466 vs. 1.553 GPU-s/question). The [four-panel study][ranking] found five reversals in 40 within-panel pairs. Some other capped comparisons span driver versions.
- **Prediction.** Across 62 held-out configurations, the [GPU cost model](results/tables/cost_model/final/README.md) reduced mean absolute percentage error from 172.11% for calibrated token counts to 45.88%. Its inputs include observed cache misses and output lengths, which would need estimates before deployment.
- **What did not work.** With [one job at a time][single], shared dense prompts led to longer outputs and GPU cost rose from 8.44 to 8.90 seconds per question. Reusing prefill work cannot eliminate the extra decoding steps.

![Four GSM8K serving conditions comparing tokens per question with GPU seconds per question. In the 11 GiB panel, dense debate with shared prompts sits below sparse debate despite using more tokens.](results/figures/tokens_vs_gpu_time.png)

Each point averages three seeds. Error bars show one sample standard deviation. Vertical scales differ by panel. [Vector figure](report/figures/tokens_vs_gpu_time.pdf) · [Source records and caveats][ranking]

## 9. AI Use Disclosure

We used AI tools to help us understand research papers related to our project and clarify technical concepts, such as multi-agent inference, KV caching, and GPU performance optimization. We also occasionally consulted AI tools when debugging code to better understand error messages and explore possible solutions. We reviewed the suggestions and verified the results through our own experiments and testing.

## 10. License and Citation

The project code is released under the [MIT License](LICENSE). The model and datasets retain their upstream terms.

```bibtex
@misc{team212026hpml,
  title  = {Tokens Are Not Time},
  author = {Hu, Xinyan and Guo, Haoxiang and Zhu, Forrest and Lu, Zixuan and Zhang, Tuo and Yan, Chenrui},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/Evan007H/tokens-are-not-time}
}
```

**Contact:** [Open a GitHub issue](https://github.com/Evan007H/tokens-are-not-time/issues).

[records]: https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/tokens-are-not-time/reports/HPML-Final-Project,-Team-21:-Tokens-Are-Not-Time:-experiment-records--VmlldzoxODQ1NDA4MQ==
[full]: results/tables/team21_comparison.csv
[cap]: results/tables/team21_comparison.csv
[ranking]: results/tables/tokens_vs_gpu_time.md
[single]: results/runs/midterm_latency/

