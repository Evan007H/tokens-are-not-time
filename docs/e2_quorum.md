# E2 MoA quorum scheduling

Can a single aggregator answer sooner when it reads the first four or five completed proposals out of six? Compare each threshold with the existing DAG control, which reads all six. Every job launches six proposers in parallel and one aggregator (two MoA layers). Selected responses appear in agent-index order so prompt ordering is comparable across arms. Late calls finish and remain in the token and time records. Job completion time (JCT) ends when the aggregator returns. The closed-loop slot remains occupied until the last outstanding call drains, and full-run GPU-seconds per question include that work.

## Formal measurements

The [suite](../configs/final_e2_quorum.yaml) ran at [source revision 418243b](https://github.com/Evan007H/tokens-are-not-time/commit/418243b790c2b479b77c24297f3d02f716540fb9), which increased the concurrency-32 sample to 300 questions. The [saved measurements](../results/runs/final_e2_quorum/apc_on_flashinfer_bf16/) and [W&B index](e2_wandb_runs.csv) cover all 18 formal runs. To reproduce the analysis on CPU, skip to [Analysis and report](#analysis-and-report).

| Setting | Value |
|---|---|
| Hardware and serving | One lab A100-SXM4-80GB, vLLM 0.32.0, FlashInfer, BF16 model and KV (`kv_cache_dtype: auto`), full KV budget, prefix cache on |
| Workload | Qwen3-4B-Instruct-2507, GSM8K, six proposers plus one aggregator, baseline prompt layout |
| Primary measures | Mean JCT at concurrency 1 (30 questions), full-run GPU-seconds per question at concurrency 32 (300 questions, as in the other closed-loop throughput runs, so that ramp-up and drain are a small share of the run), and paired accuracy at both loads |
| Pairing | Same GSM8K subset within each load, subset seed 0, sampling seeds 0, 1, 2 |

## Repeat on the lab A100

Use the [lab setup](../README.md#setup) on a clean checkout of the measured revision in a separate output environment. Set `GPU` to the assigned card. The team mirrors committed records to W&B using the [shared tracking plan](https://github.com/Evan007H/tokens-are-not-time/issues/9). Run these commands from the repository root.

```bash
python -m unittest discover -s tests -p test_e2_quorum.py
python scripts/run_suite.py configs/final_e2_quorum.yaml \
  --gpu "${GPU:?Set GPU to the assigned device number}" --n-questions 3 --repeat 1 --skip-existing --no-wandb
```

**Smoke acceptance.** Look under `results/runs/final_e2_quorum/apc_on_flashinfer_bf16/`. Expect six run directories for seed 0. Each `summary.json` should show 3 jobs, 21 calls, zero errors and positive JCT and GPU-seconds per question. Compare the `qid` values in `jobs.jsonl.gz` across all six runs. For each quorum job, the aggregator's `quorum_sources` in `calls.jsonl.gz` must list exactly 4 or 5 distinct proposer IDs in agent order. The three-question smoke only admits three simultaneous jobs even in the C32 configuration.

After the smoke passes, run the full sweep.

```bash
python scripts/run_suite.py configs/final_e2_quorum.yaml \
  --gpu "${GPU:?Set GPU to the assigned device number}" --repeat 3 --skip-existing --no-wandb
```

**Formal acceptance.** Expect 18 runs (three thresholds, two loads and three seeds). A C1 run records 30 jobs and 210 calls. A C32 run records 300 jobs and 2,100 calls. Check zero errors and matching question IDs within each load. If a run produced a summary with errors, resolve the cause and rerun the failed workload without `--skip-existing`. The skip flag treats a saved summary as finished.

## Analysis and report

```bash
python -m pip install -r requirements-analysis.txt
python scripts/analyze_e2_quorum.py --margin-pp 3
```

The [analysis directory](../results/tables/e2_quorum/) contains the per-seed observations, condition means and sample SDs, and A1's comparison manifest, metric summary, accuracy and McNemar outputs. The [figure](../report/figures/e2_quorum.pdf) and [table](../report/tables/e2_quorum.tex) feed the [English results](../report/sections/final/parts/e2_results.tex). Savings are computed within each seed as 100 times one minus the ratio of the quorum metric to the all-six metric, then summarized across three seeds.

The prespecified equivalence margin was ±3 percentage points. A1 uses the Quorum family, with Holm correction separately over 12 paired McNemar tests and four equivalence comparisons using two one-sided tests (TOST). The paired tests detected no significant accuracy difference. For both thresholds, adjusted TOST established equivalence within the margin at concurrency 32. Neither comparison established equivalence at concurrency 1. Load and sample size changed together.

The analysis checks the first completed proposers against recorded selection IDs. It also compares selected and omitted response lengths, aggregator input size and the fraction of calls that reached the generation limit. The identity of early finishers can change with load. Earlier dispatch and shorter input both affect latency. Late proposers still consume capacity after the answer is ready. Results apply to the two-layer MoA setup above.
