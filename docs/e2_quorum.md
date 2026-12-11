# E2 MoA quorum scheduling

Can a single aggregator answer sooner when it reads the first four or five completed proposals out of six? Compare each threshold with the existing DAG control, which reads all six. Every job launches six proposers in parallel and one aggregator (two MoA layers). Selected responses appear in agent-index order so prompt ordering is comparable across arms. Late calls finish and remain in the token and time records. Job completion time (JCT) ends when the aggregator returns. The closed-loop slot remains occupied until the last outstanding call drains, and full-run GPU-seconds per question include that work.

## Lab A100 run request

Open a P1 run request titled `[Run] E2 MoA quorum, k=4 and k=5 vs. all six (smoke and three seeds)`. Use branch `E2-moa-quorum` and paste the output of `git rev-parse HEAD` from the pushed branch into the request. Run the smoke and formal suite from that same commit. The suite is [configs/final_e2_quorum.yaml](../configs/final_e2_quorum.yaml).

| Setting | Value |
|---|---|
| Hardware and serving | One lab A100-SXM4-80GB, vLLM 0.32.0, FlashInfer, BF16 model and KV (`kv_cache_dtype: auto`), full KV budget, prefix cache on |
| Workload | Qwen3-4B-Instruct-2507, GSM8K, six proposers plus one aggregator, baseline prompt layout |
| Primary measures | Mean JCT at concurrency 1 (30 questions), full-run GPU-seconds per question at concurrency 32 (300 questions, as in the other closed-loop throughput runs, so that ramp-up and drain are a small share of the run), and paired accuracy at both loads |
| Pairing | Same GSM8K subset within each load, subset seed 0, sampling seeds 0, 1, 2 |

Use the lab environment and pinned model/dataset downloads from the [setup instructions](../README.md#setup). Run the following in the repository root. Set `GPU` to the assigned card number and log in to the team's W&B account before starting.

```bash
export WANDB_ENTITY=xinyanhu2773-columbia-university
python -m unittest discover -s tests -p test_e2_quorum.py
python scripts/run_suite.py configs/final_e2_quorum.yaml \
  --gpu "${GPU:?Set GPU to the assigned device number}" --n-questions 3 --repeat 1 --skip-existing
```

**Smoke acceptance.** Look under `results/runs/final_e2_quorum/apc_on_flashinfer_bf16/`. Expect six run directories for seed 0. Each `summary.json` should show 3 jobs, 21 calls, zero errors and positive JCT and GPU-seconds per question. Compare the `qid` values in `jobs.jsonl.gz` across all six runs. For each quorum job, the aggregator's `quorum_sources` in `calls.jsonl.gz` must list exactly 4 or 5 distinct proposer IDs in agent order. The three-question smoke only admits three simultaneous jobs even in the C32 configuration.

After the smoke passes, run the full sweep.

```bash
python scripts/run_suite.py configs/final_e2_quorum.yaml \
  --gpu "${GPU:?Set GPU to the assigned device number}" --repeat 3 --skip-existing
```

**Formal acceptance.** Expect 18 formal runs (three thresholds × two loads × three seeds). A C1 run records 30 jobs and 210 calls. A C32 run records 300 jobs and 2,100 calls. Check zero errors and matching question IDs within each load. If a run produced a summary with errors, resolve the cause and rerun that workload without `--skip-existing`. The skip flag treats a saved summary as finished. Return the commit containing the E2 records, the W&B links for the `final_e2_quorum` group in the `tokens-are-not-time` project, and any failed workload names. For startup failures include the end of the engine's `server.log`. If offline logging was used, sync each E2 offline directory with `wandb sync <offline-run-directory>`.

**Booking estimate.** Allow 5–15 minutes for smoke and approximately 1.5–2 A100 hours for the formal suite. The estimate scales existing three-layer MoA DAG timings on the lab A100 to 270 C1 and 2,700 C32 measured jobs. The three-seed C1 source used 50 GSM8K questions per run and the default attention backend (`midterm_latency/apc_on`). The C32 source used 300 questions per run and FlashInfer (`midterm_fp8kv/apc_on_flashinfer_bf16`). Both used BF16 KV. Those timings give roughly 77 minutes before startup and warm-up for the assumed job counts. E2 has two layers and different prompts and completion lengths. Update the estimate from the first formal seed.

## Analysis and report

```bash
python -m pip install -r requirements-analysis.txt
python scripts/analyze_e2_quorum.py --margin-pp 3
```

The proposed equivalence margin is ±3 percentage points, chosen before seeing the E2 outcomes. Record any team-approved alternative before collecting formal data. The script reads the formal records, writes the A1 comparison manifest and paired-statistics tables under `results/tables/e2_quorum/`, and generates `report/figures/e2_quorum.pdf` and `report/tables/e2_quorum.tex`. Commit the E2 outputs and upload the figure, table, and E2 section edits to the team's Overleaf project. The final template includes the figure and table when those files are present.

Report per-arm means ± sample standard deviations across the three seeds, with GPU, backend, KV dtype, dataset, question count and concurrency from the saved configurations. For a nonsignificant adjusted McNemar test, report that the paired test detected no significant difference. Claim equivalence within the prespecified margin only when A1’s adjusted equivalence test passes.

Completion order depends on load and can favor shorter proposer responses. Inspect the selected proposer IDs and account for changes in prompt length alongside scheduling overlap. When most proposals finish together, early aggregation has little waiting time to remove. Late proposers can still consume capacity after the answer is ready, so a lower JCT can coexist with flat or higher GPU-seconds per question. These comparisons measure two-layer MoA on this workload and lab A100.
