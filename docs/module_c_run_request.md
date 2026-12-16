# [Run] Module C2/C3 — revision-aware dense debate and sparse routing on one lab A100 (~5–6 h)

**Label** `run-request` · **Priority** P1 · **Owner** Zixuan Lu (Lucy, zl3796)

Please run both suites on one idle lab A100-SXM4-80GB. C2 asks whether explicitly revising one's last answer reduces generation and latency while retaining T2 prefix reuse and accuracy. C3 isolates degree-two ring versus random routing at 11 GiB. C1 uses saved records and needs no rerun. Colab is the fallback only. Please confirm the lab slot before starting so we avoid duplicate runs.

**Branch** `lucy-module-c` · **Execution commit** `263e99bbdc86f2ebc09e08b25157bad45fd0d89b`. The request itself is a later documentation change. Use the pinned SHA after the branch is available on origin.

| Config | Arms | Questions × concurrency | Seeds | Runs | Estimated GPU time |
|---|---|---|---|---:|---:|
| `configs/final_c2_layouts.yaml` | baseline, shared, shared_revision, shared_revision_concise | 50 × 1 | 0–2 | 12 | 1.5 h |
| Same C2 suite | Same four layouts | 300 × 32 | 0–2 | 12 | 2.1 h |
| `configs/final_c3_routing.yaml` | sparse baseline, ring and random | 300 × 32 | 0–2 | 6 | 1.1 h |

Allow **5–6 A100 hours** including smoke, warm-up and four server starts. The 4.7 h measured-work estimate uses historical proxies of 9 s/question at concurrency 1, 2.15 GPU-s/question for dense at 32 and 2.26 for capped sparse at 32. Variant timings are unknown. Please report actual elapsed time.

### Matched settings

Use one host, GPU index, driver, Python 3.12 environment from `requirements.txt` and source revision throughout. No concurrent workloads on that GPU. Use vLLM 0.32.0, PyTorch 2.13.0, FlashInfer 0.7.0.post1, BF16 model and KV (`auto`), APC on, 32,768 context, engine seed 0. Qwen3-4B-Instruct-2507 and GSM8K test snapshots are pinned below. Keep subset seed 0, six agents, three rounds, DAG dispatch, majority voting, temperature 0.7, top-p 0.8, top-k 20 and 1,024 output tokens. Each workload discards two warm-up jobs and resets the prefix cache. C2 uses 90% GPU utilization with no explicit KV limit. C3 fixes KV at 11,811,160,064 bytes. Only layout changes within a C2 concurrency group. Only routing changes within C3. Random peers depend on question, round and agent. Keep the controls in this campaign.

### Preflight and smoke

- [ ] Local GPU smoke completed.
- [x] No local GPU. Please run the following smoke checks on the lab A100 first.

CPU verification passed for 28 tests, the pinned tokenizer and the CLI workload matrix. No GPU smoke result is claimed. In a **clean dedicated clone**, activate the team's GPU environment. Run the Bash blocks in the same shell from the repo root. Set GPU to the assigned physical index. Keep the output folder outside the checkout so recorded Git state stays clean. Use the same folder when resuming.

```bash
set -euo pipefail
GPU=0
REV=263e99bbdc86f2ebc09e08b25157bad45fd0d89b
OUT="$HOME/hpml-module-c-$REV"
test -z "$(git status --porcelain)"
git fetch origin lucy-module-c
git merge-base --is-ancestor "$REV" FETCH_HEAD
git switch --detach "$REV"
test "$(git rev-parse HEAD)" = "$REV"
mkdir -p "$OUT"
nvidia-smi -i "$GPU" --query-gpu=name,uuid,driver_version,memory.free,power.limit --format=csv | tee "$OUT/gpu.csv"
python -m unittest discover -s tests -p 'test_c_layouts.py'
# Use the pinned HF cache. If absent, populate it on a connected node first.
# hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
# hf download openai/gsm8k --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
unset MAS_MODEL_DIR
export HF_HUB_OFFLINE=1
python -c 'from mas.data import load_questions; assert len(load_questions("gsm8k",300)) == 300'
python scripts/prefix_check.py --local-files-only --out "$OUT/prefix_check.csv"
python - "$OUT/prefix_check.csv" <<'PY'
import csv, sys
def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))
assert rows(sys.argv[1]) == rows("results/tables/module_c/prefix_check.csv")
PY
python scripts/run_suite.py configs/final_c2_layouts.yaml --gpu "$GPU" --n-questions 3 --no-wandb --out "$OUT/smoke"
python scripts/run_suite.py configs/final_c3_routing.yaml --gpu "$GPU" --n-questions 3 --no-wandb --out "$OUT/smoke"
python scripts/check_c_lab.py "$OUT/smoke" --gpu "$GPU" --commit "$REV" --smoke
```

**Stop before formal work** unless the validator reports 10/10 smoke directories, each with 3 jobs, 54 measured calls, zero errors, graded predictions and usable counters. Inspect sample answers, finish reasons, truncation and server logs for the active FlashInfer backend. Three questions test execution only. They cannot establish accuracy or sustained 32-job behavior. Please attach the last smoke lines or the first failing log excerpt.

### Formal commands

```bash
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
python scripts/check_c_lab.py "$OUT/smoke" --gpu "$GPU" --commit "$REV" --smoke
python scripts/check_c_lab.py "$OUT/formal" --gpu "$GPU" --commit "$REV" --partial
python scripts/run_suite.py configs/final_c2_layouts.yaml --gpu "$GPU" --repeat 3 --skip-existing --no-wandb --out "$OUT/formal"
python scripts/run_suite.py configs/final_c3_routing.yaml --gpu "$GPU" --repeat 3 --skip-existing --no-wandb --out "$OUT/formal"
python scripts/check_c_lab.py "$OUT/formal" --gpu "$GPU" --commit "$REV"
tar -C "$OUT/formal" --exclude=server.log --exclude=.lock -czf "$OUT/module_c_lab_records.tar.gz" final_c2_layouts final_c3_routing
sha256sum "$OUT/module_c_lab_records.tar.gz"
```

For an interruption, restore the same shell variables and environment, verify the GPU UUID and driver, and rerun the formal block. The partial check allows missing runs but rejects incomplete records. If it flags a lock or partial run, confirm no worker is active and move only the affected run directory to a separate backup before retrying. Do not accept a summary alone as completion.

### Acceptance and handoff

- Expect 30/30 formal directories, 6,000 jobs and 108,000 measured calls. Each 50-question run has 900 calls and each 300-question run has 5,400. Verify seeds 0–2, matching questions and reference answers, call seeds, zero errors and consistent environment. Flag unusual truncation, unparseable answers or missing metrics. Preserve unexpected results.
- Keep `config.json`, `summary.json`, `jobs.jsonl.gz`, `calls.jsonl.gz`, `gauges.csv.gz`, `nvml.csv.gz` and `metrics_delta.json` for every formal run plus both suite-level `index.jsonl` files. Retain server logs locally for backend verification. Keep smoke separate.
- Return the archive and SHA-256 through the private team channel or place the two formal suite directories under `results/runs/` on a separate results branch for review. Please comment with the records commit or archive location, GPU, driver, time window, node sharing, interruptions and any deviations. Include the tokenizer CSV and smoke summary separately. No direct merge into main.
- Tracking follows [issue #9](https://github.com/Evan007H/tokens-are-not-time/issues/9). Both suites map to module C. The tracking owner can upload committed records with `scripts/wandb_from_records.py`. No GPU-node login is needed.
- Lucy will compare length, truncation, job time, full and steady GPU-s/question, prefix hits, KV occupancy and preemptions, then run paired McNemar tests, bootstrap 95% CIs and TOST on matched 300-question records. The ±3 pp margin remains exploratory unless independently agreed. No direction of effect is required.
