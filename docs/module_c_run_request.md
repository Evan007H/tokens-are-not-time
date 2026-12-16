# [Run] Module C — revision layouts and sparse routing

**Alternative only.** Lucy is running the [Colab plan](module_c_colab.md). Avoid duplicate lab runs.

**Module:** C2, C3 (required)

**Branch / commit:** `lucy-module-c` — record `git rev-parse HEAD` on the clean review checkout before launch. Use the same commit and driver for all arms.

**Configurations:** `configs/final_c2_layouts.yaml`, `configs/final_c3_routing.yaml`.

**Commands:** Run the offline tokenizer check before the smoke tests. Replace N with the lab GPU index.

```bash
python scripts/prefix_check.py --local-files-only
python scripts/run_suite.py configs/final_c2_layouts.yaml --gpu N --n-questions 3 --out results/module_c_smoke
python scripts/run_suite.py configs/final_c3_routing.yaml --gpu N --n-questions 3 --out results/module_c_smoke
# After validating smoke results:
python scripts/run_suite.py configs/final_c2_layouts.yaml --gpu N --repeat 3 --skip-existing
python scripts/run_suite.py configs/final_c3_routing.yaml --gpu N --repeat 3 --skip-existing
```

**Estimated runtime:** 24 layout runs (3–4 A100 hours) and 6 routing runs
(1–1.5 A100 hours), plus warm-up. These are planning estimates, not measured
durations. Use seeds 0–2 and the same GSM8K subset. Expect 900 calls per 50-question run and 5,400 per 300-question run. Inspect `n_errors`, `truncated_frac` and sample completions before proceeding.

**Smoke:** CPU tests and the pinned tokenizer check passed. Please run GPU smoke first. Expect 3 jobs and 54 measured calls per workload, 10 workloads total.
Check expected number of jobs and calls, no errors, valid graded outputs,
matching configs/seeds, and that the shared-prefix length is retained. Compare
output length, JCT, GPU-seconds/question, prefix hit rate, peak KV usage,
preemptions, and accuracy. Because three questions are insufficient for a
quality claim, use the formal 300-question matched runs for accuracy.

**Priority:** P1. Confirm inclusion before scheduling. Return the complete run directories for [paired analysis](module_c.md#gpu-handoff-and-analysis).
