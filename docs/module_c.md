# Module C: T2 layout, accuracy, and prefix caching

## Reproduce saved-record analysis (CPU)

The [lab records](https://github.com/Evan007H/tokens-are-not-time/commit/44631bcb8821626f699f43eba7996b05f2552ea6) are included in this branch. From the repository root, use a Python 3.12 environment with the analysis dependencies. The commands below validate the saved records and rebuild the tables and figures without launching a model.

```bash
python -m pip install -r requirements-analysis.txt aiohttp==3.14.5
python scripts/stats.py results/tables/module_c/comparisons.csv --margin-pp 3 --out-dir results/tables/module_c/accuracy
python scripts/check_c_lab.py results/runs --gpu 7 --commit 263e99bbdc86f2ebc09e08b25157bad45fd0d89b
python scripts/analyze_c.py
python scripts/stats.py results/tables/module_c/combined.csv --margin-pp 3 --out-dir results/tables/module_c/followup
python scripts/c_figures.py
```

The original nine T2 comparisons use 300 questions and seeds 0–2. The README's illustrative ±3 pp margin is used for exploratory TOST; there is no evidence of a pre-specified margin in the supplied snapshot. The original and expanded analyses use different multiplicity adjustments. The report uses the expanded analysis. Each of the original 27 exact McNemar tests pairs one seed by question ID. For each condition we bootstrap 300 questions 10,000 times with all three seeds together (RNG seed 0). Paired t-based TOST uses each question’s mean difference over seeds. Holm adjustment is separate for the nine TOST and 27 McNemar tests.

The performance output retains run paths, seeds and driver versions. The 11 GiB dense T2 versus sparse ring comparison uses identical driver versions for all paired seeds. For C1, the 11 GiB FlashInfer BF16 dense baseline used driver 620.70.10 on seeds 1 and 2 while dense T2 used 620.70.06. This is the only driver mismatch between paired arms across the nine accuracy conditions. Treat that condition as observational. Neither primary FA2 comparison has this mismatch. The 11 GiB cap measures a capacity-constrained A100, not a real L4.

## Revision layouts and routing

`shared_revision` and `shared_revision_concise` are dense MAD layouts. Both retain the original shared prefix and explicitly identify the agent's most recent answer; the latter requests concision. The original layouts are unchanged.

Run CPU checks first:

```bash
python -m pip install transformers==5.19.0 aiohttp==3.14.5
python -m unittest discover -s tests -p test_c_layouts.py
python scripts/prefix_check.py  # add --local-files-only after the first download
```

The pinned Qwen tokenizer produced [16 checks](../results/tables/module_c/prefix_check.csv) with controlled histories. For six agents, the original shared prefix and both revision prefixes matched token for token in rounds 2 and 3. GSM8K-style prompts shared 198 and 336 tokens (baseline 62 in both rounds). MMLU-Pro-style prompts shared 212 and 350 (baseline 76). The revision instructions added 28 and 42 prompt tokens respectively. These examples measure potential reuse only.

## Final A100 results

The lab campaign is complete. [Issue #20](https://github.com/Evan007H/tokens-are-not-time/issues/20) records 10 successful smoke workloads and the lab handoff. Smoke files stayed on the server. We independently validated all 30 formal directories, 6,000 jobs and 108,000 calls with zero request errors. Records identify execution commit `263e99b`, GPU 7 on the lab A100-SXM4-80GB, driver 620.70.10, FlashInfer and BF16. The lead used the rotating order from `colab_c.plan()` on the lab GPU. Colab was unnecessary.

- C2 at 32 jobs used 300 GSM8K questions per seed. Concise revision cut full-run GPU-s/question from 1.562 to 0.740 versus shared. Explicit revision alone raised it to 1.823. At one job, the respective mean completion times were 4.49, 8.17 and 9.43 seconds over 50 questions.
- C3 kept the sparse MAD baseline layout, degree two and 11 GiB cap fixed. Random versus ring used 2.229 versus 2.277 GPU-s/question. The deterministic random topology repeats across decoding seeds, limiting generalization.
- [Combined manifest](../results/tables/module_c/combined.csv) appends the six C2/C3 comparisons to the original nine. The [final results](../results/tables/module_c/followup/accuracy.csv) use separate Holm corrections for 14 T2 and one routing comparison, and for 42 and three seed-level McNemar tests respectively. The original nine-test outputs are retained for reproducibility. Only 300-question conditions enter these tests.
- [Performance summary](../results/tables/module_c/performance_summary.csv) contains 39 prior and 30 new runs grouped by suite. Compare layouts within each load and routes within the capped suite. Reported reductions use unrounded run means. Full-run cost is elapsed GPU time divided by completed questions. Steady state spans the 10th to 90th percentiles of completion times.

## Interpretation and checks

At 32 jobs, the shared-to-concise change in mean GPU cost was −52.6%. Throughput is computed within each run as 60 times the job count divided by elapsed seconds, then averaged over three seeds. Latency is the mean start-to-finish time of individual jobs, which overlap. GPU cost measures device reservation time and includes idle intervals. It does not sum per-call kernel times. All measured rates describe closed-loop work, not a service-level guarantee.

The lab worker rotated treatments within seeds instead of finishing all repetitions of a layout together. This changes timing order while preserving matched inputs and settings. It can reduce monotonic drift but does not eliminate time effects. The same host and device index, fixed software versions, warm-up and prefix reset were recorded. Other GPUs on the node were in use according to the lead. Shared host contention cannot be excluded. Delivery directly to main affects provenance only. The recorded time window was 13:35–18:01 EST on December 16, 2026.

For accuracy, the experimental unit is a question. Each bootstrap draw keeps all seeds and both arms together. CIs are pointwise. The ±3 pp threshold is an exploratory sensitivity choice. Each family uses separate Holm adjustments for McNemar and TOST. The five extra dense tests compare each of three treatments with baseline and the two revision variants with shared. There is no dedicated revision-versus-concise accuracy test. We make no formal timing significance claim. Jobs in the same batch can influence one another.

Use `python scripts/wandb_from_records.py --dry-run --suites final_c2_layouts final_c3_routing` to check 30 tracking payloads. A dry run does not certify remote upload. See [tracking issue #9](https://github.com/Evan007H/tokens-are-not-time/issues/9) and the [presentation guide](module_c_presentation.md).
