# Module C: T2 layout, accuracy, and prefix caching

## Reproduce saved-record analysis (CPU)

From the repository root, install `requirements-analysis.txt` and run:

```bash
python scripts/stats.py results/tables/module_c/comparisons.csv --margin-pp 3 --out-dir results/tables/module_c/accuracy
python scripts/analyze_c.py
python scripts/c_figures.py
```

The nine T2 comparisons use 300 questions and seeds 0–2. The README's illustrative ±3 pp margin is used for exploratory TOST; there is no evidence of a pre-specified margin in the supplied snapshot. Adjusted p-values cover the nine comparisons. The script also writes bootstrap intervals and exact McNemar tests. We reproduced all three CSVs with the pinned analysis dependencies. Each of the 27 exact McNemar tests pairs one seed by question ID. For each condition we bootstrap 300 questions 10,000 times with all three seeds together (RNG seed 0). Paired t-based TOST uses each question’s mean difference over seeds. Holm adjustment is separate for the nine TOST and 27 McNemar tests.

The performance output retains run paths, seeds and driver versions. The 11 GiB dense T2 versus sparse ring comparison uses identical driver versions for all paired seeds. For C1, the 11 GiB FlashInfer BF16 dense baseline used driver 620.70.10 on seeds 1 and 2 while dense T2 used 620.70.06. This is the only driver mismatch between paired arms across the nine accuracy conditions. Treat that condition as observational. Neither primary FA2 comparison has this mismatch. The 11 GiB cap measures a capacity-constrained A100, not a real L4.

## New revision layouts and routing (pending GPU results)

`shared_revision` and `shared_revision_concise` are dense MAD layouts. Both retain the original shared prefix and explicitly identify the agent's most recent answer; the latter requests concision. The original layouts are unchanged.

Run CPU checks first:

```bash
python -m pip install transformers==5.19.0 aiohttp==3.14.5
python -m unittest discover -s tests -p test_c_layouts.py
python scripts/prefix_check.py  # add --local-files-only after the first download
```

The pinned Qwen tokenizer produced [16 checks](../results/tables/module_c/prefix_check.csv) with controlled histories. For six agents, the original shared prefix and both revision prefixes matched token for token in rounds 2 and 3. GSM8K-style prompts shared 198 and 336 tokens (baseline 62 in both rounds). MMLU-Pro-style prompts shared 212 and 350 (baseline 76). The revision instructions added 28 and 42 prompt tokens respectively. These examples measure potential reuse only.

## GPU handoff and analysis

Use the [lab A100 request](module_c_run_request.md) first. The [Colab guide](module_c_colab.md) is a backup if the lab cannot run the campaign. Never combine lab and Colab arms. After all formal records arrive, run from the repository root in Bash:

```bash
python scripts/analyze_c.py
{ cat results/tables/module_c/comparisons.csv; tail -n +2 configs/module_c_followup.csv; } > results/tables/module_c/combined.csv
python scripts/stats.py results/tables/module_c/combined.csv --margin-pp 3 --out-dir results/tables/module_c/followup
```

The combined manifest tests 14 T2 comparisons together and ring vs random separately. The routing pattern ends at the seed for ring to avoid also matching random. Confirm the margin with the team before launch. Keep these outputs separate from the nine-condition analysis and update the report’s test counts and adjusted values if incorporating new results. Use the 50-question runs for latency only. Check the seed counts, driver versions and truncation fractions in the performance tables before drawing conclusions.
