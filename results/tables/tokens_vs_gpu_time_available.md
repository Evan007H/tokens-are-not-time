# A3: Tokens vs. GPU time (available three-seed subset)

These results use the committed runs in main at 3919643, as checked on
December 14, 2026. The panels use A100-SXM4-80GB, GSM8K, six agents and three
rounds. GPU seconds per question use full-run wall time divided by the
number of questions on one GPU. Each marker is a mean over three seeds
(0, 1, 2); both axes show sample standard deviations.

## Coverage

| Condition | Complete series | Expected series |
| --- | ---: | ---: |
| 1 job, default attention | 5 | 5 |
| 32 jobs, default attention | 5 | 5 |
| 32 jobs, FlashInfer | 5 | 5 |
| 32 jobs, FlashInfer, 11 GiB KV | 2 | 5 |
| Total | 17 | 20 |

SC, MoA and Dense MAD (T1) in the 11 GiB KV panel each have only seed 0.
They are excluded from this figure and table. Six runs (seeds 1 and 2 for
each missing series) are needed to complete the default four-panel matrix.
The figure is an available-data result, not the complete final matrix.

## Ranking reversals

The rankings CSV includes 31 within-panel comparisons with three matched
seeds each. Four comparisons reverse the order given by total tokens versus
measured GPU time. Changes below are relative to the first method.

| Condition | Comparison (first to second) | Tokens | GPU time |
| --- | --- | ---: | ---: |
| 1 job, default attention | MoA to Sparse MAD | +29.2% | -2.0% |
| 32 jobs, default attention | Dense MAD to Dense MAD + T2 | +6.3% | -41.2% |
| 32 jobs, FlashInfer | Dense MAD to Dense MAD + T2 | +6.3% | -43.4% |
| 32 jobs, FlashInfer, 11 GiB KV | Sparse MAD to Dense MAD + T2 | +75.7% | -15.2% |

In particular, under the 11 GiB KV cap, Dense MAD + T2 uses 46,202 tokens
per question versus 26,301 for Sparse MAD, while taking 1.915 versus 2.257
GPU seconds per question. These are descriptive matched-seed mean
comparisons, not significance or equivalence tests.

## Reproduce

From the repository root, after installing the project dependencies:

```bash
python scripts/tokens_vs_gpu_time.py --complete-only
```

This writes the available figure in PDF, PNG and SVG under report/figures/
and the points and rankings CSVs in results/tables/. The SVG is included
with this snapshot. Use the original --preview mode to include incomplete
series as hollow markers. Once all required seeds are available, run the
script without either flag to generate the full final figure (the default
mode rejects incomplete or mismatched seed coverage). The interactive
cost explorer remains in notebooks/cost_explorer.ipynb.
