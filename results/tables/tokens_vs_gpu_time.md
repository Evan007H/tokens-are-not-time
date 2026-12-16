# A3 Tokens vs. GPU time

The full four-panel figure uses run records from main at
`fdf32e7f013bbd84fae81fec331f1c24f1ab3371`.
All 20 series contain seeds 0, 1, and 2 (60 runs).
The plot shows means and sample standard deviations over seeds for total
tokens and full-run GPU seconds per completed question. The four panels use
GSM8K, one A100-SXM4-80GB, six agents, and three rounds. The one-job panel
uses 50 questions per run. Each 32-job panel uses 300.

| Panel | Complete series | Pairwise comparisons |
| --- | ---: | ---: |
| 1 job, default attention | 5 | 10 |
| 32 jobs, default attention | 5 | 10 |
| 32 jobs, FlashInfer BF16 | 5 | 10 |
| 32 jobs, FlashInfer BF16, 11 GiB KV cap | 5 | 10 |

## Ranking reversals

Percent changes below compare the second method to the first and use the
three shared seed IDs. These are descriptive comparisons of means.

| Panel | First method → second method | Tokens/question | GPU seconds/question |
| --- | --- | ---: | ---: |
| 1 job, default attention | MoA → Sparse MAD | +29.2% | −2.0% |
| 32 jobs, default attention | Dense MAD → Dense MAD + T2 | +6.3% | −41.2% |
| 32 jobs, FlashInfer BF16 | Dense MAD → Dense MAD + T2 | +6.3% | −43.4% |
| 32 jobs, FlashInfer BF16, 11 GiB | Sparse MAD → Dense MAD + T2 | +75.7% | −15.2% |
| 32 jobs, FlashInfer BF16, 11 GiB | Dense MAD → Dense MAD + T2 | +5.8% | −53.2% |

In the capped FlashInfer panel, Dense MAD + T2 uses 46,202 tokens per
question versus 26,301 for Sparse MAD. The corresponding mean costs are
1.915 and 2.257 GPU seconds per question. Both configurations use driver
620.70.06 for all three runs.

The six repeat runs added for SC, MoA, and Dense MAD (T1) in the
11 GiB panel use driver 620.70.10. Their seed-0 runs and the other nine
runs in that panel use 620.70.06. The capped Dense MAD vs. Dense MAD + T2
comparison therefore matches driver versions for seed 0 only. Use it as a
descriptive ranking and avoid attributing the entire timing change to T2.

## Reproduce

Install `requirements-analysis.txt` and run this command from a
checkout containing the run records above:

```bash
python scripts/tokens_vs_gpu_time.py
```

The default mode requires exactly three matching seeds per series.
It generates PDF, PNG and SVG under `report/figures/`, with the
`tokens_vs_gpu_time_points.csv` and `tokens_vs_gpu_time_rankings.csv`
tables beside this guide. The interactive cost explorer remains
`notebooks/cost_explorer.ipynb`. Its model predictions will be refreshed
with the A2 update.
