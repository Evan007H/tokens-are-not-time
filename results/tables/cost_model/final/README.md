# A2 final A100 evaluation

Inputs are the run records committed on main at
`fdf32e7f013bbd84fae81fec331f1c24f1ab3371`. This evaluation uses 352
A100-SXM4-80GB closed-loop runs across 124 configurations. Of these,
114 configurations have three seeds and 10 have one. It excludes open-loop,
smoke, profiling and non-A100 runs. The target is full-run GPU seconds per
completed question, and the decode-context feature is computed from the
recorded calls. Configuration and condition groups stay together in the
split, with 62 configurations for training and 62 held out (split seed 42).

| Method | Held-out MAPE | Held-out R² | Mean Kendall τ-b |
| --- | ---: | ---: | ---: |
| GPU time cost model | 45.88% | 0.9364 | 1.000 |
| Total tokens | 172.11% | 0.1888 | 1.000 |
| API-price proxy | 171.26% | 0.1733 | 1.000 |

The model reduces absolute percentage error by 73.3% relative to the token
baseline and 73.2% relative to the API-price proxy. The three methods tie
on mean Kendall τ-b over the 16 eligible held-out ranking groups.
The groups compare topologies at matched settings and cover a subset of
the broader comparisons in the A3 figure. The expanded dataset and
held-out split differ from the historical snapshot under `available/`.

## Reproduce

Run in a checkout containing the source records, after installing
`requirements-analysis.txt`:

```bash
python scripts/cost_model.py --gpu "NVIDIA A100-SXM4-80GB" --split-seed 42 \
  --out-dir results/tables/cost_model/final
```

`metrics.csv` records held-out scores. `predictions.csv` records the
train/test assignments, per-configuration results and source run paths.
`rankings.csv` records the within-condition ranking evaluations. To explore
this snapshot in `notebooks/cost_explorer.ipynb`, set
`prediction_snapshot = "final"` in the first code cell. The notebook's
default mode still reads `results/tables/cost_model/predictions.csv`.
