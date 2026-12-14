# Module A cost-model evaluation (available recorded runs)

These tables were reproduced with the A2 script and run records on main at
commit `3919643` (Dec 11 snapshot). The evaluation includes the 148 completed
closed-loop A100 runs available in the repository, covering 88 distinct
configurations. Of these configurations, 30 have three seeds and 58 have one.

From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/cost_model.py --gpu "NVIDIA A100-SXM4-80GB" --split-seed 42 --out-dir results/tables/cost_model/available
```

The script averages records by seed and configuration and keeps all runs
from the same configuration in one partition. It uses 44 configurations for
training and 44 for held-out testing.

- `metrics.csv` reports the held-out MAPE, R-squared, and mean Kendall tau-b
  for the cost model, total-token baseline and API-price proxy.
- `predictions.csv` contains features, measured GPU-seconds per question,
  predictions, seed counts, source run paths, and split assignments for all
  88 configurations.
- `rankings.csv` contains the per-condition topology ranking comparisons
  for 10 held-out groups, with one row for each method.

The predictions estimate cost from recorded token and cache information.
The results apply to the available A100 closed-loop runs. Regenerate the
tables when additional completed run records are available.
