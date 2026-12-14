# Module A paired statistics (available recorded runs)

These results use the run records currently committed on main (the Dec 11
snapshot). The comparison list contains every eligible three-seed T1, T2
and FlashInfer pair identified in those records with the updated A1 backend
matching logic.

| Family | Matched comparisons |
| --- | ---: |
| T1 | 8 |
| T2 | 4 |
| FlashInfer | 5 |
| FP8 | 0 |

Each pair shares the same three seed IDs and question IDs. Differences are
computed as variant minus baseline. FI denotes FlashInfer and FA2 denotes
the FlashAttention backend. Other conditions are recorded in the comparison
manifest and summary CSV.

These tables were generated with the A1 backend-matching implementation on
main at commit `3919643`. Update an older feature branch from main before
regenerating the tables.

From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/stats.py results/tables/stats/available/comparisons.csv --margin-pp 3 --out-dir results/tables/stats/available
```

The outputs use 10,000 bootstrap draws with RNG seed 0. Accuracy and its
confidence intervals are fractions. The TOST columns use an illustrative
margin of +/-3 percentage points, as in the README example and the E2
experiment plan. Interpret formal equivalence only using the margin
prespecified for the relevant experiment.

The six generated files contain 85 metric rows, 17 pooled accuracy rows
and 51 seed-level exact McNemar rows. Holm adjustments are calculated
separately for each optimization family within this comparison list.
Regenerate the full family tables when additional matched runs are
available. FP8 comparisons still lack three matching seeds in these
committed records.
