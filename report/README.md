# Final report working template

The final-report source is `final_main.tex`. The default `main.tex` forwards to
it, so either main document compiles the final template. Sections live in
`sections/final/`. Older midpoint sections, figures, and tables remain on disk
but are not included. The main text ends at the conclusion. References and appendices follow. Confirm the disclosure in Appendix A against the team README before submission.

## Open and compile

Upload this entire `report/` folder to Overleaf and select `final_main.tex` as
the main document. Use pdfLaTeX. Preserve the folder structure.

With a local TeX distribution that includes IEEEtran and the listed packages:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error final_main.tex
```

Without latexmk, run pdfLaTeX, BibTeX on `final_main`, then pdfLaTeX twice.

Replace gray bracketed placeholders with final text. IEEEtran controls fonts,
abstract style, columns, and headings; do not manually enlarge the abstract.

## Section ownership

| File under `sections/final/` | Content | Owner |
|---|---|---|
| `abstract.tex` | Abstract | Report editor |
| `introduction.tex` | Motivation, related work, contributions | Report editor |
| `model_data.tex` | Model, datasets, topologies | B |
| `profiling.tex` | Platforms, load, profiling, statistics, tracking | D / B / A |
| `tuning.tex` | T1, T2, T3 methodology | E / C / D |
| `results.tex` | Results from all modules | A / E / C / D / B |
| `discussion.tex` | Interpretation, limitations and future work | Report editor + all modules |
| `appendices.tex` | Disclosure, supplemental methods, figures and tables | All modules |
| `conclusion.tex` | Conclusions | Report editor + all modules |

Module letters follow the final division of work, which differs from the older
`docs/team_plan.md`. Only completed, verified findings belong in final claims.

## Part E files

The T1 subsection in `tuning.tex` includes `parts/e12_method.tex`.
The T1 subsection in `results.tex` includes `parts/e1_results.tex` and
`parts/e2_results.tex`, followed by the independent E3 timeline.
All three E1/E2 snippets are under `sections/final/`.

| Analysis | Figures under `figures/` | Generated input under `tables/` |
|---|---|---|
| [E1](../docs/e1_scaling.md) | `e1_scaling.pdf`, `e1_phases.pdf` | `e1_scaling.tex` |
| [E2](../docs/e2_quorum.md) | `e2_quorum.pdf` | `e2_quorum.tex` |

Each table defines LaTeX commands for measurements quoted in its results
paragraphs. Regenerate the figures and table together. If integrating into
an older Overleaf copy, remove the previous conditional E2 figure and
table block and keep each input exactly once.

## Part D files

The task number appears in the filenames. Keep the original suite IDs in YAML
and under results/runs/ so the runner can reuse existing records.

| Task | Config in configs/ | Run directory under results/runs/ | Report files under sections/final/parts/ |
|---|---|---|---|
| D1 | final_d1_t3_profile.yaml | final_t3_profile/ | d1_profile.tex, d1_profile_results.tex |
| D2 | midterm_fp8kv.yaml (shared) | midterm_fp8kv/ | d2_kv_method.tex, d2_kv_results.tex |
| D3 | final_d3_l4_throughput.yaml, final_d3_l4_latency.yaml | final_t3_l4_throughput/, final_t3_l4_latency/ | d3_cross_platform.tex |
| D4 | final_d4_l4_fp8.yaml | final_t3_l4_fp8/ | d4_l4_fp8.tex |

Run `python scripts/plot_part_d.py` from the repository root after the paired analysis to regenerate the four plots in `parts/d_figures.tex`. The appendix includes both figure pairs.

Use configs/final_d3_l4_smoke.yaml for setup checks only. D1 uses
results/tables/final_t3_profile/nsys_summary.json. The top-level Nsight
summary covers the midpoint. For D2, run python3 scripts/analyze_d2.py
from the repository root to regenerate results/tables/d2_pairs.csv and
results/tables/d2_missing_runs.csv. Keep driver mismatches separate in
the analysis. Pair D4 with the FlashInfer BF16 subset of D3 throughput.

Place generated figures in report/figures/ and LaTeX tables in report/tables/.
Use unique final- labels for references.

## Before submission

- Replace bracketed placeholders with completed work and generated evidence.
- State GPU, backend, KV dtype/budget, data, question count, concurrency, N/R,
  seed count, and measurement window for each numerical comparison.
- Add verified bibliography citations; distinguish inconclusive from equivalent.
- Compile and check references, figures, and layout.
- The editor integrates the abstract/conclusion and reconciles terminology.
- Commit sources and intended figures/tables explicitly; PDFs and compiler
  intermediates are build outputs.
