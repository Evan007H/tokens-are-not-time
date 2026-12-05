# Final report working template

The final-report source is `final_main.tex`. The default `main.tex` forwards to
it, so either main document compiles the final template. Sections live in
`sections/final/`. Older midpoint sections, figures, and tables remain on disk
but are not included. The template contains headings and placeholders only.

## Open and compile

Upload this entire `report/` folder to Overleaf and select `final_main.tex` as
the main document. Use pdfLaTeX. Preserve the folder structure.

With a local TeX distribution that includes IEEEtran and the listed packages:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error final_main.tex
```

Without latexmk, run `pdflatex final_main.tex`. Once citations are added,
change `\finalreferencesfalse` to `\finalreferencestrue` in `final_main.tex`
and run pdfLaTeX, BibTeX, then pdfLaTeX twice. Until then, the template uses a
reference placeholder and compiles without an empty bibliography.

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
| `conclusion.tex` | Conclusions and limitations | Report editor + all modules |

Module letters follow the final division of work, which differs from the older
`docs/team_plan.md`. Only completed, verified findings belong in final claims.

## Part D: where to write

| File under `sections/final/parts/` | Work |
|---|---|
| `d_profile.tex` | D1 profiling capture and attribution methodology |
| `d_t3_method.tex` | D1/D2 backend and precision controls |
| `d_t3_results.tex` | D1/D2 performance, cache metrics, quality, uncertainty |
| `d_cross_platform.tex` | D3 real-L4 setup, results, and limitations |

The main sections already include these four files. Put generated figures in
`figures/` and generated LaTeX tables in `tables/`. Paths are relative to
`report/`, e.g. `\includegraphics[width=\linewidth]{figures/fig_t3_profile.pdf}`.
Use a unique `final-` label prefix for references in this draft.

Run `python3 scripts/analyze_t3.py` from the repository root for the initial
per-seed comparison and missing-run CSVs. These CSVs do not yet supply final
seed aggregation, confidence intervals, or equivalence tests.

## Before submission

- Replace bracketed placeholders with completed work and generated evidence.
- State GPU, backend, KV dtype/budget, data, question count, concurrency, N/R,
  seed count, and measurement window for each numerical comparison.
- Add verified bibliography citations; distinguish inconclusive from equivalent.
- Compile and check references, figures, and layout.
- The editor integrates the abstract/conclusion and reconciles terminology.
- Commit sources and intended figures/tables explicitly; PDFs and compiler
  intermediates are build outputs.
