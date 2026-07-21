# Paper source

Two documents, both self-contained (single file, `article` class, `pgfplots`
figures compiled from data — no external image files):

- **`langsim.tex`** — the concise arXiv submission (~3,500 words).
- **`report.tex`** — the full technical report (~6,200 words): detailed methods,
  explicit hypotheses with their provenance, per-run results, a threats-to-
  validity section covering the task confound and the power limitations, and
  appendices with the per-run table, a lexicon slice, and the sound-change
  chains.

The two must agree. `report.tex` is the authority on statistics; if you revise a
number, check whether `langsim.tex` repeats it.

## Building

arXiv compiles the source server-side, so local compilation is optional. To
build a PDF locally:

```bash
latexmk -pdf langsim.tex     # or: pdflatex langsim.tex (run twice)
latexmk -pdf report.tex
```

`report.tex` uses `longtable`, so it needs two passes to settle its column
widths (`latexmk` handles this).

## Filling in results

Numeric results live in `\newcommand` macros at the top of `langsim.tex` and in
the `\addplot` coordinates of the entropy figure. After running the ablation and
aggregating, regenerate them:

```bash
PYTHONPATH=src:.deps bash experiments/run_ablation.sh
PYTHONPATH=src:.deps python3 -m langsim.aggregate outputs/*s70* \
    --out experiments/aggregate.json
PYTHONPATH=src:.deps python3 paper/fill_results.py   # writes the macros + figure data
```

## Before submitting

- Replace `USERNAME` in the repository URL (title footnote) and confirm the
  author name and affiliation.
- Choose an arXiv category (suggested: `cs.CL`, cross-list `cs.MA`, `cs.AI`).
