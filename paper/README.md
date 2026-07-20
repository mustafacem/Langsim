# Paper source

`langsim.tex` is a self-contained arXiv submission (single file, `article`
class, `pgfplots` figures compiled from data — no external image files).

## Building

arXiv compiles the source server-side, so local compilation is optional. To
build a PDF locally:

```bash
latexmk -pdf langsim.tex     # or: pdflatex langsim.tex (run twice)
```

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
