# langsim — emergent language evolution in a society of LLM agents

`langsim` simulates the cultural evolution of a language in a society of LLM
agents communicating on [OASIS](https://github.com/camel-ai/oasis)'s Reddit-like
platform. Agents play grounded communication games (reference, direction, and
quantity) whose public messages must be built from a closed syllabary, so
English is never a valid public utterance and the models cannot fall back on
their pretraining for the public code. Communication success feeds an
energy/prestige economy; agents age, die, and are replaced by children who
inherit only a bounded sample of public examples — the iterated-learning
transmission bottleneck. The world itself drifts: referents are periodically
replaced by near neighbours, pressuring the code to drift with them. OASIS is
the diffusion medium — posts, likes, comments, follows, and its recommendation
table decide which conventions an agent sees.

Across runs the population reliably **evolves** a language — coining words,
eroding them by sound change, and letting most go extinct — but only
**converges** on a shared, above-chance code when reuse of an existing
convention is rewarded relative to coining a new form. That ablation, and the
methodology needed to measure it honestly, are written up in the accompanying
paper (`paper/`).

The result is evidence about an emergent *public* communication code, not
evidence that a pretrained model has stopped reasoning in English internally.

## Setup

Use Python 3.10 or 3.11.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
export OPENROUTER_API_KEY='your-key'
```

The key is read only at runtime. Keep it out of `.env` files that may be
committed and never pass it on the command line.

If the host Python lacks `venv`, install `python3-venv` first. For this
workspace's temporary local dependency target, use
`PYTHONNOUSERSITE=1 PYTHONPATH=src:.deps python3 -m langsim ...`; a normal
virtual environment is preferred for a persistent setup.

## Model preflight

Free OpenRouter models vary wildly in whether they can return a short
parseable answer. Every run starts by probing its candidate models and keeps
only those that pass; `models` shows the verdicts without starting a run:

```bash
.venv/bin/langsim models                 # probe the live free catalog
.venv/bin/langsim models --models google/gemma-4-26b-a4b-it:free
```

## Run an experiment

```bash
.venv/bin/langsim run --population 24 --communities 3 --epochs 20 \
    --episodes-per-epoch 18 --budget 1000
```

`--models auto` (the default) preflights the live free catalog and assigns
surviving models to communities round-robin. `--budget N` caps HTTP requests
for the session; when it runs out the run checkpoints and stops gracefully:

```bash
.venv/bin/langsim resume outputs/<run-id> --budget 1000   # continue next day
.venv/bin/langsim analyze outputs/<run-id>                # recompute linguistics
```

Flags can also come from a JSON config file (`--config experiment.json`;
flags override file values).

### Free-tier budgeting

OpenRouter caps free models **per account per day** (1000 requests/day with a
positive balance, fewer without), shared across every free model — switching
models does not buy more. The cap resets at 00:00 UTC. Every HTTP request
counts, including preflight probes and retries, so size `--budget` below the
remaining daily allowance rather than at it. A run that hits the cap stops and
checkpoints immediately instead of retrying; continue it after the reset with
`langsim resume`. A 24-agent, 20-epoch, 18-episode run needs roughly 800–1000
requests, so it fits in one day only if little else has been spent.

## Reproducing the paper

The paper's central result is an ablation: with a reuse incentive
(`novelty_cost > 0`) the population converges on a shared code; without it,
invention outruns convergence and accuracy stays at chance. Both conditions are
in `experiments/`, differing only in that one reward term.

```bash
# one condition, one seed
.venv/bin/langsim run --config experiments/reuse.json --seed 701

# the full ablation: baseline vs reuse, three seeds each
PYTHONPATH=src:.deps bash experiments/run_ablation.sh

# collapse the runs into a per-condition table with significance tests
.venv/bin/python -m langsim.aggregate outputs/*s70* --out experiments/aggregate.json
```

Accuracy is always tested against a Poisson-binomial null built from each
episode's own candidate count (reference and quantity have four candidates,
direction three), never a flat 25%.

## What a run produces

Every run directory contains:

- `report.md` — channel health, clean-channel accuracy vs chance, learning
  trajectory, mutual intelligibility between communities, semantic drift,
  a composition probe, and a dictionary of the evolved language per dialect.
- `summary.json` — configuration plus aggregate metrics.
- `events.jsonl` — one scored interaction per line (public data only).
- `ecology.jsonl` / `demography.jsonl` — drift events, deaths, and births.
- `analysis.json` — dialect lexicons, drift timeline, topographic similarity.
- `oasis.db` — OASIS posts, likes, comments, follows, recommendations, traces.
- `checkpoint.json` — enough state to `resume` across sessions.
- `preflight.json` — model probe verdicts.

No LLM raw output is persisted: only validated utterances become public data,
and channel errors (unparseable model output) are excluded from accuracy and
never stored as cultural evidence.

## Verify

```bash
.venv/bin/python -m pytest
```
