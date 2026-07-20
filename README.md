# Language evolution with OASIS

This project runs an emergent-communication experiment on OASIS's Reddit-like
social platform. Agents solve private-observation reference games. Their public
messages must use a restricted inventory of invented syllables, so English is
never a valid public utterance. Successful messages receive prestige and social
feedback; new cultural generations inherit only public examples.

The result is evidence about a public communication code, not evidence that a
pretrained model has stopped reasoning in English internally.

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

## Run a pilot

```bash
.venv/bin/langsim run --population 24 --generations 10 --trials-per-generation 12
```

`OPENROUTER_MODEL=auto` selects a text model whose current input and output
prices are both zero according to OpenRouter's live model catalog. To choose a
specific model instead:

```bash
export OPENROUTER_MODEL='provider/model:free'
.venv/bin/langsim run
```

Every run writes an OASIS SQLite database, public interaction events, and a
metric summary under `outputs/<run-id>/`. No LLM raw output is persisted: this
prevents invalid English model output from accidentally becoming public data.

## What a generation does

1. A sender sees a target meaning represented only as a numerical feature tuple.
2. It publishes a nonce-syllable utterance through OASIS.
3. A listener sees the utterance plus candidate feature tuples and chooses one.
4. Success rewards concise, valid utterances; the listener likes successful
   posts in OASIS.
5. At generation end, low-prestige members are replaced. New members receive
   sampled public examples from successful local teachers, never a global
   dictionary.

## Verify

```bash
.venv/bin/python -m pytest
```
