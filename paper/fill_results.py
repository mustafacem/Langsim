"""Fill the paper's result macros and entropy figure from the ablation runs.

Rewrites the block between the `% ---- result macros` marker and the
`\\title` line in paper/langsim.tex, and the two `\\addplot coordinates`
series of the naming-entropy figure, from experiments/aggregate.json plus the
per-epoch naming entropy computed directly from each run's events.

Idempotent: safe to run repeatedly. Run after langsim.aggregate.
"""

from __future__ import annotations

import glob
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "paper" / "langsim.tex"
AGG = ROOT / "experiments" / "aggregate.json"


def _pct(x: float | None) -> str:
    return "TBD" if x is None else f"{100 * x:.1f}\\%"


def _num(x: float | None, digits: int = 1) -> str:
    return "TBD" if x is None else f"{x:.{digits}f}"


def _epoch_entropy(run: Path) -> list[tuple[int, float]]:
    events = [
        json.loads(line)
        for line in (run / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    out: list[tuple[int, float]] = []
    for epoch in sorted({e["epoch"] for e in events}):
        by_meaning: dict[str, Counter] = {}
        for e in events:
            if e["epoch"] == epoch and e.get("clean_channel") and e.get("utterance"):
                by_meaning.setdefault(e["meaning"], Counter())[e["utterance"]] += 1
        entropies = []
        for forms in by_meaning.values():
            total = sum(forms.values())
            if total >= 2:
                entropies.append(
                    -sum((c / total) * math.log2(c / total) for c in forms.values())
                )
        if entropies:
            out.append((epoch, sum(entropies) / len(entropies)))
    return out


def _mean_series(runs: list[Path], every: int = 5) -> str:
    series: dict[int, list[float]] = {}
    for run in runs:
        for epoch, value in _epoch_entropy(run):
            series.setdefault(epoch, []).append(value)
    coords = []
    for epoch in sorted(series):
        if epoch % every == 0 or epoch == max(series):
            mean = sum(series[epoch]) / len(series[epoch])
            coords.append(f"({epoch},{mean:.2f})")
    return "".join(coords)


def main() -> None:
    agg = json.loads(AGG.read_text())
    cond = agg["conditions"]
    base = cond.get("baseline", {})
    reuse = cond.get("reuse", {})
    bcast = cond.get("broadcast", {})

    def g(block: dict, key: str) -> float | None:
        return (block.get(key) or {}).get("mean")

    def sd(block: dict, key: str) -> float | None:
        return (block.get(key) or {}).get("std")

    macros = {
        "baseAcc": _pct(g(base, "accuracy")),
        "baseAccSd": _num((base.get("accuracy") or {}).get("std", 0) and
                          (base["accuracy"]["std"] * 100)),
        "baseChance": _pct(next((r["chance"] for r in agg["runs"]
                                 if not r["novelty_cost"]), None)),
        "baseEntropy": _num(g(base, "naming_entropy")),
        "baseEntropySd": _num((base.get("naming_entropy") or {}).get("std")),
        "baseNovelty": _pct(g(base, "novelty_rate")),
        "baseFormsEver": _num(g(base, "forms_ever"), 0),
        "baseFormsLiving": _num(g(base, "forms_living"), 0),
        "reuseAcc": _pct(g(reuse, "accuracy")),
        "reuseAccSd": _num((reuse.get("accuracy") or {}).get("std", 0) and
                           (reuse["accuracy"]["std"] * 100)),
        "reuseEntropy": _num(g(reuse, "naming_entropy")),
        "reuseEntropySd": _num((reuse.get("naming_entropy") or {}).get("std")),
        "reuseNovelty": _pct(g(reuse, "novelty_rate")),
        "reuseFormsEver": _num(g(reuse, "forms_ever"), 0),
        "reuseFormsLiving": _num(g(reuse, "forms_living"), 0),
        "bcastAcc": _pct(g(bcast, "accuracy")),
        "bcastAccSd": _num(((bcast.get("accuracy") or {}).get("std") or 0) * 100),
        "bcastEntropy": _num(g(bcast, "naming_entropy")),
        "bcastEntropySd": _num(sd(bcast, "naming_entropy")),
        "bcastNovelty": _pct(g(bcast, "novelty_rate")),
        "bcastModal": _num(g(bcast, "modal_share"), 2),
        "bcastFormsEver": _num(g(bcast, "forms_ever"), 0),
        "bcastFormsLiving": _num(g(bcast, "forms_living"), 0),
        "speakerValid": _pct(g(base, "speaker_valid_rate")),
        "zipfR": _num(g(base, "zipf_r"), 2),
    }

    tex = TEX.read_text()
    for name, value in macros.items():
        tex = re.sub(
            rf"(\\newcommand{{\\{name}}}{{).*?(}})",
            lambda m, v=value: m.group(1) + v + m.group(2),
            tex,
            count=1,
        )

    for legend in ("baseline", "reuse", "broadcast"):
        runs = [Path(r) for r in _run_dirs() if _label(r) == legend]
        if runs:
            tex = _replace_series(tex, legend, _mean_series(runs))

    TEX.write_text(tex)
    print("filled paper macros:")
    for name, value in macros.items():
        print(f"  {name}: {value}")


def _replace_series(tex: str, legend: str, coords: str) -> str:
    # Replace the coordinates block immediately preceding \addlegendentry{legend}.
    pattern = re.compile(
        r"(\\addplot\[[^\]]*\] coordinates \{)[^}]*(\}\s*\n\s*\\addlegendentry\{"
        + re.escape(legend) + r"\})"
    )
    return pattern.sub(lambda m: m.group(1) + "\n  " + coords + "\n" + m.group(2), tex, count=1)


def _run_dirs() -> list[str]:
    return sorted(glob.glob(str(ROOT / "outputs" / "*s70*")))


def _label(run: str) -> str:
    summary = Path(run) / "summary.json"
    if not summary.is_file():
        return "baseline"
    config = json.loads(summary.read_text())["config"]
    if config.get("broadcast_conventions"):
        return "broadcast"
    if config.get("novelty_cost", 0.0):
        return "reuse"
    return "baseline"


if __name__ == "__main__":
    main()
