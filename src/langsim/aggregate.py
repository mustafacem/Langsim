"""Aggregate metrics across runs into a per-condition summary.

Reads a set of run directories, groups them by their `novelty_cost` (the
ablation variable), and reports mean +/- standard deviation of the headline
metrics per condition, plus a Poisson-binomial significance test of accuracy
against each run's own blended chance baseline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


def _condition_label(config: dict[str, Any]) -> str:
    """Name the ablation condition from its two knobs.

    baseline: no reuse incentive. reuse: reuse rewarded via the ecology only.
    broadcast: reuse rewarded and the community convention shown to speakers.
    """
    if config.get("broadcast_conventions"):
        return "broadcast"
    if config.get("novelty_cost", 0.0):
        return "reuse"
    return "baseline"


def _load_events(run: Path) -> list[dict[str, Any]]:
    path = run / "events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def accuracy_test(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Observed successes vs a Poisson-binomial null of per-episode chance."""
    clean = [e for e in events if e.get("clean_channel")]
    if not clean:
        return {"n": 0, "accuracy": None, "chance": None, "z": None, "p": None}
    successes = sum(e["success"] for e in clean)
    mu = sum(e["chance"] for e in clean)
    var = sum(e["chance"] * (1 - e["chance"]) for e in clean)
    z = (successes - mu) / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return {
        "n": len(clean),
        "accuracy": round(successes / len(clean), 4),
        "chance": round(mu / len(clean), 4),
        "z": round(z, 3),
        "p": round(p, 5),
    }


def run_row(run: Path) -> dict[str, Any]:
    summary = json.loads((run / "summary.json").read_text())
    config, metrics = summary["config"], summary["metrics"]
    events = _load_events(run)
    test = accuracy_test(events)
    convergence = metrics.get("convergence", {})
    evolution = {}
    evo_path = run / "evolution.json"
    if evo_path.is_file():
        evolution = json.loads(evo_path.read_text()).get("summary", {})
    return {
        "run": run.name,
        "seed": config["seed"],
        "novelty_cost": config.get("novelty_cost", 0.0),
        "broadcast": config.get("broadcast_conventions", False),
        "condition": _condition_label(config),
        "accuracy": test["accuracy"],
        "chance": test["chance"],
        "z": test["z"],
        "p": test["p"],
        "n_clean": test["n"],
        "clean_channel_rate": metrics["clean_channel_rate"],
        "speaker_valid_rate": metrics["speaker_valid_rate"],
        "naming_entropy": convergence.get("mean_naming_entropy"),
        "modal_share": convergence.get("mean_modal_share"),
        "novelty_rate": metrics.get("novelty_rate"),
        "forms_ever": evolution.get("forms_ever"),
        "forms_living": evolution.get("forms_living"),
        "mean_syllables_per_word": evolution.get("mean_syllables_per_word"),
        "zipf_r": metrics.get("zipf_frequency_length_r"),
        "max_meanings_per_form": (metrics.get("ambiguity") or {}).get("max_meanings_per_form"),
    }


_AGG_KEYS = (
    "accuracy", "z", "clean_channel_rate", "speaker_valid_rate",
    "naming_entropy", "modal_share", "novelty_rate",
    "forms_ever", "forms_living", "zipf_r",
)

assert "modal_share" in _AGG_KEYS  # used by paper/fill_results.py


def _mean_std(values: list[float]) -> dict[str, float | None]:
    clean = [v for v in values if isinstance(v, (int, float))]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(mean(clean), 4),
        "std": round(pstdev(clean), 4) if len(clean) > 1 else 0.0,
        "n": len(clean),
    }


def aggregate(run_dirs: list[Path]) -> dict[str, Any]:
    rows = [run_row(run) for run in run_dirs if (run / "summary.json").is_file()]
    conditions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        conditions.setdefault(row["condition"], []).append(row)
    per_condition = {
        label: {
            "runs": len(group),
            "seeds": sorted(r["seed"] for r in group),
            **{key: _mean_std([r[key] for r in group]) for key in _AGG_KEYS},
        }
        for label, group in conditions.items()
    }
    return {"runs": rows, "conditions": per_condition}


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Aggregate ablation runs.")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("experiments/aggregate.json"))
    args = parser.parse_args(argv)
    result = aggregate(args.run_dirs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    for label, stats in sorted(result["conditions"].items()):
        acc, ent, nov = stats["accuracy"], stats["naming_entropy"], stats["novelty_rate"]
        print(
            f"{label:>9}  runs={stats['runs']}  "
            f"acc={acc['mean']}±{acc['std']}  "
            f"naming_entropy={ent['mean']}±{ent['std']}  "
            f"novelty_rate={nov['mean']}"
        )
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
