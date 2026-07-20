"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path

from .config import RunConfig
from .env import load_project_env
from .openrouter import OpenRouterClient
from .scheduler import SimulationRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an OASIS language-evolution pilot.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run one experiment")
    run.add_argument("--population", type=int, default=24)
    run.add_argument("--communities", type=int, default=3)
    run.add_argument("--generations", type=int, default=10)
    run.add_argument("--trials-per-generation", type=int, default=12)
    run.add_argument("--turnover", type=float, default=0.15)
    run.add_argument("--cross-community-rate", type=float, default=0.12)
    run.add_argument("--concept-count", type=int, default=12)
    run.add_argument("--mutation-rate", type=float, default=0.08)
    run.add_argument("--message-cost", type=float, default=0.05)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--model", default=None, help="OpenRouter model ID; default reads OPENROUTER_MODEL or auto")
    run.add_argument(
        "--models",
        nargs="+",
        help="Rotate models by community; overrides --model and OPENROUTER_MODEL.",
    )
    run.add_argument("--output-root", type=Path, default=Path("outputs"))
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command != "run":
        parser.error("Unknown command")

    import os

    load_project_env()
    client = OpenRouterClient.from_environment()
    requested_models = args.models or [
        args.model or os.environ.get("OPENROUTER_MODEL", "auto")
    ]
    selected_models = tuple(client.resolve_model(model) for model in requested_models)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-s{args.seed}"
    run_directory = args.output_root / run_id
    config = RunConfig(
        population_size=args.population,
        communities=args.communities,
        generations=args.generations,
        trials_per_generation=args.trials_per_generation,
        turnover_fraction=args.turnover,
        cross_community_rate=args.cross_community_rate,
        concept_count=args.concept_count,
        mutation_rate=args.mutation_rate,
        message_cost=args.message_cost,
        seed=args.seed,
        model=selected_models[0],
        models=selected_models,
        output_root=args.output_root,
    )
    print(
        "Starting OASIS pilot with community models "
        f"{', '.join(selected_models)} in {run_directory}"
    )
    summary = asyncio.run(SimulationRunner(config, client, run_directory).run())
    print(f"Completed. Accuracy: {summary['metrics']['task_accuracy']}")
    print(f"Results: {run_directory}")
