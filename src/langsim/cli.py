"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import RunConfig
from .env import load_project_env
from .models import build_pool, probe_model, write_preflight_report
from .openrouter import DailyQuotaExhausted, OpenRouterClient
from .scheduler import CHECKPOINT_NAME, SimulationRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an OASIS language-evolution experiment."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="start a new experiment")
    run.add_argument("--config", type=Path, help="JSON config file; flags override it")
    run.add_argument("--population", type=int, dest="population_size")
    run.add_argument("--communities", type=int)
    run.add_argument("--epochs", type=int)
    run.add_argument("--episodes-per-epoch", type=int, dest="episodes_per_epoch")
    run.add_argument("--initial-concepts", type=int, dest="initial_concepts")
    run.add_argument("--max-concepts", type=int, dest="max_concepts")
    run.add_argument("--concept-growth-every", type=int, dest="concept_growth_every")
    run.add_argument("--drift-every", type=int, dest="drift_every")
    run.add_argument("--concurrency", type=int, help="parallel LLM calls per phase")
    run.add_argument("--bottleneck", type=int)
    run.add_argument("--max-age", type=int, dest="max_age")
    run.add_argument("--cross-community-rate", type=float, dest="cross_community_rate")
    run.add_argument("--mutation-rate", type=float, dest="mutation_rate")
    run.add_argument("--message-cost", type=float, dest="message_cost")
    run.add_argument(
        "--novelty-cost",
        type=float,
        dest="novelty_cost",
        help="reuse incentive: penalty for coining a form when a convention exists (0 = off)",
    )
    run.add_argument(
        "--broadcast-conventions",
        dest="broadcast_conventions",
        action="store_true",
        default=None,
        help="show each speaker its community's shared convention board",
    )
    run.add_argument("--seed", type=int)
    run.add_argument("--budget", type=int, help="max LLM calls this session (0 = unlimited)")
    run.add_argument(
        "--models",
        nargs="+",
        help="Candidate OpenRouter model IDs, or 'auto' for the free catalog.",
    )
    run.add_argument("--output-root", type=Path, dest="output_root")

    resume = subparsers.add_parser("resume", help="continue a checkpointed run")
    resume.add_argument("run_directory", type=Path)
    resume.add_argument("--budget", type=int, help="max LLM calls this session")

    analyze = subparsers.add_parser("analyze", help="recompute linguistics for a run")
    analyze.add_argument("run_directory", type=Path)

    models = subparsers.add_parser("models", help="preflight candidate models")
    models.add_argument("--models", nargs="+", default=["auto"])
    models.add_argument("--trials", type=int, default=3)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    load_project_env()
    try:
        if args.command == "run":
            _command_run(args)
        elif args.command == "resume":
            _command_resume(args)
        elif args.command == "analyze":
            _command_analyze(args)
        elif args.command == "models":
            _command_models(args)
    except DailyQuotaExhausted as error:
        # An expected operating condition on the free tier, not a crash.
        raise SystemExit(
            f"{error}\nThe allowance resets at 00:00 UTC. Re-run then, or use "
            "`langsim resume <run-dir>` to continue an interrupted run."
        )


def _command_run(args: argparse.Namespace) -> None:
    overrides: dict[str, Any] = {
        key: value
        for key, value in vars(args).items()
        if key not in {"command", "config", "budget"} and value is not None
    }
    if "models" in overrides:
        overrides["models"] = tuple(overrides["models"])
    if args.config:
        config = RunConfig.from_file(args.config, overrides)
    else:
        config = RunConfig(**overrides)

    client = OpenRouterClient.from_environment()
    budget = args.budget if args.budget is not None else config.budget
    client.set_budget(budget or None)

    pool, results = build_pool(client, list(config.models), config.communities)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-s{config.seed}"
    run_directory = config.output_root / run_id
    write_preflight_report(run_directory, results)
    print(f"Preflighted model pool: {', '.join(pool)}")
    print(f"Run directory: {run_directory}")

    runner = SimulationRunner(config, client, run_directory, pool)
    summary = asyncio.run(runner.run())
    _print_outcome(summary, client.calls_made, run_directory)


def _command_resume(args: argparse.Namespace) -> None:
    run_directory: Path = args.run_directory
    if not (run_directory / CHECKPOINT_NAME).is_file():
        raise SystemExit(f"No {CHECKPOINT_NAME} in {run_directory}")
    checkpoint = json.loads(
        (run_directory / CHECKPOINT_NAME).read_text(encoding="utf-8")
    )
    config = RunConfig.from_json(checkpoint["config"])
    client = OpenRouterClient.from_environment()
    client.set_budget(args.budget or config.budget or None)
    # Free-model availability shifts daily, so the pool is preflighted again.
    pool, results = build_pool(client, list(config.models), config.communities)
    write_preflight_report(run_directory, results)
    print(f"Resuming after epoch {checkpoint['epoch_completed']} with pool: {', '.join(pool)}")

    runner = SimulationRunner.resume(client, run_directory, pool)
    summary = asyncio.run(runner.run())
    _print_outcome(summary, client.calls_made, run_directory)


def _command_analyze(args: argparse.Namespace) -> None:
    from .analysis import write_analysis

    result = write_analysis(args.run_directory)
    print(f"Analyzed {result['events']} events -> {args.run_directory / 'analysis.json'}")


def _command_models(args: argparse.Namespace) -> None:
    client = OpenRouterClient.from_environment()
    candidates: list[str] = []
    for entry in args.models:
        if entry.strip().lower() == "auto":
            candidates.extend(
                item.model_id
                for item in client.free_text_candidates(limit=8)
                if item.model_id not in candidates
            )
        elif entry not in candidates:
            candidates.append(entry)
    print(f"Probing {len(candidates)} candidate model(s), {args.trials} trials each:")
    for model_id in candidates:
        result = probe_model(client, model_id, trials=args.trials)
        verdict = "PASS" if result.passed else "fail"
        detail = f"{result.successes}/{result.conclusive} measured"
        if result.transport_errors:
            detail += f", {result.transport_errors} unreachable"
        print(f"  [{verdict}] {model_id} ({detail})")


def _print_outcome(summary: dict[str, Any], calls: int, run_directory: Path) -> None:
    metrics = summary["metrics"]
    if summary.get("stopped_early"):
        reason = summary.get("stop_reason")
        if reason == "daily_quota_exhausted":
            print(
                "Stopped: OpenRouter's daily free-model allowance is spent. "
                "It resets at 00:00 UTC; then `langsim resume` continues this run."
            )
        elif reason == "channel_saturated":
            print(
                "Stopped: the model pool kept failing back to back (likely a "
                "daily quota, not a transient rate limit). Checkpointed for "
                "`langsim resume` once the quota resets."
            )
        else:
            print("Budget exhausted; run checkpointed for `langsim resume`.")
    print(
        f"Interactions: {metrics['interactions']}  "
        f"clean-channel: {metrics['clean_channel_rate']}  "
        f"accuracy(clean): {metrics['accuracy_clean']}  "
        f"chance: {metrics['chance_baseline']}"
    )
    print(f"LLM calls this session: {calls}")
    print(f"Results: {run_directory}")
