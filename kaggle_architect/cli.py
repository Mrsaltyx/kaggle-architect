from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

from kaggle_architect.agents.orchestrator import Orchestrator
from kaggle_architect.config import get_settings


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaggle-architect",
        description="Kaggle Architect — Multi-agent LLM system for automated data science",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dataset",
        "-d",
        default=None,
        help="Path to a local dataset file (CSV, Excel, Parquet, JSON)",
    )
    mode.add_argument(
        "--competition",
        "-c",
        default=None,
        help="Kaggle competition slug "
        "(e.g. 'titanic', 'house-prices-advanced-regression-techniques')",
    )

    parser.add_argument(
        "--task",
        "-t",
        default=None,
        help="Description of the task to accomplish",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Override the LLM model name (e.g. GLM-5.1, GLM-4.7)",
    )
    parser.add_argument(
        "--max-retries",
        "-r",
        type=int,
        default=None,
        help="Override max self-healing retries (default: 3)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose/debug logging",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Enable interactive mode (continue chatting after execution)",
    )
    parser.add_argument(
        "--submit",
        "-s",
        action="store_true",
        help="Auto-submit predictions to Kaggle after execution",
    )
    parser.add_argument(
        "--push-kernel",
        "-k",
        action="store_true",
        help="Push code to Kaggle as a remote kernel instead of executing locally",
    )
    parser.add_argument(
        "--accelerator",
        "-a",
        default="",
        help="GPU/TPU accelerator for remote kernel (e.g. 'NvidiaTeslaP100', 'TpuV5E8')",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    _setup_logging(verbose=args.verbose)
    console = Console()

    if args.model or args.max_retries:
        if args.model:
            os.environ["ZAI_MODEL"] = args.model
        if args.max_retries:
            os.environ["MAX_RETRIES"] = str(args.max_retries)

    settings = get_settings()
    if not settings.zai_api_key and settings.provider == "zai":
        console.print(
            "[bold red]Error: ZAI_API_KEY is not set. "
            "Create a .env file or set the environment variable.[/bold red]"
        )
        return 1

    orchestrator = Orchestrator(console=console)

    if args.dataset:
        dataset_path = Path(args.dataset)
        if not dataset_path.exists():
            console.print(f"[bold red]Error: Dataset not found: {args.dataset}[/bold red]")
            return 1

        task = args.task or "Analyze this dataset and build a predictive model"
        result = orchestrator.run(
            dataset_path=str(dataset_path.resolve()),
            task=task,
        )

    elif args.competition:
        task = args.task or f"Build the best ML model for '{args.competition}'"

        if args.push_kernel:
            result = orchestrator.run_competition_kernel(
                competition=args.competition,
                task=task,
                submit=args.submit,
                accelerator=args.accelerator,
            )
        else:
            result = orchestrator.run_competition(
                competition=args.competition,
                task=task,
                submit=args.submit,
            )
    else:
        console.print("[bold red]Error: Provide --dataset or --competition[/bold red]")
        return 1

    if args.interactive and result.get("state") == "SUCCESS":
        console.print("\n[bold]Interactive mode — type your questions (or 'quit'):[/bold]")
        agent = orchestrator._agent
        while True:
            try:
                user_input = console.input("[bold cyan]> [/bold cyan]").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input:
                continue
            response = agent.think(user_input)
            if response.content:
                console.print(f"\n{response.content}\n")

    return 0 if result.get("state") == "SUCCESS" else 1


if __name__ == "__main__":
    sys.exit(main())
