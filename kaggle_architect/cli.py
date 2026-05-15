from __future__ import annotations

import argparse
import getpass
import logging
import os
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.logging import RichHandler

from kaggle_architect.agents.orchestrator import Orchestrator
from kaggle_architect.config import env_path, get_settings
from kaggle_architect.config_store import ensure_env_file, read_env_file, write_env_file


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


_RUN_FLAG_HINTS = {"--dataset", "-d", "--competition", "-c"}


def _normalize_argv(argv: list[str]) -> list[str]:
    if not argv:
        return argv

    if argv[0] in {
        "home",
        "bootstrap",
        "run",
        "config",
        "setup",
        "doctor",
        "init",
        "model",
        "kaggle",
    }:
        return argv

    if any(flag in argv for flag in _RUN_FLAG_HINTS):
        return ["run", *argv]

    return argv


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


def _persist_updates(updates: dict[str, Any]) -> Path:
    path = write_env_file(updates)
    os.environ.update({key: str(value) for key, value in updates.items() if value is not None})
    get_settings.cache_clear()
    return path


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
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
        help=(
            "Kaggle competition slug (e.g. 'titanic', "
            "'house-prices-advanced-regression-techniques')"
        ),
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


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        choices=("zai", "ollama"),
        default=None,
        help="Provider LLM à utiliser",
    )
    parser.add_argument("--api-key", default=None, help="Clé API Z.ai/LLM à enregistrer")
    parser.add_argument("--base-url", default=None, help="Base URL du provider LLM")
    parser.add_argument("--model", default=None, help="Nom du modèle LLM")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Nombre de retries self-healing",
    )
    parser.add_argument("--max-ram-mb", type=int, default=None, help="RAM maximale pour l'analyse")
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Nombre de lignes d'échantillonnage",
    )
    parser.add_argument(
        "--exec-timeout-seconds",
        type=int,
        default=None,
        help="Timeout d'exécution Python",
    )
    parser.add_argument("--temperature", type=float, default=None, help="Température LLM")
    parser.add_argument("--max-tokens", type=int, default=None, help="Nombre max de tokens")
    parser.add_argument("--kaggle-username", default=None, help="Nom d'utilisateur Kaggle")
    parser.add_argument("--kaggle-key", default=None, help="Clé API Kaggle")
    parser.add_argument(
        "--kaggle-data-dir",
        default=None,
        help="Répertoire local des données Kaggle",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaggle-architect",
        description=(
            "Kaggle Architect — CLI multi-agent pour analyser des datasets Kaggle, "
            "générer du code et gérer les compétitions."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "Exemples rapides:\n"
            "  kaggle-architect bootstrap\n"
            "  kaggle-architect home\n"
            "  kaggle-architect model set GLM-4.7\n"
            "  kaggle-architect kaggle set mon_user ma_cle ./kaggle_data\n"
            "  kaggle-architect run --dataset titanic_sample.csv\n"
            "  kaggle-architect run --competition titanic --submit\n"
            "  kaggle-architect config show\n"
        ),
    )

    subparsers = parser.add_subparsers(dest="command")

    home_parser = subparsers.add_parser(
        "home",
        help="Afficher l'écran d'accueil avec les commandes rapides",
        formatter_class=_HelpFormatter,
    )
    home_parser.set_defaults(handler=_handle_home)

    bootstrap_parser = subparsers.add_parser(
        "bootstrap",
        help="Installer, configurer puis vérifier le projet en une seule fois",
        formatter_class=_HelpFormatter,
    )
    bootstrap_parser.set_defaults(handler=_handle_bootstrap)

    run_parser = subparsers.add_parser(
        "run",
        help="Analyser un dataset local ou une compétition Kaggle",
        formatter_class=_HelpFormatter,
    )
    _add_run_arguments(run_parser)
    run_parser.set_defaults(handler=_handle_run)

    setup_parser = subparsers.add_parser(
        "setup",
        help="Lancer l'assistant de configuration guidé",
        formatter_class=_HelpFormatter,
    )
    setup_parser.set_defaults(handler=_handle_setup)

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Vérifier la configuration et les prérequis",
        formatter_class=_HelpFormatter,
    )
    doctor_parser.set_defaults(handler=_handle_doctor)

    init_parser = subparsers.add_parser(
        "init",
        help="Créer `.env` depuis `.env.example` si nécessaire",
        formatter_class=_HelpFormatter,
    )
    init_parser.set_defaults(handler=_handle_init)

    model_parser = subparsers.add_parser(
        "model",
        help="Gérer le modèle LLM avec des sous-commandes simples",
        formatter_class=_HelpFormatter,
    )
    model_subparsers = model_parser.add_subparsers(dest="model_command")

    model_show = model_subparsers.add_parser(
        "show",
        help="Afficher la configuration du modèle",
        formatter_class=_HelpFormatter,
    )
    model_show.set_defaults(handler=_handle_model_show)

    model_set = model_subparsers.add_parser(
        "set",
        help="Définir le nom du modèle LLM",
        formatter_class=_HelpFormatter,
    )
    model_set.add_argument("name", help="Nom du modèle LLM à enregistrer")
    model_set.set_defaults(handler=_handle_model_set)

    model_provider = model_subparsers.add_parser(
        "provider",
        help="Forcer le provider LLM",
        formatter_class=_HelpFormatter,
    )
    model_provider.add_argument("name", choices=("zai", "ollama"), help="Provider à utiliser")
    model_provider.set_defaults(handler=_handle_model_provider)

    kaggle_parser = subparsers.add_parser(
        "kaggle",
        help="Gérer les identifiants Kaggle avec des sous-commandes simples",
        formatter_class=_HelpFormatter,
    )
    kaggle_subparsers = kaggle_parser.add_subparsers(dest="kaggle_command")

    kaggle_show = kaggle_subparsers.add_parser(
        "show",
        help="Afficher la configuration Kaggle",
        formatter_class=_HelpFormatter,
    )
    kaggle_show.set_defaults(handler=_handle_kaggle_show)

    kaggle_set = kaggle_subparsers.add_parser(
        "set",
        help="Définir username, clé et répertoire de données Kaggle",
        formatter_class=_HelpFormatter,
    )
    kaggle_set.add_argument("username", help="Nom d'utilisateur Kaggle")
    kaggle_set.add_argument("key", help="Clé API Kaggle")
    kaggle_set.add_argument("data_dir", help="Répertoire local des données Kaggle")
    kaggle_set.set_defaults(handler=_handle_kaggle_set)

    config_parser = subparsers.add_parser(
        "config",
        help="Lire ou modifier la configuration persistée",
        formatter_class=_HelpFormatter,
    )
    config_subparsers = config_parser.add_subparsers(dest="config_command")

    config_show = config_subparsers.add_parser(
        "show",
        help="Afficher la configuration courante",
        formatter_class=_HelpFormatter,
    )
    config_show.set_defaults(handler=_handle_config_show)

    config_set = config_subparsers.add_parser(
        "set",
        help="Modifier une ou plusieurs valeurs du `.env`",
        formatter_class=_HelpFormatter,
    )
    _add_config_arguments(config_set)
    config_set.set_defaults(handler=_handle_config_set)

    config_wizard = config_subparsers.add_parser(
        "wizard",
        help="Assistant interactif de configuration",
        formatter_class=_HelpFormatter,
    )
    config_wizard.set_defaults(handler=_handle_setup)

    return parser


def _coerce_non_empty(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value == "":
        return None
    return str(value)


def _build_config_updates(args: argparse.Namespace) -> dict[str, str]:
    field_map = {
        "LLM_PROVIDER": args.provider,
        "ZAI_API_KEY": args.api_key,
        "ZAI_BASE_URL": args.base_url,
        "ZAI_MODEL": args.model,
        "MAX_RETRIES": args.max_retries,
        "MAX_RAM_MB": args.max_ram_mb,
        "SAMPLE_ROWS": args.sample_rows,
        "EXEC_TIMEOUT_SECONDS": args.exec_timeout_seconds,
        "TEMPERATURE": args.temperature,
        "MAX_TOKENS": args.max_tokens,
        "KAGGLE_USERNAME": args.kaggle_username,
        "KAGGLE_KEY": args.kaggle_key,
        "KAGGLE_DATA_DIR": args.kaggle_data_dir,
    }

    updates: dict[str, str] = {}
    for key, value in field_map.items():
        coerced = _coerce_non_empty(value)
        if coerced is not None:
            updates[key] = coerced
    return updates


def _build_model_updates(name: str | None = None, provider: str | None = None) -> dict[str, str]:
    updates: dict[str, str] = {}
    if name is not None:
        updates["ZAI_MODEL"] = name
    if provider is not None:
        updates["LLM_PROVIDER"] = provider
    return updates


def _build_kaggle_updates(username: str, key: str, data_dir: str) -> dict[str, str]:
    return {
        "KAGGLE_USERNAME": username,
        "KAGGLE_KEY": key,
        "KAGGLE_DATA_DIR": data_dir,
    }


def _apply_runtime_overrides(args: argparse.Namespace) -> None:
    overrides: dict[str, str] = {}
    if args.model is not None:
        overrides["ZAI_MODEL"] = str(args.model)
    if args.max_retries is not None:
        overrides["MAX_RETRIES"] = str(args.max_retries)
    if overrides:
        os.environ.update(overrides)
        get_settings.cache_clear()


def _print_welcome(console: Console) -> None:
    settings = get_settings()
    console.rule("[bold blue]Kaggle Architect[/bold blue]")
    console.print(
        "[bold]CLI clé en main pour Kaggle[/bold]\n"
        f"Provider: [cyan]{settings.provider}[/cyan] | "
        f"Modèle: [cyan]{settings.zai_model}[/cyan]"
    )
    console.print("\n[bold]Commandes rapides:[/bold]")
    for line in [
        "kaggle-architect bootstrap",
        "kaggle-architect home",
        "kaggle-architect model show",
        "kaggle-architect model set GLM-4.7",
        "kaggle-architect kaggle show",
        "kaggle-architect kaggle set user key ./kaggle_data",
        "kaggle-architect run --dataset titanic_sample.csv",
        "kaggle-architect doctor",
    ]:
        console.print(f"  [cyan]{line}[/cyan]")


def _print_quick_start(console: Console) -> None:
    console.print("\n[bold]Raccourcis utiles:[/bold]")
    for line in [
        "kaggle-architect home",
        "kaggle-architect bootstrap",
        "kaggle-architect model set GLM-4.7",
        "kaggle-architect kaggle set mon_user ma_cle ./kaggle_data",
        "kaggle-architect run --dataset titanic_sample.csv",
        "kaggle-architect doctor",
    ]:
        console.print(f"  [cyan]{line}[/cyan]")


def _print_bootstrap_step(console: Console, label: str) -> None:
    console.print(f"[bold magenta]{label}[/bold magenta]")


def _prompt_text(console: Console, label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = console.input(f"{label}{suffix}: ").strip()
    return value or default


def _prompt_secret(label: str, default: str = "") -> str:
    suffix = " [set]" if default else ""
    value = getpass.getpass(f"{label}{suffix}: ").strip()
    return value or default


def _handle_home(args: argparse.Namespace, console: Console) -> int:
    _print_welcome(console)
    return 0


def _handle_bootstrap(args: argparse.Namespace, console: Console) -> int:
    _print_bootstrap_step(console, "[1/3] Préparation de l'environnement")
    path = ensure_env_file()
    console.print(f"  .env: {path}")

    _print_bootstrap_step(console, "[2/3] Configuration guidée")
    rc_setup = _handle_setup(args, console)
    if rc_setup != 0:
        return rc_setup

    _print_bootstrap_step(console, "[3/3] Vérification finale")
    rc_doctor = _handle_doctor(args, console)
    if rc_doctor == 0:
        _print_welcome(console)
    return rc_doctor


def _handle_setup(args: argparse.Namespace, console: Console) -> int:
    settings = get_settings()
    console.print("[bold blue]Configuration interactive de Kaggle Architect[/bold blue]")
    console.print("Laissez vide pour conserver la valeur actuelle.\n")

    provider = _prompt_text(console, "Provider LLM (zai/ollama)", settings.provider)
    base_url = _prompt_text(console, "Base URL LLM", settings.zai_base_url)
    model = _prompt_text(console, "Modèle LLM", settings.zai_model)
    api_key = _prompt_secret("Clé API LLM/Z.ai", settings.zai_api_key)
    max_retries = _prompt_text(console, "Max retries self-healing", str(settings.max_retries))
    max_ram_mb = _prompt_text(console, "Mémoire max (MB)", str(settings.max_ram_mb))
    sample_rows = _prompt_text(console, "Lignes d'échantillon", str(settings.sample_rows))
    exec_timeout = _prompt_text(
        console,
        "Timeout d'exécution (s)",
        str(settings.exec_timeout_seconds),
    )
    temperature = _prompt_text(console, "Température LLM", str(settings.temperature))
    max_tokens = _prompt_text(console, "Max tokens", str(settings.max_tokens))
    kaggle_username = _prompt_text(console, "Kaggle username", settings.kaggle_username)
    kaggle_key = _prompt_secret("Kaggle API key", settings.kaggle_key)
    kaggle_data_dir = _prompt_text(console, "Kaggle data dir", settings.kaggle_data_dir)

    updates = {
        "LLM_PROVIDER": provider,
        "ZAI_API_KEY": api_key,
        "ZAI_BASE_URL": base_url,
        "ZAI_MODEL": model,
        "MAX_RETRIES": max_retries,
        "MAX_RAM_MB": max_ram_mb,
        "SAMPLE_ROWS": sample_rows,
        "EXEC_TIMEOUT_SECONDS": exec_timeout,
        "TEMPERATURE": temperature,
        "MAX_TOKENS": max_tokens,
        "KAGGLE_USERNAME": kaggle_username,
        "KAGGLE_KEY": kaggle_key,
        "KAGGLE_DATA_DIR": kaggle_data_dir,
    }

    path = _persist_updates(updates)

    console.print(f"\n[bold green]Configuration enregistrée dans {path}[/bold green]")
    _print_quick_start(console)
    return 0


def _handle_model_show(args: argparse.Namespace, console: Console) -> int:
    settings = get_settings()
    console.print("[bold blue]Configuration modèle[/bold blue]")
    console.print(f"  Provider: {settings.provider}")
    console.print(f"  Provider explicite: {settings.llm_provider or 'auto'}")
    console.print(f"  Modèle: {settings.zai_model}")
    console.print(f"  Base URL: {settings.zai_base_url}")
    return 0


def _handle_model_set(args: argparse.Namespace, console: Console) -> int:
    path = _persist_updates(_build_model_updates(name=args.name))
    console.print(f"[bold green]Modèle enregistré dans {path}[/bold green]")
    return 0


def _handle_model_provider(args: argparse.Namespace, console: Console) -> int:
    path = _persist_updates(_build_model_updates(provider=args.name))
    console.print(f"[bold green]Provider enregistré dans {path}[/bold green]")
    return 0


def _handle_kaggle_show(args: argparse.Namespace, console: Console) -> int:
    settings = get_settings()
    console.print("[bold blue]Configuration Kaggle[/bold blue]")
    console.print(f"  Username: {settings.kaggle_username or 'missing'}")
    console.print(f"  Key: {'set' if settings.kaggle_key else 'missing'}")
    console.print(f"  Data dir: {settings.kaggle_data_dir}")
    return 0


def _handle_kaggle_set(args: argparse.Namespace, console: Console) -> int:
    path = _persist_updates(_build_kaggle_updates(args.username, args.key, args.data_dir))
    console.print(f"[bold green]Configuration Kaggle enregistrée dans {path}[/bold green]")
    return 0


def _handle_config_set(args: argparse.Namespace, console: Console) -> int:
    updates = _build_config_updates(args)
    if not updates:
        console.print("[bold yellow]Aucune valeur à enregistrer.[/bold yellow]")
        console.print(
            "Utilisez `kaggle-architect config wizard` "
            "pour une configuration interactive."
        )
        return 0

    path = _persist_updates(updates)

    console.print(f"[bold green]Configuration mise à jour dans {path}[/bold green]")
    return 0


def _handle_config_show(args: argparse.Namespace, console: Console) -> int:
    settings = get_settings()
    env_file = env_path()
    file_values = read_env_file(env_file)

    console.print("[bold blue]Configuration courante[/bold blue]")
    env_status = "(existe)" if env_file.exists() else "(absent)"
    console.print(f"  [bold]Fichier .env:[/bold] {env_file} {env_status}")
    console.print(f"  [bold]Provider actif:[/bold] {settings.provider}")
    console.print(f"  [bold]Provider explicite:[/bold] {settings.llm_provider or 'auto'}")
    console.print(f"  [bold]Modèle:[/bold] {settings.zai_model}")
    console.print(f"  [bold]Base URL:[/bold] {settings.zai_base_url}")
    console.print(f"  [bold]Clé LLM:[/bold] {'set' if settings.zai_api_key else 'missing'}")
    console.print(f"  [bold]Max retries:[/bold] {settings.max_retries}")
    console.print(f"  [bold]Max RAM MB:[/bold] {settings.max_ram_mb}")
    console.print(f"  [bold]Sample rows:[/bold] {settings.sample_rows}")
    console.print(f"  [bold]Timeout exécution:[/bold] {settings.exec_timeout_seconds}s")
    console.print(f"  [bold]Température:[/bold] {settings.temperature}")
    console.print(f"  [bold]Max tokens:[/bold] {settings.max_tokens}")
    console.print(f"  [bold]Kaggle username:[/bold] {settings.kaggle_username or 'missing'}")
    console.print(f"  [bold]Kaggle key:[/bold] {'set' if settings.kaggle_key else 'missing'}")
    console.print(f"  [bold]Kaggle data dir:[/bold] {settings.kaggle_data_dir}")

    if file_values:
        console.print("\n[bold]Variables présentes dans le fichier:[/bold]")
        for key in sorted(file_values):
            display = "set" if "KEY" in key or "API_KEY" in key else file_values[key]
            console.print(f"  {key} = {display}")
    return 0


def _handle_init(args: argparse.Namespace, console: Console) -> int:
    path = ensure_env_file()
    if path.exists():
        console.print(f"[bold green]Fichier de configuration prêt: {path}[/bold green]")
    else:
        console.print(
            f"[bold yellow]Aucun modèle de configuration trouvé pour créer {path}[/bold yellow]"
        )
    console.print("Lancez ensuite `kaggle-architect setup` pour enregistrer vos clés.")
    return 0


def _handle_doctor(args: argparse.Namespace, console: Console) -> int:
    settings = get_settings()
    critical_issues: list[str] = []
    warnings: list[str] = []

    console.print("[bold blue]Diagnostic de l'environnement[/bold blue]")
    console.print(f"  Python: {sys.version.split()[0]}")
    env_status = "(existe)" if env_path().exists() else "(absent)"
    console.print(f"  Fichier .env: {env_path()} {env_status}")
    console.print(f"  Provider détecté: {settings.provider}")
    console.print(f"  Modèle: {settings.zai_model}")

    if settings.provider == "zai" and not settings.zai_api_key:
        critical_issues.append("ZAI_API_KEY est manquante")
    if not settings.kaggle_username or not settings.kaggle_key:
        warnings.append("Identifiants Kaggle manquants")

    if warnings:
        console.print("[bold yellow]Avertissements:[/bold yellow]")
        for issue in warnings:
            console.print(f"  - {issue}")

    if critical_issues:
        console.print("[bold red]Points à corriger:[/bold red]")
        for issue in critical_issues:
            console.print(f"  - {issue}")
        _print_quick_start(console)
        return 1

    console.print("[bold green]Configuration minimale détectée.[/bold green]")
    return 0


def _handle_run(args: argparse.Namespace, console: Console) -> int:
    _apply_runtime_overrides(args)

    settings = get_settings()
    if settings.provider == "zai" and not settings.zai_api_key:
        console.print(
            "[bold red]Error: ZAI_API_KEY is not set. "
            "Use `kaggle-architect setup` or `kaggle-architect config set --api-key ...`."
            "[/bold red]"
        )
        return 1

    orchestrator = Orchestrator(console=console)

    if args.dataset:
        dataset_path = Path(args.dataset)
        if not dataset_path.exists():
            console.print(f"[bold red]Error: Dataset not found: {args.dataset}[/bold red]")
            return 1

        task = args.task or "Analyze this dataset and build a predictive model"
        result = orchestrator.run(dataset_path=str(dataset_path.resolve()), task=task)
    else:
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


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized_argv = _normalize_argv(raw_argv)

    if not normalized_argv:
        _setup_logging(verbose=False)
        _print_welcome(Console())
        parser.print_help()
        return 0

    args = parser.parse_args(normalized_argv)
    _setup_logging(verbose=getattr(args, "verbose", False))
    console = Console()

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0

    return handler(args, console)


if __name__ == "__main__":
    sys.exit(main())
