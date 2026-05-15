#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import shlex
from pathlib import Path
from typing import Dict, List

try:
    from dotenv import load_dotenv  # optional, nice-to-have
    _have_dotenv = True
except Exception:  # pragma: no cover - optional dependency
    _have_dotenv = False


def _maybe_create_env_from_example(root: Path) -> None:
    env = root / ".env"
    example = root / ".env.example"
    if not env.exists() and example.exists():
        shutil.copy(example, env)
        print("'.env' créé depuis '.env.example'. Éditez le fichier avant de lancer l'application.")


def _print_help() -> None:
    print(
        """
Commandes disponibles :
  help                    Affiche cette aide
  dataset <path>          Définit le dataset à utiliser
  competition <slug>      Définit la compétition Kaggle
  task <text>             Définit la description de la tâche
  show                    Montre l'état courant (dataset/competition/task)
  setenv KEY VALUE        Définit une variable d'environnement pour la session
  loadenv                 Recharge le fichier .env (si présent)
  run <args...>           Exécute la commande interne avec les arguments fournis
  start                   Lance l'application avec la configuration courante
  exit, quit              Quitte le shell
"""
    )


def _repl(root: Path) -> None:
    state: Dict[str, str] = {"dataset": "titanic_sample.csv", "competition": "", "task": ""}
    extra_flags: List[str] = []

    try:
        from kaggle_architect.cli import main as cli_main
    except Exception as exc:  # pragma: no cover - rapport d'erreur utile
        print("Erreur lors de l'import du package :", exc)
        return

    print("Kaggle Architect — shell interactif. Tapez 'help' pour afficher les commandes.")
    while True:
        try:
            line = input("kaggle-architect> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        parts = shlex.split(line)
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("exit", "quit"):
            break
        if cmd == "help":
            _print_help()
            continue
        if cmd == "dataset":
            if not args:
                print("Usage: dataset <path>")
                continue
            state["dataset"] = args[0]
            print(f"Dataset défini sur: {state['dataset']}")
            continue
        if cmd == "competition":
            state["competition"] = args[0] if args else ""
            print(f"Competition défini sur: {state['competition']}")
            continue
        if cmd == "task":
            state["task"] = " ".join(args)
            print(f"Task défini sur: {state['task']}")
            continue
        if cmd == "show":
            print("État courant:")
            for k, v in state.items():
                print(f"  {k}: {v}")
            continue
        if cmd == "setenv":
            if len(args) < 2:
                print("Usage: setenv KEY VALUE")
                continue
            key, val = args[0], args[1]
            import os

            os.environ[key] = val
            print(f"{key} set to {val}")
            continue
        if cmd == "loadenv":
            if _have_dotenv:
                load_dotenv(dotenv_path=root / ".env")
                print(".env chargé")
            else:
                print("python-dotenv non installé — impossible de charger .env automatiquement")
            continue
        if cmd == "run":
            # run with arbitrary args
            if not args:
                print("Usage: run <args...> (ex: run --dataset titanic_sample.csv)")
                continue
            try:
                rc = cli_main(args)
                print(f"Process finished with code {rc}")
            except Exception as exc:
                print("Erreur lors de l'exécution:", exc)
            continue
        if cmd == "start":
            # build args from state
            cli_args: List[str] = []
            if state.get("competition"):
                cli_args += ["--competition", state["competition"]]
            else:
                ds = state.get("dataset")
                if ds:
                    cli_args += ["--dataset", str((root / ds).resolve())]
            if state.get("task"):
                cli_args += ["--task", state.get("task")]
            cli_args += extra_flags
            print("Lancement avec:", " ".join(cli_args) or "(aucun argument)")
            try:
                rc = cli_main(cli_args)
                print(f"Process finished with code {rc}")
            except Exception as exc:
                print("Erreur lors de l'exécution:", exc)
            continue
        print("Commande non reconnue — tapez 'help' pour la liste des commandes")


def main() -> None:
    root = Path(__file__).parent

    parser = argparse.ArgumentParser(
        prog="run",
        description="Petit lanceur simplifié pour le projet Kaggle Architect",
    )
    parser.add_argument("--start", action="store_true", help="Démarrer l'application (après vérif .env)")
    parser.add_argument("--dataset", default="titanic_sample.csv", help="Fichier dataset local à analyser")
    parser.add_argument("--competition", default=None, help="Slug de compétition Kaggle")
    parser.add_argument("--task", default=None, help="Tâche à demander à l'agent")
    parser.add_argument("--force", action="store_true", help="Forcer le démarrage même si .env absent")
    parser.add_argument("--cli", action="store_true", help="Ouvre le shell interactif")
    args = parser.parse_args()

    # Charger .env si python-dotenv est installé, sinon informer
    if _have_dotenv:
        load_dotenv(dotenv_path=root / ".env")
    else:
        print("Info: 'python-dotenv' non installé — si vous utilisez .env, installez-le pour un chargement automatique.")

    # Créer .env à partir de l'exemple si disponible
    _maybe_create_env_from_example(root)

    if not (root / ".env").exists() and not args.force:
        print("Avertissement: aucun fichier '.env' trouvé. Vous pouvez créer '.env' à partir de '.env.example' ou lancer avec --force.")
        print("Pour démarrer le shell interactif, lancez: python run.py --cli")
        if not args.cli and not args.start:
            print("Exécution annulée. Pour forcer : python run.py --start --force")
            return

    if args.cli and not args.start:
        _repl(root)
        return

    # Si on a demandé un démarrage direct
    if args.start:
        # Construire les arguments pour le CLI interne
        cli_args: List[str] = []
        if args.dataset and not args.competition:
            cli_args += ["--dataset", str((root / args.dataset).resolve())]
        if args.competition:
            cli_args += ["--competition", args.competition]
        if args.task:
            cli_args += ["--task", args.task]

        print("Lancement de l'application avec :", " ".join(cli_args) or "(aucun argument)")

        # Importer et appeler la fonction main du package
        try:
            from kaggle_architect.cli import main as cli_main
        except Exception as exc:  # pragma: no cover - rapport d'erreur utile
            print("Erreur lors de l'import du package :", exc)
            raise

        rc = cli_main(cli_args)
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
