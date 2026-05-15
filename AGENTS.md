# AGENTS.md

## Vue d’ensemble
- `kaggle_architect/cli.py` est le point d’entrée CLI principal; `run.py` sert de lanceur local/compatibilité.
- Le pipeline central passe par `kaggle_architect/agents/orchestrator.py`, qui orchestre : `DataManager` → `KaggleAgent` → `LLMClient` → outils → `RestrictedExecutor` / auto-healing.
- Les providers LLM sont branchés via `kaggle_architect/llm/client.py` et `kaggle_architect/llm/providers/` (`zai.py`, `ollama.py`).

## Flux de données important
- Mode dataset local : `Orchestrator.run()` charge le fichier, résume via `core/data_manager.py`, envoie un prompt de synthèse au LLM, puis exécute le code généré dans `core/executor.py`.
- Mode compétition Kaggle : `Orchestrator.run_competition()` et `run_competition_kernel()` s’appuient sur `kaggle_api/client.py` pour télécharger/pousser/soumettre, puis utilisent les outils enregistrés dans `tools/`.
- L’enregistrement des outils est centralisé dans `tools/registry.py` ; les modules `tools/code_tools.py`, `tools/data_tools.py`, `tools/kaggle_tools.py` s’auto-importent pour remplir le registre singleton.

## Configuration et secrets
- La configuration vient de `kaggle_architect/config.py` via `pydantic-settings` et lit le `.env` à la racine du projet.
- Les variables clés sont `ZAI_API_KEY`, `ZAI_BASE_URL`, `ZAI_MODEL`, `MAX_RETRIES`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_DATA_DIR`.
- Le choix du provider dépend de la config : base URL locale → Ollama, sinon Z.ai, sauf si la config explicite dit autrement.

## Conventions à respecter
- Les prompts système et les workflows agent sont dans `agents/base.py`; modifie-les avec parcimonie, car ils guident le comportement de tout le projet.
- Les résultats métier utilisent les schémas Pydantic de `models/schemas.py`; préfère les retours structurés (`ExecutionResult`, `AgentResponse`) aux tuples/strings bruts.
- Les fonctions Kaggle renvoient souvent des `dict[str, Any]` ou des chaînes prêtes à afficher ; garde ce style pour rester compatible avec le pipeline agent.

## Développement / debug
- Tests : `python -m pytest -q`
- Vérification lint ciblée : `python -m ruff check kaggle_architect tests`
- Pour isoler les problèmes d’exécution Python, commence par `core/executor.py` et les tests de `tests/test_executor.py`.

## Fichiers de référence rapides
- CLI et help : `kaggle_architect/cli.py`
- Orchestration : `kaggle_architect/agents/orchestrator.py`
- Exécution sûre : `kaggle_architect/core/executor.py`
- Chargement de données : `kaggle_architect/core/data_manager.py`
- Kaggle API : `kaggle_architect/kaggle_api/client.py`
- Schémas partagés : `kaggle_architect/models/schemas.py`
- Couverture actuelle : `tests/test_data_manager.py`, `tests/test_executor.py`, `tests/test_self_healing.py`

