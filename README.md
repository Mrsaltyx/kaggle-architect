# Kaggle Architect

[![CI](https://github.com/Mrsaltyx/kaggle-architect/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mrsaltyx/kaggle-architect/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub stars](https://img.shields.io/github/stars/Mrsaltyx/kaggle-architect)](https://github.com/Mrsaltyx/kaggle-architect)

Assistant IA multi-agent pour analyser des jeux de données et automatiser des workflows Kaggle.

## Ce que fait le projet

- Charge et résume des fichiers de données locaux (`CSV`, `Excel`, `Parquet`, `JSON`).
- Génère une analyse, un plan et du code via un LLM.
- Exécute du Python dans un environnement restreint avec auto-réparation en cas d’erreur.
- Gère les compétitions Kaggle : téléchargement, soumission et exécution locale ou via kernel distant.
- Peut pousser un kernel Kaggle et suivre son état automatiquement.

## Prérequis

- Python 3.10 ou plus récent
- Un compte Kaggle avec des identifiants valides
- Une clé LLM compatible avec le fournisseur configuré

Le projet utilise par défaut le fournisseur Z.ai. Si `ZAI_BASE_URL` pointe vers `localhost` ou `127.0.0.1`, le client bascule vers Ollama. Vous pouvez aussi forcer le fournisseur avec `LLM_PROVIDER=zai` ou `LLM_PROVIDER=ollama`.

## Installation

Avec `pip` :

```bash
pip install -e ".[dev]"
```

Avec `uv` :

```bash
uv sync
```

## Configuration

Le plus simple est d’utiliser le terminal. Pour un démarrage complet, utilisez :

```bash
kaggle-architect bootstrap
```

Cela enchaîne la préparation du `.env`, la configuration guidée et le contrôle final.

Si vous voulez juste ouvrir l’écran d’accueil avec les commandes rapides :

```bash
kaggle-architect home
```

Vous pouvez aussi lancer les étapes séparément :

```bash
kaggle-architect setup
kaggle-architect doctor
kaggle-architect init
```

Pour gérer les valeurs clés sans argument optionnel, utilisez les sous-commandes dédiées :

```bash
kaggle-architect model set GLM-4.7
kaggle-architect model provider zai
kaggle-architect kaggle set votre_nom_utilisateur votre_api_key_kaggle ./kaggle_data
```

Exemple de `.env` :

```env
LLM_PROVIDER=zai
ZAI_API_KEY=votre_clé_api
ZAI_BASE_URL=https://api.z.ai/api/coding/paas/v4
ZAI_MODEL=GLM-4.7
MAX_RETRIES=3
MAX_RAM_MB=512
SAMPLE_ROWS=1000
EXEC_TIMEOUT_SECONDS=30
TEMPERATURE=0.6
MAX_TOKENS=4096

KAGGLE_USERNAME=votre_nom_utilisateur
KAGGLE_KEY=votre_api_key_kaggle
KAGGLE_DATA_DIR=./kaggle_data
```

## Utilisation

Le CLI principal expose des sous-commandes :

```bash
kaggle-architect --help
kaggle-architect home
kaggle-architect bootstrap
kaggle-architect model --help
kaggle-architect kaggle --help
kaggle-architect run --help
kaggle-architect config --help
```

### 1) Analyse d’un dataset local

```bash
kaggle-architect run --dataset titanic_sample.csv
```

### 2) Lancer une tâche personnalisée

```bash
kaggle-architect run --dataset titanic_sample.csv --task "Prépare un modèle de classification robuste"
```

### 3) Travailler sur une compétition Kaggle

```bash
kaggle-architect run --competition titanic
```

### 4) Soumettre automatiquement une prédiction

```bash
kaggle-architect run --competition titanic --submit
```

### 5) Pousser un kernel distant

```bash
kaggle-architect run --competition titanic --push-kernel --accelerator NvidiaTeslaP100
```

### 6) Vérifier rapidement la configuration

```bash
kaggle-architect config show
kaggle-architect doctor
```

## Structure du projet

```text
kaggle_architect/
  agents/        # Orchestration et logique agent
  core/          # Chargement de données, exécution, self-healing
  kaggle_api/    # Wrapper autour de l’API Kaggle
  llm/           # Client LLM et providers
  models/        # Schémas Pydantic
  tools/         # Outils exposés à l’agent
tests/           # Tests automatisés
```

## Jeu de données d’exemple

Le fichier `titanic_sample.csv` est inclus pour tester rapidement le pipeline local.

## Développement

Lancer les tests :

```bash
python -m pytest -q
```

## État du projet

- Les tests fournis passent.
- Le code source est organisé pour supporter l’analyse locale, la compétition Kaggle et les kernels distants.

## Licence

MIT
