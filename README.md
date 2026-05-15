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

Le projet utilise par défaut le fournisseur Z.ai. Si `ZAI_BASE_URL` pointe vers `localhost` ou `127.0.0.1`, le client bascule vers Ollama.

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

Créez un fichier `.env` à la racine du projet avec, par exemple :

```env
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

### Lancement rapide

Si vous voulez un moyen encore plus simple pour démarrer localement sans vous souvenir du module, utilisez le lanceur `run.py` fourni :

```powershell
# Exemple : démarre l'analyse du dataset d'exemple
python run.py --start

# avec un dataset précis
python run.py --start --dataset titanic_sample.csv

# ou pour une compétition (requiert clés Kaggle dans .env)
python run.py --start --competition titanic
```

Par défaut, si aucun fichier `.env` n'existe, `run.py` copie `.env.example` vers `.env` pour que vous puissiez facilement renseigner vos clés.

### 1) Analyse d’un dataset local

```bash
python -m kaggle_architect --dataset titanic_sample.csv
```

### 2) Lancer une tâche personnalisée

```bash
python -m kaggle_architect --dataset titanic_sample.csv --task "Prépare un modèle de classification robuste"
```

### 3) Travailler sur une compétition Kaggle

```bash
python -m kaggle_architect --competition titanic
```

### 4) Soumettre automatiquement une prédiction

```bash
python -m kaggle_architect --competition titanic --submit
```

### 5) Pousser un kernel distant

```bash
python -m kaggle_architect --competition titanic --push-kernel --accelerator NvidiaTeslaP100
```

### Options utiles

- `--model` : force le nom du modèle LLM
- `--max-retries` : ajuste le nombre de tentatives de self-healing
- `--verbose` : active les logs détaillés
- `--interactive` : garde une session interactive après exécution
- `--submit` : soumet automatiquement le fichier de sortie si possible
- `--push-kernel` : exécute sur Kaggle plutôt qu’en local
- `--accelerator` : demande un GPU/TPU pour le kernel distant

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
