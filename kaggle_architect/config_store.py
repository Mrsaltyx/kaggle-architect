from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
ENV_EXAMPLE_FILE = PROJECT_ROOT / ".env.example"

_PREFERRED_KEY_ORDER = [
    "LLM_PROVIDER",
    "ZAI_API_KEY",
    "ZAI_BASE_URL",
    "ZAI_MODEL",
    "MAX_RETRIES",
    "MAX_RAM_MB",
    "SAMPLE_ROWS",
    "EXEC_TIMEOUT_SECONDS",
    "TEMPERATURE",
    "MAX_TOKENS",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_DATA_DIR",
]

_SAFE_VALUE_RE = re.compile(r"^[A-Za-z0-9_./:\\-]+$")


def env_file_path() -> Path:
    return ENV_FILE


def example_env_file_path() -> Path:
    return ENV_EXAMPLE_FILE


def ensure_env_file(path: Path | None = None, template: Path | None = None) -> Path:
    target = path or ENV_FILE
    source = template or ENV_EXAMPLE_FILE
    if not target.exists() and source.exists():
        shutil.copy(source, target)
    return target


def read_env_file(path: Path | None = None) -> dict[str, str]:
    target = path or ENV_FILE
    if not target.exists():
        return {}

    values = dotenv_values(target)
    return {key: str(value) for key, value in values.items() if key and value is not None}


def _serialize_value(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    if text == "":
        return ""
    if _SAFE_VALUE_RE.fullmatch(text):
        return text
    return json.dumps(text)


def write_env_file(values: Mapping[str, Any], path: Path | None = None) -> Path:
    target = path or ENV_FILE
    target.parent.mkdir(parents=True, exist_ok=True)

    merged = read_env_file(target)
    for key, value in values.items():
        if value is None:
            continue
        merged[key] = str(value)

    ordered: dict[str, str] = {}
    for key in _PREFERRED_KEY_ORDER:
        if key in merged:
            ordered[key] = merged.pop(key)
    ordered.update(merged)

    lines = [f"{key}={_serialize_value(value)}" for key, value in ordered.items()]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def env_snapshot(values: Mapping[str, Any]) -> dict[str, str]:
    return {key: str(value) for key, value in values.items() if value is not None}

