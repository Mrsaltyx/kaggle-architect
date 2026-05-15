from __future__ import annotations

from kaggle_architect.cli import (
    _build_kaggle_updates,
    _build_model_updates,
    _normalize_argv,
)


def test_normalize_new_top_level_commands():
    assert _normalize_argv(["bootstrap"]) == ["bootstrap"]
    assert _normalize_argv(["home"]) == ["home"]
    assert _normalize_argv(["model", "set", "GLM-4.7"]) == ["model", "set", "GLM-4.7"]
    assert _normalize_argv(["kaggle", "set", "u", "k", "dir"]) == ["kaggle", "set", "u", "k", "dir"]


def test_build_model_updates():
    assert _build_model_updates(name="GLM-4.7") == {"ZAI_MODEL": "GLM-4.7"}
    assert _build_model_updates(provider="ollama") == {"LLM_PROVIDER": "ollama"}


def test_build_kaggle_updates():
    assert _build_kaggle_updates("user", "secret", "./kaggle_data") == {
        "KAGGLE_USERNAME": "user",
        "KAGGLE_KEY": "secret",
        "KAGGLE_DATA_DIR": "./kaggle_data",
    }

