from __future__ import annotations

from kaggle_architect.cli import _normalize_argv
from kaggle_architect.config_store import ensure_env_file, read_env_file, write_env_file


def test_write_and_read_env_file_roundtrip(tmp_path):
    env_path = tmp_path / ".env"
    write_env_file(
        {
            "LLM_PROVIDER": "ollama",
            "ZAI_MODEL": "llama3.1",
            "KAGGLE_DATA_DIR": r"C:\Users\Salty\Downloads\Kaagle architect\kaggle_data",
            "MAX_RETRIES": 5,
        },
        path=env_path,
    )

    values = read_env_file(env_path)
    assert values["LLM_PROVIDER"] == "ollama"
    assert values["ZAI_MODEL"] == "llama3.1"
    assert values["KAGGLE_DATA_DIR"] == r"C:\Users\Salty\Downloads\Kaagle architect\kaggle_data"
    assert values["MAX_RETRIES"] == "5"


def test_ensure_env_file_copies_template(tmp_path):
    template = tmp_path / ".env.example"
    template.write_text("ZAI_MODEL=GLM-4.7\n", encoding="utf-8")
    target = tmp_path / ".env"

    created = ensure_env_file(path=target, template=template)

    assert created == target
    assert target.exists()
    assert read_env_file(target)["ZAI_MODEL"] == "GLM-4.7"


def test_normalize_legacy_run_flags():
    assert _normalize_argv(["--dataset", "sample.csv"]) == ["run", "--dataset", "sample.csv"]
    assert _normalize_argv(["--competition", "titanic", "--submit"]) == [
        "run",
        "--competition",
        "titanic",
        "--submit",
    ]
    assert _normalize_argv(["setup"]) == ["setup"]

