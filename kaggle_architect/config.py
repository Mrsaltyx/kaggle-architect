from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from kaggle_architect.config_store import ENV_FILE, PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_provider: str = ""
    zai_api_key: str = ""
    zai_base_url: str = "https://api.z.ai/api/coding/paas/v4"
    zai_model: str = "GLM-4.7"
    max_retries: int = 3
    max_ram_mb: int = 512
    sample_rows: int = 1000
    exec_timeout_seconds: int = 30
    temperature: float = 0.6
    max_tokens: int = 4096

    kaggle_username: str = ""
    kaggle_key: str = ""
    kaggle_data_dir: str = "./kaggle_data"

    @property
    def provider(self) -> str:
        explicit = self.llm_provider.strip().lower()
        if explicit in {"zai", "ollama"}:
            return explicit
        if "localhost" in self.zai_base_url or "127.0.0.1" in self.zai_base_url:
            return "ollama"
        return "zai"


def project_root() -> Path:
    return PROJECT_ROOT


def env_path() -> Path:
    return ENV_FILE


@lru_cache
def get_settings() -> Settings:
    return Settings()
