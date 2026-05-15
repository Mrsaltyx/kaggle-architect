from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from kaggle_architect.models.schemas import AgentResponse


class BaseLLMProvider(ABC):
    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AgentResponse: ...

    @abstractmethod
    def model_name(self) -> str: ...
