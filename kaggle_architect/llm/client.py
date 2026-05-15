from __future__ import annotations

import json
import logging
from typing import Any

from kaggle_architect.config import get_settings
from kaggle_architect.llm.providers import BaseLLMProvider
from kaggle_architect.llm.providers.ollama import OllamaProvider
from kaggle_architect.llm.providers.zai import ZAIProvider
from kaggle_architect.models.schemas import AgentResponse
from kaggle_architect.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, provider: BaseLLMProvider | None = None) -> None:
        if provider is not None:
            self._provider = provider
        else:
            settings = get_settings()
            if settings.provider == "ollama":
                self._provider = OllamaProvider(
                    base_url=settings.zai_base_url,
                    model=settings.zai_model,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                )
            else:
                self._provider = ZAIProvider(
                    api_key=settings.zai_api_key,
                    base_url=settings.zai_base_url,
                    model=settings.zai_model,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AgentResponse:
        return self._provider.chat(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        registry: ToolRegistry,
        max_rounds: int = 10,
        temperature: float | None = None,
    ) -> AgentResponse:
        openai_tools = registry.get_openai_tools()
        all_messages = list(messages)

        response = AgentResponse()
        for round_idx in range(max_rounds):
            response = self.chat(
                messages=all_messages,
                tools=openai_tools,
                tool_choice="auto",
                temperature=temperature,
            )

            if not response.tool_calls:
                return response

            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if response.content:
                assistant_msg["content"] = response.content
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in response.tool_calls
            ]
            all_messages.append(assistant_msg)

            for tc in response.tool_calls:
                logger.debug("Tool call: %s(%s)", tc.name, tc.arguments)
                try:
                    result = registry.dispatch(tc.name, tc.arguments)
                    if not isinstance(result, str):
                        result = json.dumps(result, ensure_ascii=False, default=str)
                except Exception as exc:
                    result = json.dumps({"error": str(exc)}, ensure_ascii=False)

                all_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )

        return response

    @property
    def model_name(self) -> str:
        return self._provider.model_name()
