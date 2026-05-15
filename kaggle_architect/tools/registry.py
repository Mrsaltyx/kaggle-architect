from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel


class _ToolDefinition(BaseModel):
    name: str
    description: str
    func: Callable[..., Any]
    parameters_schema: dict[str, Any]


class ToolRegistry:
    _instance: ToolRegistry | None = None
    _tools: dict[str, _ToolDefinition]

    def __new__(cls) -> ToolRegistry:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tools = {}
        return cls._instance

    def register(
        self,
        name: str,
        description: str,
        func: Callable[..., Any],
        parameters_schema: dict[str, Any],
    ) -> None:
        self._tools[name] = _ToolDefinition(
            name=name,
            description=description,
            func=func,
            parameters_schema=parameters_schema,
        )

    def get(self, name: str) -> _ToolDefinition | None:
        return self._tools.get(name)

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"Unknown tool: {name}")
        sig = inspect.signature(tool.func)
        valid_params = {k: v for k, v in arguments.items() if k in sig.parameters}
        return tool.func(**valid_params)

    def get_openai_tools(self) -> list[dict[str, Any]]:
        tools = []
        for tool_def in self._tools.values():
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_def.name,
                        "description": tool_def.description,
                        "parameters": tool_def.parameters_schema,
                    },
                }
            )
        return tools

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def reset(self) -> None:
        self._tools.clear()


def tool(name: str, description: str, parameters_schema: dict[str, Any]) -> Callable[..., Any]:
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        registry = ToolRegistry()
        registry.register(name, description, func, parameters_schema)
        return func

    return decorator
