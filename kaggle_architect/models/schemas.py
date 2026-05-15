from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AgentState(str, Enum):
    ANALYSE = "ANALYSE"
    PLANIFICATION = "PLANIFICATION"
    EXECUTION = "EXECUTION"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


class ExecutionResult(BaseModel):
    success: bool
    stdout: str = ""
    stderr: str = ""
    traceback_str: str = ""
    return_value: Any = Field(default=None)
    execution_time_ms: float = Field(default=0.0)


class DatasetInfo(BaseModel):
    file_path: str
    format: str
    shape: tuple[int, int]
    columns: list[str]
    dtypes: dict[str, str]
    head_json: str
    null_counts: dict[str, int]
    describe_json: str
    sample_used: bool = False
    sample_rows: int | None = None
    file_size_mb: float = 0.0


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]
    id: str


class AgentResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    state: AgentState = AgentState.ANALYSE
    finish_reason: str = "stop"


class HealingAttempt(BaseModel):
    attempt: int
    code: str
    error: str
    fixed_code: str | None = None
    result: ExecutionResult | None = None
