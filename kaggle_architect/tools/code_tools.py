from __future__ import annotations

import json
from typing import Any

from kaggle_architect.core.executor import RestrictedExecutor
from kaggle_architect.tools.definitions import RUN_CODE_SCHEMA
from kaggle_architect.tools.registry import tool


def _get_executor() -> RestrictedExecutor:
    from kaggle_architect.config import get_settings

    settings = get_settings()
    return RestrictedExecutor(timeout_seconds=settings.exec_timeout_seconds)


@tool(
    name="run_code",
    description=(
        "Execute Python code in a sandboxed environment. "
        "The code has access to pandas (pd) and numpy (np). "
        "If the code fails, the error and full traceback will be returned."
    ),
    parameters_schema=RUN_CODE_SCHEMA,
)
def run_code(code: str, description: str = "") -> str:
    executor = _get_executor()
    result = executor.run(code)

    output: dict[str, Any] = {
        "success": result.success,
        "stdout": result.stdout,
        "execution_time_ms": round(result.execution_time_ms, 2),
    }

    if not result.success:
        output["stderr"] = result.stderr
        output["traceback"] = result.traceback_str
    else:
        if result.return_value is not None:
            output["return_value"] = str(result.return_value)

    return json.dumps(output, indent=2, ensure_ascii=False)
