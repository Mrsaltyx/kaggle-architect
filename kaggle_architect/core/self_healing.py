from __future__ import annotations

import logging

from kaggle_architect.agents.base import KaggleAgent
from kaggle_architect.config import get_settings
from kaggle_architect.core.executor import RestrictedExecutor
from kaggle_architect.models.schemas import ExecutionResult

logger = logging.getLogger(__name__)

_SELF_HEAL_PROMPT = """\
The following Python code failed with an error.
Please fix the code and return ONLY the corrected Python code.

FAILED CODE:
```python
{code}
```

ERROR TRACEBACK:
```
{traceback}
```

IMPORTANT: Return ONLY the corrected Python code inside
a single ```python``` code block. No explanations needed.
"""


def extract_code_from_response(content: str) -> str:
    if "```python" in content:
        parts = content.split("```python")
        if len(parts) > 1:
            code_block = parts[1].split("```")[0]
            return code_block.strip()
    elif "```" in content:
        parts = content.split("```")
        if len(parts) > 1:
            return parts[1].strip()
    return content.strip()


def self_heal(
    agent: KaggleAgent,
    code: str,
    error_traceback: str,
    executor: RestrictedExecutor,
    max_retries: int | None = None,
) -> ExecutionResult:
    settings = get_settings()
    max_retries = max_retries or settings.max_retries

    current_code = code
    current_error = error_traceback

    for attempt in range(1, max_retries + 1):
        logger.info("Self-healing attempt %d/%d", attempt, max_retries)

        prompt = _SELF_HEAL_PROMPT.format(
            code=current_code,
            traceback=current_error,
        )

        response = agent.think(prompt)
        if not response.content:
            logger.warning("LLM returned empty response during self-healing")
            continue

        fixed_code = extract_code_from_response(response.content)
        current_code = fixed_code

        result = executor.run(fixed_code)

        if result.success:
            logger.info("Self-healing succeeded on attempt %d", attempt)
            return result

        current_error = result.traceback_str
        logger.warning("Self-healing attempt %d failed: %s", attempt, result.stderr[:200])

    logger.error("Self-healing failed after %d attempts", max_retries)
    return ExecutionResult(
        success=False,
        stdout="",
        stderr=f"Self-healing failed after {max_retries} attempts",
        traceback_str=current_error,
    )
