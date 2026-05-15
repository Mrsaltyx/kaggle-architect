from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from kaggle_architect.agents.base import KaggleAgent
from kaggle_architect.config import get_settings
from kaggle_architect.core.self_healing import extract_code_from_response
from kaggle_architect.kaggle_api.client import (
    get_kernel_log,
    get_kernel_output,
    get_kernel_status,
    push_kernel_version,
)

logger = logging.getLogger(__name__)

_KERNEL_FIX_PROMPT = """\
The following Kaggle kernel code failed on Kaggle's servers.
Analyze the error and return ONLY the corrected Python code.

IMPORTANT CONSTRAINTS:
- Data paths on Kaggle use '../input/' (e.g. '../input/titanic/train.csv')
- The code must be a COMPLETE standalone script
- Use print() for all output
- Import all required libraries

FAILED CODE:
```python
{code}
```

ERROR LOG FROM KAGGLE:
```
{error_log}
```

Return ONLY the corrected Python code in a single ```python``` block.
"""


def poll_kernel_status(
    kernel_ref: str,
    poll_interval: int = 15,
    max_wait: int = 3600,
    console: Console | None = None,
    on_status: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    console = console or Console()
    elapsed = 0

    status_text = Text()
    with Live(
        Panel(status_text, title="[bold blue]Kernel Status[/bold blue]", border_style="blue"),
        console=console,
        refresh_per_second=1,
    ):
        while elapsed < max_wait:
            info = get_kernel_status(kernel_ref)
            status = info["status"]
            mins = elapsed // 60
            secs = elapsed % 60

            status_text.set_content(
                f"  Kernel: {kernel_ref}\n"
                f"  Status: [bold yellow]{status}[/bold yellow]\n"
                f"  Elapsed: {mins}m {secs}s"
            )

            if on_status:
                on_status(status, elapsed)

            if info["is_complete"]:
                return {"status": "complete", "kernel": kernel_ref}

            if info["has_error"]:
                error_log = get_kernel_log(kernel_ref)
                return {
                    "status": "error",
                    "kernel": kernel_ref,
                    "error_log": error_log,
                }

            time.sleep(poll_interval)
            elapsed += poll_interval

    return {
        "status": "timeout",
        "kernel": kernel_ref,
        "error_log": f"Kernel did not complete within {max_wait // 60} minutes.",
    }


def kernel_self_heal(
    agent: KaggleAgent,
    kernel_ref: str,
    kernel_dir: str,
    original_code: str,
    error_log: str,
    console: Console | None = None,
    max_retries: int | None = None,
    poll_interval: int = 15,
    max_wait_per_attempt: int = 3600,
) -> dict[str, Any]:
    console = console or Console()
    settings = get_settings()
    max_retries = max_retries or settings.max_retries

    current_code = original_code
    current_error = error_log

    for attempt in range(1, max_retries + 1):
        console.print(
            f"\n[bold yellow][SELF-HEALING] Kernel attempt {attempt}/{max_retries}[/bold yellow]"
        )
        console.print("  [dim]Sending error to LLM for correction...[/dim]")

        prompt = _KERNEL_FIX_PROMPT.format(code=current_code, error_log=current_error)
        response = agent.think_raw(prompt)

        if not response.content:
            console.print("  [red]LLM returned empty response[/red]")
            continue

        fixed_code = extract_code_from_response(response.content)
        if not fixed_code or fixed_code.strip() == current_code.strip():
            console.print("  [red]LLM returned identical or empty code[/red]")
            continue

        current_code = fixed_code

        console.print(f"  [bold cyan]Pushing corrected kernel v{attempt + 1}...[/bold cyan]")
        push_result = push_kernel_version(kernel_dir, fixed_code)
        console.print(f"  [dim]{push_result['message']}[/dim]")

        console.print(
            f"  [bold cyan]Polling kernel status (interval: {poll_interval}s)...[/bold cyan]"
        )
        poll_result = poll_kernel_status(
            kernel_ref=kernel_ref,
            poll_interval=poll_interval,
            max_wait=max_wait_per_attempt,
            console=console,
        )

        if poll_result["status"] == "complete":
            console.print("  [bold green]Kernel completed successfully![/bold green]")
            output = get_kernel_output(kernel_ref)
            return {
                "status": "success",
                "kernel": kernel_ref,
                "attempts": attempt,
                "output": output,
                "final_code": current_code,
            }

        if poll_result["status"] == "timeout":
            current_error = poll_result["error_log"]
            console.print(f"  [red]Kernel timed out: {current_error[:200]}[/red]")
            continue

        current_error = poll_result.get("error_log", "Unknown error")
        console.print(f"  [red]Kernel failed: {current_error[:200]}[/red]")

    console.print(
        f"\n  [bold red]Kernel self-healing failed after {max_retries} attempts[/bold red]"
    )
    return {
        "status": "failed",
        "kernel": kernel_ref,
        "attempts": max_retries,
        "error_log": current_error,
        "final_code": current_code,
    }
