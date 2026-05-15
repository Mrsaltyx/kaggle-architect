from __future__ import annotations

import io
import sys
import threading
import time
import traceback
from typing import Any

from kaggle_architect.models.schemas import ExecutionResult

_REAL_BUILTINS = __builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__

_ALLOWED_IMPORTS = frozenset(
    {
        "pandas",
        "pd",
        "numpy",
        "np",
        "math",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "json",
        "re",
        "datetime",
        "copy",
        "os",
        "sys",
        "warnings",
        "sklearn",
        "scipy",
        "xgboost",
        "lightgbm",
        "matplotlib",
        "seaborn",
        "plotly",
        "time",
    }
)

_SAFE_BUILTINS = {
    k: v for k, v in _REAL_BUILTINS.items() if not k.startswith("__") or k == "__import__"
}


def _make_safe_import():
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        top_level = name.split(".")[0]
        if top_level not in _ALLOWED_IMPORTS:
            raise ImportError(
                f"Import of '{name}' is not allowed. Allowed: {', '.join(sorted(_ALLOWED_IMPORTS))}"
            )
        return __import__(name, globals, locals, fromlist, level)

    return _safe_import


class ExecutionTimeoutError(Exception):
    pass


class RestrictedExecutor:
    def __init__(self, timeout_seconds: int = 30) -> None:
        self._timeout = timeout_seconds

    def _build_namespace(self, extra_vars: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            import numpy as np
        except ImportError:
            np = None  # type: ignore[assignment]

        try:
            import pandas as pd
        except ImportError:
            pd = None  # type: ignore[assignment]

        namespace: dict[str, Any] = {
            "__builtins__": {**_SAFE_BUILTINS, "__import__": _make_safe_import()},
            "pd": pd,
            "np": np,
        }

        if extra_vars:
            namespace.update(extra_vars)

        return namespace

    def run(
        self,
        code: str,
        context_vars: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        namespace = self._build_namespace(context_vars)

        stdout_capture = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = stdout_capture

        result_holder: dict[str, Any] = {"value": None, "error": None}
        exec_event = threading.Event()

        def _execute() -> None:
            try:
                compiled = compile(code, "<kaggle_architect_executor>", "exec")
                exec(compiled, namespace)
            except Exception as exc:
                result_holder["error"] = exc
            finally:
                exec_event.set()

        start_time = time.perf_counter()
        worker = threading.Thread(target=_execute, daemon=True)
        worker.start()

        completed = exec_event.wait(timeout=self._timeout)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        sys.stdout = old_stdout
        stdout_output = stdout_capture.getvalue()

        if not completed:
            return ExecutionResult(
                success=False,
                stdout=stdout_output,
                stderr="",
                traceback_str=(
                    f"ExecutionTimeout: Code execution exceeded "
                    f"{self._timeout} seconds and was terminated."
                ),
                execution_time_ms=elapsed_ms,
            )

        if result_holder["error"] is not None:
            exc = result_holder["error"]
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            return ExecutionResult(
                success=False,
                stdout=stdout_output,
                stderr=str(exc),
                traceback_str=tb_str,
                execution_time_ms=elapsed_ms,
            )

        return ExecutionResult(
            success=True,
            stdout=stdout_output,
            stderr="",
            traceback_str="",
            return_value=result_holder["value"],
            execution_time_ms=elapsed_ms,
        )
