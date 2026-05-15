from __future__ import annotations

import pytest

from kaggle_architect.core.executor import RestrictedExecutor


@pytest.fixture
def executor():
    return RestrictedExecutor(timeout_seconds=10)


class TestRestrictedExecutor:
    def test_simple_print(self, executor):
        result = executor.run("print('hello world')")
        assert result.success is True
        assert "hello world" in result.stdout

    def test_pandas_available(self, executor):
        code = "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3]})\nprint(df.shape)"
        result = executor.run(code)
        assert result.success is True
        assert "(3, 1)" in result.stdout

    def test_numpy_available(self, executor):
        code = "import numpy as np\nprint(np.array([1, 2, 3]).sum())"
        result = executor.run(code)
        assert result.success is True
        assert "6" in result.stdout

    def test_error_captured(self, executor):
        code = "x = 1 / 0"
        result = executor.run(code)
        assert result.success is False
        assert "ZeroDivisionError" in result.traceback_str

    def test_name_error(self, executor):
        code = "print(undefined_variable)"
        result = executor.run(code)
        assert result.success is False
        assert "NameError" in result.traceback_str

    def test_import_error_captured(self, executor):
        code = "import nonexistent_module_xyz"
        result = executor.run(code)
        assert result.success is False
        assert "not allowed" in result.traceback_str or "ImportError" in result.traceback_str

    def test_traceback_includes_line_number(self, executor):
        code = "x = 1\ny = 0\nz = x / y"
        result = executor.run(code)
        assert result.success is False
        assert "line 3" in result.traceback_str

    def test_execution_time_recorded(self, executor):
        result = executor.run("print('fast')")
        assert result.execution_time_ms > 0

    def test_timeout(self):
        executor = RestrictedExecutor(timeout_seconds=1)
        code = "import time\ntime.sleep(10)"
        result = executor.run(code)
        assert result.success is False
        assert "exceeded" in result.traceback_str or "Timeout" in result.traceback_str
