from __future__ import annotations

from kaggle_architect.core.self_healing import extract_code_from_response


class TestExtractCode:
    def test_python_code_block(self):
        content = "Here is the fix:\n```python\nprint('hello')\n```\nDone."
        assert extract_code_from_response(content) == "print('hello')"

    def test_plain_code_block(self):
        content = "```\nprint('hello')\n```"
        assert extract_code_from_response(content) == "print('hello')"

    def test_no_code_block(self):
        content = "print('hello')"
        assert extract_code_from_response(content) == "print('hello')"

    def test_multiple_code_blocks(self):
        content = "```python\nfirst\n```\nSome text\n```python\nsecond\n```"
        assert extract_code_from_response(content) == "first"

    def test_empty_content(self):
        assert extract_code_from_response("") == ""
