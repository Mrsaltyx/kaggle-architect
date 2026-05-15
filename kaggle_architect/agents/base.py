from __future__ import annotations

import logging
from typing import Any

from kaggle_architect.llm.client import LLMClient
from kaggle_architect.models.schemas import AgentResponse
from kaggle_architect.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are Kaggle Architect, an expert AI data scientist. You help users analyze datasets \
and build machine learning models for Kaggle competitions.

You have access to the following tools:

Data Analysis:
- get_dataset_summary: Load and get a comprehensive summary of a dataset file
- load_dataset: Load a dataset into memory
- run_code: Execute Python code with access to pandas (pd) and numpy (np)

Kaggle Platform:
- list_competitions: Search and list Kaggle competitions
- download_competition: Download competition data files
- download_dataset: Download any Kaggle dataset (format: 'owner/dataset-name')
- submit_competition: Submit predictions to a competition
- get_leaderboard: View top 20 of a competition leaderboard
- list_submissions: View your past submissions and scores

Kaggle Kernels (remote execution):
- push_kernel: Push a Python script to Kaggle servers and run it (supports GPU/TPU)
- get_kernel_status: Check if a kernel is running, complete, or failed
- get_kernel_output: Download output files from a completed kernel

When writing code for run_code:
1. Always import the libraries you need (pandas, numpy, sklearn, etc.)
2. Use print() to output results
3. Write complete, self-contained code blocks
4. Handle edge cases and missing values

When using push_kernel:
- Write a COMPLETE standalone Python script (no local file references)
- Kaggle data paths are in ../input/ (e.g. '../input/titanic/train.csv')
- Use print() for output — it appears in the kernel log
- Request accelerator='NvidiaTeslaP100' for GPU workloads
- DO NOT call get_kernel_status/get_kernel_output yourself;
  the system handles polling and auto-healing
- If the kernel fails, the system will automatically send the error log back to you for correction

Workflow for competition mode (local execution):
1. download_competition → get data
2. get_dataset_summary → analyze
3. run_code → build model step by step
4. submit_competition → submit predictions

Workflow for competition mode (remote kernel):
1. download_competition → inspect data locally
2. get_dataset_summary → analyze
3. push_kernel → send full pipeline script to Kaggle (with GPU if needed)
4. System auto-polls status and downloads output
5. If kernel fails, system auto-sends error log for you to fix and re-push
6. submit_competition → submit to competition

Workflow for local dataset mode:
1. Analyze the dataset using get_dataset_summary
2. Plan your approach based on the data characteristics
3. Execute code step by step using run_code
4. If code fails, you will receive the error and can fix it
"""


class KaggleAgent:
    def __init__(
        self,
        llm_client: LLMClient,
        registry: ToolRegistry | None = None,
    ) -> None:
        self._llm = llm_client
        self._registry = registry or ToolRegistry()
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM_PROMPT}]

    @property
    def messages(self) -> list[dict[str, Any]]:
        return list(self._messages)

    def think(self, user_message: str) -> AgentResponse:
        self._messages.append({"role": "user", "content": user_message})

        response = self._llm.chat_with_tools(
            messages=self._messages,
            registry=self._registry,
            max_rounds=5,
        )

        if response.content:
            self._messages.append({"role": "assistant", "content": response.content})

        return response

    def think_raw(
        self,
        user_message: str,
        temperature: float | None = None,
    ) -> AgentResponse:
        self._messages.append({"role": "user", "content": user_message})

        response = self._llm.chat(
            messages=self._messages,
            temperature=temperature,
        )

        if response.content:
            self._messages.append({"role": "assistant", "content": response.content})

        return response

    def add_context(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})

    def reset(self) -> None:
        self._messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
