from __future__ import annotations

import logging
from typing import Any

from rich.console import Console

from kaggle_architect.agents.base import KaggleAgent
from kaggle_architect.config import get_settings
from kaggle_architect.core.data_manager import DataManager
from kaggle_architect.core.executor import RestrictedExecutor
from kaggle_architect.core.kernel_healing import kernel_self_heal, poll_kernel_status
from kaggle_architect.core.self_healing import extract_code_from_response, self_heal
from kaggle_architect.kaggle_api.client import push_kernel
from kaggle_architect.llm.client import LLMClient
from kaggle_architect.models.schemas import AgentState, ExecutionResult
from kaggle_architect.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(
        self,
        console: Console | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        settings = get_settings()
        self._console = console or Console()
        self._registry = registry or ToolRegistry()

        if not self._registry.list_names():
            import kaggle_architect.tools.code_tools  # noqa: F401
            import kaggle_architect.tools.data_tools  # noqa: F401

        self._needs_kaggle = False

        self._llm_client = LLMClient()
        self._agent = KaggleAgent(
            llm_client=self._llm_client,
            registry=self._registry,
        )
        self._executor = RestrictedExecutor(timeout_seconds=settings.exec_timeout_seconds)
        self._data_manager = DataManager(
            max_ram_mb=settings.max_ram_mb,
            default_sample_rows=settings.sample_rows,
        )
        self._state = AgentState.ANALYSE
        self._max_retries = settings.max_retries

    def _ensure_kaggle_tools(self) -> None:
        if not self._needs_kaggle:
            import kaggle_architect.tools.kaggle_tools  # noqa: F401

            self._needs_kaggle = True

    @property
    def state(self) -> AgentState:
        return self._state

    def run(self, dataset_path: str, task: str) -> dict[str, Any]:
        self._console.rule("[bold blue]Kaggle Architect[/bold blue]")
        self._console.print(
            f"[bold]Model:[/bold] {self._llm_client.model_name}\n"
            f"[bold]Dataset:[/bold] {dataset_path}\n"
            f"[bold]Task:[/bold] {task}\n"
        )

        self._state = AgentState.ANALYSE
        analysis_result = self._phase_analyse(dataset_path)
        if self._state == AgentState.FAILED:
            return {"state": "FAILED", "error": analysis_result}

        self._state = AgentState.PLANIFICATION
        plan = self._phase_planification(task, str(analysis_result))
        if self._state == AgentState.FAILED:
            return {"state": "FAILED", "error": plan}

        self._state = AgentState.EXECUTION
        exec_result = self._phase_execution()

        if exec_result:
            self._state = AgentState.SUCCESS
            self._log_state("SUCCESS", "Task completed successfully!", "bold green")
            return {
                "state": "SUCCESS",
                "stdout": exec_result.stdout,
            }
        else:
            self._state = AgentState.FAILED
            self._log_state("FAILED", "Task could not be completed.", "bold red")
            return {"state": "FAILED"}

    def run_competition(
        self,
        competition: str,
        task: str | None = None,
        submit: bool = False,
    ) -> dict[str, Any]:
        self._ensure_kaggle_tools()
        self._console.rule("[bold blue]Kaggle Architect — Competition Mode[/bold blue]")
        self._console.print(
            f"[bold]Model:[/bold] {self._llm_client.model_name}\n"
            f"[bold]Competition:[/bold] {competition}\n"
            f"[bold]Auto-submit:[/bold] {submit}\n"
        )

        self._state = AgentState.ANALYSE
        self._log_state("ANALYSE", f"Downloading competition data: {competition}", "bold cyan")

        download_prompt = (
            f"Download the data for the Kaggle competition '{competition}' using the "
            f"download_competition tool. Then use get_dataset_summary to analyze the "
            f"downloaded train.csv file. Look in kaggle_data/{competition}/ for the files."
        )
        response = self._agent.think(download_prompt)

        if not response.content and not response.tool_calls:
            self._state = AgentState.FAILED
            self._log_state("FAILED", "Could not download competition data.", "bold red")
            return {"state": "FAILED"}

        self._state = AgentState.PLANIFICATION
        task_description = task or f"Build the best ML model for competition '{competition}'"
        self._log_state(
            "PLANIFICATION",
            f"Planning approach: {task_description}",
            "bold yellow",
        )

        plan_prompt = (
            f"You are working on Kaggle competition '{competition}'. "
            f"The data has been downloaded to kaggle_data/{competition}/.\n\n"
            f"Task: {task_description}\n\n"
            f"Steps:\n"
            f"1. Analyze the data files in kaggle_data/{competition}/\n"
            f"2. Build and train a model using run_code\n"
            f"3. Generate predictions on the test set\n"
            f"4. Create a submission CSV file (submission.csv in the current directory)\n"
        )
        if submit:
            plan_prompt += f"5. Use submit_competition to submit the file to '{competition}'\n"

        plan_prompt += "\nStart executing now. Write the code step by step using run_code."

        self._agent.think(plan_prompt)

        self._state = AgentState.EXECUTION
        self._log_state("EXÉCUTION", "Executing competition pipeline...", "bold magenta")

        execution_prompt = (
            "Continue executing the plan. If you haven't already, "
            "run the full ML pipeline using run_code: load data, preprocess, train, predict, "
            "and save submission.csv. "
        )
        if submit:
            execution_prompt += "Then submit using submit_competition. "

        execution_prompt += "Print the final results."

        response = self._agent.think(execution_prompt)

        self._state = AgentState.SUCCESS
        self._log_state("SUCCESS", "Competition pipeline completed!", "bold green")

        return {
            "state": "SUCCESS",
            "competition": competition,
            "submitted": submit,
        }

    def run_competition_kernel(
        self,
        competition: str,
        task: str | None = None,
        submit: bool = False,
        accelerator: str = "",
    ) -> dict[str, Any]:
        self._ensure_kaggle_tools()
        self._console.rule("[bold blue]Kaggle Architect — Remote Kernel Mode[/bold blue]")
        self._console.print(
            f"[bold]Model:[/bold] {self._llm_client.model_name}\n"
            f"[bold]Competition:[/bold] {competition}\n"
            f"[bold]Accelerator:[/bold] {accelerator or 'CPU'}\n"
            f"[bold]Auto-submit:[/bold] {submit}\n"
        )

        self._state = AgentState.ANALYSE
        self._log_state(
            "ANALYSE", f"Downloading data for local analysis: {competition}", "bold cyan"
        )

        download_prompt = (
            f"Download the data for '{competition}' using download_competition. "
            f"Then use get_dataset_summary on the train.csv in kaggle_data/{competition}/."
        )
        self._agent.think(download_prompt)

        self._state = AgentState.PLANIFICATION
        task_desc = task or f"Build the best ML model for '{competition}'"
        self._log_state("PLANIFICATION", f"Planning remote kernel: {task_desc}", "bold yellow")

        kernel_prompt = (
            f"You are working on Kaggle competition '{competition}'.\n\n"
            f"Task: {task_desc}\n\n"
            f"IMPORTANT: You must use push_kernel to execute the code on Kaggle's servers.\n"
            f"Write a COMPLETE standalone Python script that:\n"
            f"1. Reads data from '../input/' (Kaggle's data path)\n"
            f"2. Does full EDA, preprocessing, feature engineering\n"
            f"3. Trains a model and generates predictions\n"
            f"4. Saves submission.csv\n\n"
            f"Do NOT use get_kernel_status or get_kernel_output. I will handle that.\n"
            f"Just push the kernel with push_kernel and return the code you wrote.\n\n"
        )
        if accelerator:
            kernel_prompt += f"Use accelerator='{accelerator}' for GPU/TPU.\n"

        self._agent.think(kernel_prompt)

        self._state = AgentState.EXECUTION

        kernel_ref, kernel_dir, original_code = self._extract_kernel_info()
        if not kernel_ref or not original_code:
            self._log_state(
                "EXÉCUTION",
                "Pushing kernel via direct API (agent didn't push yet)...",
                "bold magenta",
            )

            code_response = self._agent.think_raw(
                "Return ONLY the complete Python code for the Kaggle kernel "
                "in a single ```python``` block. No other text."
            )
            original_code = extract_code_from_response(code_response.content or "")

            if not original_code:
                self._state = AgentState.FAILED
                self._log_state("FAILED", "Could not generate kernel code.", "bold red")
                return {"state": "FAILED", "competition": competition}

            self._log_state("EXÉCUTION", "Pushing kernel to Kaggle...", "bold magenta")
            push_result = push_kernel(
                code=original_code,
                competition=competition,
                accelerator=accelerator,
            )
            kernel_ref = push_result["kernel_ref"]
            kernel_dir = push_result["kernel_dir"]
            self._console.print(f"  [green]{push_result['message']}[/green]")

        self._log_state(
            "EXÉCUTION",
            f"Polling kernel: {kernel_ref} (with auto-healing)...",
            "bold magenta",
        )

        poll_result = poll_kernel_status(
            kernel_ref=kernel_ref,
            poll_interval=15,
            max_wait=3600,
            console=self._console,
        )

        if poll_result["status"] == "complete":
            self._log_state("SUCCESS", "Kernel completed on first attempt!", "bold green")
            from kaggle_architect.kaggle_api.client import get_kernel_output as api_get_output

            output = api_get_output(kernel_ref)
            self._console.print(output)

            if submit:
                self._submit_from_output(kernel_ref, competition)

            self._state = AgentState.SUCCESS
            return {
                "state": "SUCCESS",
                "competition": competition,
                "mode": "remote_kernel",
                "attempts": 1,
                "submitted": submit,
            }

        if poll_result["status"] == "error":
            self._log_state(
                "SELF-HEALING",
                "Kernel failed! Starting auto-healing loop...",
                "bold yellow",
            )
            error_log = poll_result.get("error_log", "Unknown error")
            self._console.print("  [red]Error log (first 300 chars):[/red]")
            self._console.print(f"  [dim]{error_log[:300]}[/dim]")

            healing_result = kernel_self_heal(
                agent=self._agent,
                kernel_ref=kernel_ref,
                kernel_dir=str(kernel_dir or ""),
                original_code=original_code,
                error_log=error_log,
                console=self._console,
                max_retries=self._max_retries,
                poll_interval=15,
                max_wait_per_attempt=3600,
            )

            if healing_result["status"] == "success":
                self._console.print(
                    "  [bold green]"
                    f"Kernel healed after {healing_result['attempts']} attempt(s)!"
                    "[/bold green]"
                )

                if submit:
                    self._submit_from_output(kernel_ref, competition)

                self._state = AgentState.SUCCESS
                self._log_state("SUCCESS", "Remote kernel pipeline completed!", "bold green")
                return {
                    "state": "SUCCESS",
                    "competition": competition,
                    "mode": "remote_kernel",
                    "attempts": healing_result["attempts"] + 1,
                    "submitted": submit,
                }

            self._state = AgentState.FAILED
            self._log_state(
                "FAILED",
                f"Kernel self-healing failed after {healing_result['attempts']} attempts.",
                "bold red",
            )
            return {
                "state": "FAILED",
                "competition": competition,
                "mode": "remote_kernel",
                "error_log": healing_result.get("error_log"),
            }

        self._state = AgentState.FAILED
        self._log_state("FAILED", "Kernel timed out.", "bold red")
        return {"state": "FAILED", "competition": competition, "mode": "remote_kernel"}

    def _extract_kernel_info(self) -> tuple[str | None, str | None, str | None]:
        import json as _json

        kernel_ref = None
        kernel_dir = None
        original_code = None

        for msg in reversed(self._agent.messages):
            if msg.get("role") == "tool":
                content = msg.get("content", "")
                if '"kernel_ref"' in content and '"pushed"' in content:
                    try:
                        data = _json.loads(content)
                        kernel_ref = data.get("kernel_ref")
                        kernel_dir = data.get("kernel_dir")
                    except _json.JSONDecodeError:
                        pass
                    break

        if kernel_ref:
            for msg in reversed(self._agent.messages):
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        func = tc.get("function", {})
                        if func.get("name") == "push_kernel":
                            args = _json.loads(func.get("arguments", "{}"))
                            original_code = args.get("code")
                            break
                    if original_code:
                        break

        return kernel_ref, kernel_dir, original_code

    def _submit_from_output(self, kernel_ref: str, competition: str) -> None:
        from kaggle_architect.kaggle_api.client import get_kernel_output as api_get_output
        from kaggle_architect.kaggle_api.client import submit_competition as api_submit

        self._log_state("SUBMIT", f"Downloading output from {kernel_ref}...", "bold cyan")
        output = api_get_output(kernel_ref, file_pattern=".*\\.csv$")
        self._console.print(f"  {output}")

        import glob

        output_dir = f"kaggle_data/kernels_output/{kernel_ref.replace('/', '_')}"
        csv_files = glob.glob(f"{output_dir}/**/*submission*.csv", recursive=True)
        if not csv_files:
            csv_files = glob.glob(f"{output_dir}/**/*.csv", recursive=True)

        if csv_files:
            submission_path = csv_files[0]
            self._log_state(
                "SUBMIT",
                f"Submitting {submission_path} to {competition}...",
                "bold green",
            )
            result = api_submit(competition, submission_path, "Auto-submitted by Kaggle Architect")
            self._console.print(f"  [green]{result}[/green]")
        else:
            self._console.print("  [yellow]No CSV submission file found in kernel output.[/yellow]")

    def _log_state(self, label: str, message: str, style: str = "") -> None:
        tag = f"[{style}][{label}][/{style}]" if style else f"[{label}]"
        self._console.print(f"\n{tag} {message}")

    def _phase_analyse(self, dataset_path: str) -> str | dict:
        self._log_state("ANALYSE", f"Loading dataset: {dataset_path}", "bold cyan")
        try:
            df = self._data_manager.load(dataset_path)
            info = self._data_manager.summary(df, dataset_path)
        except Exception as exc:
            self._log_state(
                "ANALYSE",
                f"Failed to load dataset: {exc}",
                "bold red",
            )
            self._state = AgentState.FAILED
            return {"error": str(exc)}

        self._console.print(
            f"  Shape: {info.shape[0]} rows x {info.shape[1]} columns\n"
            f"  Format: {info.format} | Size: {info.file_size_mb} MB"
            + (f" (sampled {info.sample_rows} rows)" if info.sample_used else "")
        )

        analysis_prompt = (
            f"Analyze the following dataset and provide insights:\n\n"
            f"File: {info.file_path}\n"
            f"Shape: {info.shape[0]} rows, {info.shape[1]} columns\n"
            f"Columns: {', '.join(info.columns)}\n"
            f"Data types: {info.dtypes}\n"
            f"Null counts: {info.null_counts}\n"
            f"First rows:\n{info.head_json}\n"
            f"Statistics:\n{info.describe_json}\n\n"
            f"Provide a concise analysis of this dataset."
        )

        self._log_state("ANALYSE", "Sending dataset summary to LLM...", "bold cyan")
        response = self._agent.think_raw(analysis_prompt)

        if response.content:
            self._console.print(self._console.render_str(f"  [dim]{response.content[:500]}[/dim]"))
            return response.content

        self._state = AgentState.FAILED
        return {"error": "LLM returned no analysis"}

    def _phase_planification(self, task: str, analysis: str) -> str | dict:
        self._log_state("PLANIFICATION", f"Planning approach for: {task}", "bold yellow")

        plan_prompt = (
            f"Based on the dataset analysis:\n\n{analysis}\n\n"
            f"The user wants to: {task}\n\n"
            f"Provide a clear, step-by-step plan. Then start executing "
            f"the first step using the run_code tool."
        )

        response = self._agent.think(plan_prompt)

        if response.content:
            self._console.print(self._console.render_str(f"  [dim]{response.content[:500]}[/dim]"))
            return response.content

        self._state = AgentState.FAILED
        return {"error": "LLM returned no plan"}

    def _phase_execution(self) -> ExecutionResult | None:
        self._log_state("EXÉCUTION", "Executing generated code...", "bold magenta")

        last_code = self._extract_last_code()
        if not last_code:
            self._log_state(
                "EXÉCUTION",
                "No code was generated. Asking LLM to produce code...",
                "bold yellow",
            )
            response = self._agent.think(
                "Please generate and execute the Python code to solve this task. "
                "Use the run_code tool."
            )
            last_code = self._extract_last_code()

        if not last_code:
            prompt = (
                "Write a complete Python script to solve the task. "
                "Return ONLY the code in a ```python``` block."
            )
            response = self._agent.think_raw(prompt)
            if response.content:
                last_code = extract_code_from_response(response.content)

        if not last_code:
            self._log_state("EXÉCUTION", "Failed to generate any code.", "bold red")
            return None

        result = self._executor.run(last_code)

        if result.success:
            self._console.print("  [green]Code executed successfully[/green]")
            if result.stdout:
                self._console.print(f"  Output:\n{result.stdout[:1000]}")
            return result

        self._console.print(f"  [red]Code failed: {result.stderr[:200]}[/red]")
        self._log_state(
            "SELF-HEALING",
            f"Starting self-healing (max {self._max_retries} attempts)...",
            "bold yellow",
        )

        healing_result = self_heal(
            agent=self._agent,
            code=last_code,
            error_traceback=result.traceback_str,
            executor=self._executor,
            max_retries=self._max_retries,
        )

        if healing_result.success:
            self._console.print("  [green]Self-healing succeeded![/green]")
            if healing_result.stdout:
                self._console.print(f"  Output:\n{healing_result.stdout[:1000]}")
            return healing_result

        self._console.print(f"  [red]Self-healing failed after {self._max_retries} attempts[/red]")
        return None

    def _extract_last_code(self) -> str | None:
        for msg in reversed(self._agent.messages):
            if msg.get("role") == "tool":
                content = msg.get("content", "")
                if '"success": true' in content or '"success":false' in content:
                    for prev_msg in reversed(self._agent.messages):
                        if prev_msg.get("role") == "assistant" and prev_msg.get("tool_calls"):
                            for tc in prev_msg["tool_calls"]:
                                func = tc.get("function", {})
                                if func.get("name") == "run_code":
                                    import json

                                    args = json.loads(func.get("arguments", "{}"))
                                    return args.get("code")
                    return None
        return None
