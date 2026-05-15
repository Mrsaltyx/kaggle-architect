from __future__ import annotations

import json

from kaggle_architect.kaggle_api.client import (
    download_competition,
    download_dataset,
    get_kernel_output,
    get_kernel_status,
    get_leaderboard,
    list_competitions,
    list_submissions,
    push_kernel,
    submit_competition,
)
from kaggle_architect.tools.definitions import (
    DOWNLOAD_COMPETITION_SCHEMA,
    DOWNLOAD_DATASET_SCHEMA,
    GET_KERNEL_OUTPUT_SCHEMA,
    GET_KERNEL_STATUS_SCHEMA,
    GET_LEADERBOARD_SCHEMA,
    LIST_COMPETITIONS_SCHEMA,
    LIST_SUBMISSIONS_SCHEMA,
    PUSH_KERNEL_SCHEMA,
    SUBMIT_COMPETITION_SCHEMA,
)
from kaggle_architect.tools.registry import tool


@tool(
    name="list_competitions",
    description=(
        "Search and list Kaggle competitions. Returns competition slug, title, "
        "reward, deadline, team count, and URL. Use the slug for all other competition operations."
    ),
    parameters_schema=LIST_COMPETITIONS_SCHEMA,
)
def kaggle_list_competitions(
    search: str = "",
    category: str = "all",
    sort_by: str = "latestDeadline",
    page: int = 1,
) -> str:
    results = list_competitions(search=search, category=category, sort_by=sort_by, page=page)
    return json.dumps(results, indent=2, ensure_ascii=False, default=str)


@tool(
    name="download_competition",
    description=(
        "Download all data files for a Kaggle competition. "
        "Provide the competition slug (e.g. 'titanic'). "
        "Files are saved to the kaggle_data/<competition>/ directory."
    ),
    parameters_schema=DOWNLOAD_COMPETITION_SCHEMA,
)
def kaggle_download_competition(competition: str, file_name: str | None = None) -> str:
    return download_competition(competition=competition, file_name=file_name)


@tool(
    name="download_dataset",
    description=(
        "Download a Kaggle dataset. Provide dataset slug in format 'owner/dataset-name'. "
        "Files are saved to kaggle_data/datasets/<owner_dataset>/ directory and auto-unzipped."
    ),
    parameters_schema=DOWNLOAD_DATASET_SCHEMA,
)
def kaggle_download_dataset(dataset: str, file_name: str | None = None) -> str:
    return download_dataset(dataset=dataset, file_name=file_name)


@tool(
    name="submit_competition",
    description=(
        "Submit predictions to a Kaggle competition. "
        "Provide the competition slug and the path to the submission CSV file."
    ),
    parameters_schema=SUBMIT_COMPETITION_SCHEMA,
)
def kaggle_submit_competition(
    competition: str,
    file_path: str,
    message: str = "Submitted via Kaggle Architect",
) -> str:
    return submit_competition(competition=competition, file_path=file_path, message=message)


@tool(
    name="get_leaderboard",
    description=("Get the top 20 entries of a Kaggle competition leaderboard."),
    parameters_schema=GET_LEADERBOARD_SCHEMA,
)
def kaggle_get_leaderboard(competition: str) -> str:
    results = get_leaderboard(competition=competition)
    return json.dumps(results, indent=2, ensure_ascii=False, default=str)


@tool(
    name="list_submissions",
    description=("List your past submissions for a Kaggle competition, including scores."),
    parameters_schema=LIST_SUBMISSIONS_SCHEMA,
)
def kaggle_list_submissions(competition: str) -> str:
    results = list_submissions(competition=competition)
    return json.dumps(results, indent=2, ensure_ascii=False, default=str)


@tool(
    name="push_kernel",
    description=(
        "Push a Python script to Kaggle as a kernel and execute it on their servers. "
        "Can optionally attach competition data and request GPU/TPU accelerators. "
        "Returns the kernel URL where you can monitor execution."
    ),
    parameters_schema=PUSH_KERNEL_SCHEMA,
)
def kaggle_push_kernel(
    code: str,
    slug: str = "",
    title: str = "Kaggle Architect Kernel",
    competition: str = "",
    dataset_slugs: list[str] | None = None,
    accelerator: str = "",
) -> str:
    result = push_kernel(
        code=code,
        slug=slug,
        title=title,
        competition=competition,
        dataset_slugs=dataset_slugs,
        accelerator=accelerator,
    )
    return json.dumps(result, indent=2, ensure_ascii=False)


@tool(
    name="get_kernel_output",
    description=(
        "Download the output files from a Kaggle kernel execution. "
        "Provide the kernel in 'owner/kernel-slug' format."
    ),
    parameters_schema=GET_KERNEL_OUTPUT_SCHEMA,
)
def kaggle_get_kernel_output(kernel: str, file_pattern: str | None = None) -> str:
    return get_kernel_output(kernel=kernel, file_pattern=file_pattern)


@tool(
    name="get_kernel_status",
    description=(
        "Check the execution status of a Kaggle kernel. "
        "Returns status: 'running', 'complete', 'error', etc."
    ),
    parameters_schema=GET_KERNEL_STATUS_SCHEMA,
)
def kaggle_get_kernel_status(kernel: str) -> str:
    result = get_kernel_status(kernel=kernel)
    return json.dumps(result, indent=2, ensure_ascii=False)
