from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GetDatasetSummaryInput(BaseModel):
    path: str = Field(description="Path to the dataset file (CSV, Excel, Parquet, or JSON)")
    sample_rows: int | None = Field(
        default=None,
        description="Number of rows to sample. If None, uses config default.",
    )


class LoadDatasetInput(BaseModel):
    path: str = Field(description="Path to the dataset file (CSV, Excel, Parquet, or JSON)")
    sample_rows: int | None = Field(
        default=None,
        description="Number of rows to load. If None, loads all.",
    )


class RunCodeInput(BaseModel):
    code: str = Field(description="Python code to execute")
    description: str = Field(default="", description="Brief description of what the code does")


GET_DATASET_SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Path to the dataset file (CSV, Excel, Parquet, or JSON)",
        },
        "sample_rows": {
            "type": ["integer", "null"],
            "description": "Number of rows to sample. If None, uses config default.",
        },
    },
    "required": ["path"],
}

LOAD_DATASET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Path to the dataset file (CSV, Excel, Parquet, or JSON)",
        },
        "sample_rows": {
            "type": ["integer", "null"],
            "description": "Number of rows to load. If None, loads all.",
        },
    },
    "required": ["path"],
}

RUN_CODE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "description": "Python code to execute",
        },
        "description": {
            "type": "string",
            "description": "Brief description of what the code does",
        },
    },
    "required": ["code"],
}

LIST_COMPETITIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "search": {
            "type": "string",
            "description": "Search term to filter competitions",
        },
        "category": {
            "type": "string",
            "enum": [
                "all",
                "featured",
                "research",
                "recruitment",
                "gettingStarted",
                "masters",
                "playground",
            ],
            "description": "Filter by competition category",
        },
        "sort_by": {
            "type": "string",
            "enum": [
                "grouped",
                "prize",
                "earliestDeadline",
                "latestDeadline",
                "numberOfTeams",
                "recentlyCreated",
            ],
            "description": "Sort competitions by criterion",
        },
        "page": {
            "type": "integer",
            "description": "Page number for results (default: 1)",
        },
    },
    "required": [],
}

DOWNLOAD_COMPETITION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "competition": {
            "type": "string",
            "description": (
                "Competition URL suffix "
                "(e.g. 'titanic', 'house-prices-advanced-regression-techniques')"
            ),
        },
        "file_name": {
            "type": ["string", "null"],
            "description": "Specific file to download (downloads all if not specified)",
        },
    },
    "required": ["competition"],
}

DOWNLOAD_DATASET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "dataset": {
            "type": "string",
            "description": (
                "Dataset URL suffix in format 'owner/dataset-name' "
                "(e.g. 'kerneler/brazilian-bird-observation-metadata-from-wikiaves')"
            ),
        },
        "file_name": {
            "type": ["string", "null"],
            "description": "Specific file to download (downloads all if not specified)",
        },
    },
    "required": ["dataset"],
}

SUBMIT_COMPETITION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "competition": {
            "type": "string",
            "description": "Competition URL suffix",
        },
        "file_path": {
            "type": "string",
            "description": "Path to the submission CSV file",
        },
        "message": {
            "type": "string",
            "description": "Submission message",
        },
    },
    "required": ["competition", "file_path"],
}

GET_LEADERBOARD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "competition": {
            "type": "string",
            "description": "Competition URL suffix",
        },
    },
    "required": ["competition"],
}

LIST_SUBMISSIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "competition": {
            "type": "string",
            "description": "Competition URL suffix",
        },
    },
    "required": ["competition"],
}

PUSH_KERNEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "description": "Complete Python script to run on Kaggle",
        },
        "slug": {
            "type": "string",
            "description": "Kernel URL slug (auto-generated if empty)",
        },
        "title": {
            "type": "string",
            "description": "Kernel title on Kaggle",
        },
        "competition": {
            "type": "string",
            "description": "Competition slug to attach as data source",
        },
        "dataset_slugs": {
            "type": "array",
            "items": {"type": "string"},
            "description": "List of dataset slugs (format: 'owner/dataset-name') to attach",
        },
        "accelerator": {
            "type": "string",
            "description": (
                "Accelerator to use. "
                "Options: '' (none), 'NvidiaTeslaP100', 'NvidiaTeslaT4', "
                "'NvidiaTeslaA100', 'TpuV5E8', etc."
            ),
        },
    },
    "required": ["code"],
}

GET_KERNEL_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kernel": {
            "type": "string",
            "description": "Kernel reference in format 'owner/kernel-slug'",
        },
        "file_pattern": {
            "type": ["string", "null"],
            "description": "Regex pattern to filter output files (e.g. '.*\\.csv$')",
        },
    },
    "required": ["kernel"],
}

GET_KERNEL_STATUS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kernel": {
            "type": "string",
            "description": "Kernel reference in format 'owner/kernel-slug'",
        },
    },
    "required": ["kernel"],
}
