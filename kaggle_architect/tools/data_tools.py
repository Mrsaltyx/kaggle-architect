from __future__ import annotations

import json

from kaggle_architect.core.data_manager import DataManager
from kaggle_architect.tools.definitions import GET_DATASET_SUMMARY_SCHEMA, LOAD_DATASET_SCHEMA
from kaggle_architect.tools.registry import tool


def _get_data_manager() -> DataManager:
    from kaggle_architect.config import get_settings

    settings = get_settings()
    return DataManager(max_ram_mb=settings.max_ram_mb, default_sample_rows=settings.sample_rows)


@tool(
    name="get_dataset_summary",
    description=(
        "Load a dataset and return a comprehensive summary including shape, "
        "column types, first rows, null counts, and statistical description. "
        "Supports CSV, Excel (.xlsx), Parquet, and JSON files."
    ),
    parameters_schema=GET_DATASET_SUMMARY_SCHEMA,
)
def get_dataset_summary(path: str, sample_rows: int | None = None) -> str:
    dm = _get_data_manager()
    df = dm.load(path, sample_rows=sample_rows)
    info = dm.summary(df, path)
    return json.dumps(
        {
            "file_path": info.file_path,
            "format": info.format,
            "shape": list(info.shape),
            "columns": info.columns,
            "dtypes": info.dtypes,
            "head": json.loads(info.head_json),
            "null_counts": info.null_counts,
            "describe": json.loads(info.describe_json),
            "sample_used": info.sample_used,
            "sample_rows": info.sample_rows,
            "file_size_mb": round(info.file_size_mb, 2),
        },
        indent=2,
        ensure_ascii=False,
    )


@tool(
    name="load_dataset",
    description=(
        "Load a dataset into memory and return a preview. "
        "Automatically handles large files by sampling. "
        "Supports CSV, Excel (.xlsx), Parquet, and JSON."
    ),
    parameters_schema=LOAD_DATASET_SCHEMA,
)
def load_dataset(path: str, sample_rows: int | None = None) -> str:
    dm = _get_data_manager()
    df = dm.load(path, sample_rows=sample_rows)
    return json.dumps(
        {
            "message": f"Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns",
            "shape": list(df.shape),
            "columns": list(df.columns),
            "preview": json.loads(df.head(5).to_json(orient="records") or "[]"),
        },
        indent=2,
        ensure_ascii=False,
    )
