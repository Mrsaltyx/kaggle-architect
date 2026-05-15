from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from kaggle_architect.models.schemas import DatasetInfo

_READERS: dict[str, tuple[str, dict]] = {
    ".csv": ("read_csv", {}),
    ".xlsx": ("read_excel", {"engine": "openpyxl"}),
    ".xls": ("read_excel", {"engine": "openpyxl"}),
    ".parquet": ("read_parquet", {}),
    ".json": ("read_json", {}),
    ".jsonl": ("read_json", {"lines": True}),
}


class DataManager:
    def __init__(self, max_ram_mb: int = 512, default_sample_rows: int = 1000) -> None:
        self._max_ram_bytes = max_ram_mb * 1024 * 1024
        self._default_sample_rows = default_sample_rows

    @staticmethod
    def _detect_format(path: str) -> str:
        suffix = Path(path).suffix.lower()
        if suffix not in _READERS:
            supported = ", ".join(_READERS.keys())
            raise ValueError(f"Unsupported file format: '{suffix}'. Supported: {supported}")
        return suffix

    def _should_sample(self, path: str) -> tuple[bool, float]:
        try:
            file_size = os.path.getsize(path)
        except OSError:
            return False, 0.0
        size_mb = file_size / (1024 * 1024)
        return file_size > self._max_ram_bytes, size_mb

    def load(
        self,
        path: str,
        sample_rows: int | None = None,
    ) -> pd.DataFrame:
        fmt = self._detect_format(path)
        reader_name, extra_kwargs = _READERS[fmt]

        needs_sampling, size_mb = self._should_sample(path)
        nrows = sample_rows

        if needs_sampling and nrows is None:
            nrows = self._default_sample_rows

        reader_func = getattr(pd, reader_name)
        kwargs: dict = {**extra_kwargs}

        if reader_name == "read_csv" and nrows is not None:
            kwargs["nrows"] = nrows
        elif reader_name == "read_excel" and nrows is not None:
            kwargs["nrows"] = nrows
        elif nrows is not None:
            pass

        if reader_name in ("read_csv",):
            kwargs.setdefault("encoding", "utf-8")
            kwargs.setdefault("on_bad_lines", "warn")

        df = reader_func(path, **kwargs)

        if nrows is not None and reader_name not in ("read_csv", "read_excel"):
            df = df.head(nrows)

        return df

    def summary(self, df: pd.DataFrame, path: str) -> DatasetInfo:
        fmt = self._detect_format(path)
        sample_used, size_mb = self._should_sample(path)

        describe_df = df.describe(include="all").fillna("")
        null_counts = df.isnull().sum().to_dict()


        return DatasetInfo(
            file_path=str(path),
            format=fmt,
            shape=df.shape,
            columns=list(df.columns),
            dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
            head_json=df.head(5).to_json(orient="records") or "[]",
            null_counts={k: int(v) for k, v in null_counts.items()},
            describe_json=describe_df.to_json(orient="columns") or "{}",
            sample_used=sample_used,
            sample_rows=self._default_sample_rows if sample_used else None,
            file_size_mb=round(size_mb, 2),
        )
