from __future__ import annotations

import json

import pandas as pd
import pytest

from kaggle_architect.core.data_manager import DataManager


@pytest.fixture
def sample_csv(tmp_path):
    df = pd.DataFrame(
        {
            "id": range(1, 101),
            "name": [f"user_{i}" for i in range(1, 101)],
            "age": [20 + (i % 50) for i in range(100)],
            "score": [50.0 + i for i in range(100)],
        }
    )
    path = tmp_path / "test.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def sample_json(tmp_path):
    data = [{"x": i, "y": i * 2} for i in range(10)]
    path = tmp_path / "test.json"
    with open(path, "w") as f:
        json.dump(data, f)
    return str(path)


@pytest.fixture
def dm():
    return DataManager(max_ram_mb=512, default_sample_rows=50)


class TestDataManager:
    def test_load_csv(self, dm, sample_csv):
        df = dm.load(sample_csv)
        assert df.shape == (100, 4)
        assert list(df.columns) == ["id", "name", "age", "score"]

    def test_load_csv_with_sampling(self, dm, sample_csv):
        df = dm.load(sample_csv, sample_rows=10)
        assert len(df) <= 10

    def test_load_json(self, dm, sample_json):
        df = dm.load(sample_json)
        assert df.shape == (10, 2)

    def test_unsupported_format(self, dm, tmp_path):
        path = tmp_path / "test.xyz"
        path.write_text("data")
        with pytest.raises(ValueError, match="Unsupported file format"):
            dm.load(str(path))

    def test_summary(self, dm, sample_csv):
        df = dm.load(sample_csv)
        info = dm.summary(df, sample_csv)
        assert info.shape == (100, 4)
        assert info.format == ".csv"
        assert "id" in info.columns
        assert isinstance(info.null_counts, dict)
        assert isinstance(info.head_json, str)
        assert isinstance(info.describe_json, str)

    def test_detect_format_csv(self, dm):
        assert dm._detect_format("data.csv") == ".csv"

    def test_detect_format_excel(self, dm):
        assert dm._detect_format("data.xlsx") == ".xlsx"

    def test_detect_format_parquet(self, dm):
        assert dm._detect_format("data.parquet") == ".parquet"
