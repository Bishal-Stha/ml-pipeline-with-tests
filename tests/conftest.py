"""Shared pytest fixtures for ml-pipeline-with-tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from pipeline.common import load_config
from pipeline.generate_data import generate_churn_dataframe


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def config() -> dict[str, Any]:
    return load_config(REPO_ROOT / "config.yaml")


@pytest.fixture()
def sample_csv_path() -> Path:
    return REPO_ROOT / "data" / "sample_churn.csv"


@pytest.fixture()
def sample_df(sample_csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(sample_csv_path)


@pytest.fixture()
def synthetic_csv(tmp_path: Path) -> Path:
    df = generate_churn_dataframe(n_rows=1200, seed=42)
    csv_path = tmp_path / "churn.csv"
    df.to_csv(csv_path, index=False)
    return csv_path
