"""Tests for champion inference and input validation (pipeline/predict.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pipeline.predict import predict_dataframe
from pipeline.run import run_pipeline


def _train_and_promote(synthetic_csv: Path, tmp_path: Path, config: dict[str, Any]) -> Path:
    staging = tmp_path / "staging"
    registry = tmp_path / "registry"
    report = tmp_path / "val_report.json"
    res = run_pipeline(
        config=config,
        data_path=synthetic_csv,
        model_name="logreg",
        staging_dir=staging,
        registry_dir=registry,
        report_path=report,
    )
    assert res["promoted"] is True
    return registry


def test_predict_output_shape_and_dtypes(
    synthetic_csv: Path, sample_df: pd.DataFrame, tmp_path: Path, config: dict[str, Any]
) -> None:
    registry = _train_and_promote(synthetic_csv, tmp_path, config)
    features_only = sample_df.drop(columns=["churn"])

    preds = predict_dataframe(features_only, config, registry_dir=registry)
    assert len(preds) == len(features_only)
    assert list(preds.columns) == ["customer_id", "predicted_churn", "churn_probability"]
    assert pd.api.types.is_integer_dtype(preds["predicted_churn"])
    assert pd.api.types.is_float_dtype(preds["churn_probability"])
    assert set(preds["predicted_churn"].unique()).issubset({0, 1})
    assert np.all((preds["churn_probability"] >= 0.0) & (preds["churn_probability"] <= 1.0))
    assert preds.attrs["model_version"] == "v1"


def test_predict_rejects_invalid_input(
    synthetic_csv: Path, sample_df: pd.DataFrame, tmp_path: Path, config: dict[str, Any]
) -> None:
    registry = _train_and_promote(synthetic_csv, tmp_path, config)
    bad = sample_df.drop(columns=["churn"]).copy()
    bad.loc[0, "payment_method"] = "barter"

    with pytest.raises(ValueError, match="failed data contract validation"):
        predict_dataframe(bad, config, registry_dir=registry)


def test_predict_errors_when_no_champion(
    sample_df: pd.DataFrame, tmp_path: Path, config: dict[str, Any]
) -> None:
    empty_registry = tmp_path / "empty_registry"
    with pytest.raises(FileNotFoundError, match="No promoted champion"):
        predict_dataframe(sample_df.drop(columns=["churn"]), config, registry_dir=empty_registry)
