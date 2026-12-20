"""Tests for data contract validation (pipeline/validate.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.validate import main as validate_main
from pipeline.validate import validate_dataframe


def test_committed_sample_csv_passes(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    report = validate_dataframe(sample_df, config, require_target=True)
    assert report["passed"] is True
    assert report["errors"] == []
    assert report["row_count"] == 200


def test_missing_column_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.drop(columns=["tenure_months"])
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert "tenure_months" in report["missing_columns"]
    assert any("Missing required columns" in e for e in report["errors"])


def test_extra_column_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.copy()
    broken["unexpected_col"] = 1
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert "unexpected_col" in report["extra_columns"]


def test_wrong_dtype_string_in_numeric_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.copy()
    broken["monthly_charges"] = "not-a-number"
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert any("monthly_charges" in e and "dtype mismatch" in e for e in report["errors"])


def test_non_integer_float_in_int_column_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.copy()
    broken["tenure_months"] = broken["tenure_months"].astype(float) + 0.5
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert any("tenure_months" in e and "dtype mismatch" in e for e in report["errors"])


def test_bad_target_label_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.copy()
    broken.loc[0, "churn"] = 2
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert any("churn" in e and ("disallowed values" in e or "invalid labels" in e) for e in report["errors"])


def test_bad_category_value_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.copy()
    broken.loc[0, "contract_type"] = "lifetime"
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert any("contract_type" in e and "disallowed values" in e for e in report["errors"])


def test_high_null_rate_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.copy()
    broken.loc[:29, "total_charges"] = np.nan  # 15% null > 3% allowed
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert any("total_charges" in e and "null rate" in e for e in report["errors"])


def test_negative_range_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = sample_df.copy()
    broken.loc[0, "monthly_charges"] = -12.5
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert any("monthly_charges" in e and "below allowed min" in e for e in report["errors"])


def test_excessive_duplicates_fails(sample_df: pd.DataFrame, config: dict[str, Any]) -> None:
    broken = pd.concat([sample_df, sample_df.iloc[:15]], ignore_index=True)
    report = validate_dataframe(broken, config)
    assert report["passed"] is False
    assert any("Duplicate row rate" in e for e in report["errors"])


def test_require_target_false_allows_missing_target(
    sample_df: pd.DataFrame, config: dict[str, Any]
) -> None:
    features_only = sample_df.drop(columns=["churn"])
    report = validate_dataframe(features_only, config, require_target=False)
    assert report["passed"] is True


def test_validate_cli_exits_nonzero_and_writes_report(
    sample_df: pd.DataFrame, tmp_path: Path
) -> None:
    bad_csv = tmp_path / "bad.csv"
    report_path = tmp_path / "val_report.json"
    sample_df.drop(columns=["auto_pay"]).to_csv(bad_csv, index=False)

    exit_code = validate_main(["--data", str(bad_csv), "--report", str(report_path)])
    assert exit_code == 1
    assert report_path.exists()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["passed"] is False
    assert "auto_pay" in saved["missing_columns"]
