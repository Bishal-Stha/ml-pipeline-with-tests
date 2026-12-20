"""Data contract validator for training and inference CSV/DataFrame inputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.common import load_config, sha256_file, utc_now_iso, write_json


def _is_string_like_series(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
    )


def _check_dtype(series: pd.Series, expected_dtype: str) -> tuple[bool, str]:
    non_null = series.dropna()
    actual = str(series.dtype)
    if len(non_null) == 0:
        return True, f"all null (dtype={actual})"

    if expected_dtype == "string":
        if not _is_string_like_series(series):
            return False, f"expected string, got {actual}"
        return True, actual

    if expected_dtype == "category":
        if not (
            _is_string_like_series(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            return False, f"expected category/string, got {actual}"
        return True, actual

    if expected_dtype == "int":
        if pd.api.types.is_bool_dtype(series.dtype):
            return False, f"expected int, got {actual}"
        if pd.api.types.is_integer_dtype(series.dtype):
            return True, actual
        # CSV columns declared int become float64 when nulls are present.
        if pd.api.types.is_float_dtype(series.dtype):
            values = non_null.to_numpy(dtype=float)
            if np.all(np.isfinite(values)) and np.all(np.isclose(values, np.round(values))):
                return True, f"{actual} (integer-valued with nulls)"
            return False, f"expected int, got non-integer values in {actual}"
        return False, f"expected int, got {actual}"

    if expected_dtype == "float":
        if pd.api.types.is_bool_dtype(series.dtype):
            return False, f"expected float, got {actual}"
        if pd.api.types.is_numeric_dtype(series.dtype):
            return True, actual
        return False, f"expected float, got {actual}"

    return False, f"unsupported contract dtype '{expected_dtype}'"


def validate_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any],
    require_target: bool = True,
    source: str = "<in-memory>",
) -> dict[str, Any]:
    """Validate a DataFrame against the data contract in config.yaml."""
    contract = config["data_contract"]
    target_col = contract["target_column"]
    col_specs: dict[str, dict[str, Any]] = dict(contract["columns"])

    if not require_target:
        col_specs = {k: v for k, v in col_specs.items() if k != target_col}

    errors: list[str] = []
    column_reports: dict[str, dict[str, Any]] = {}

    expected_cols = set(col_specs.keys())
    actual_cols = set(df.columns)
    missing_cols = sorted(expected_cols - actual_cols)
    extra_cols = sorted(actual_cols - expected_cols)

    if len(df) == 0:
        errors.append("Dataset is empty (0 rows).")

    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
    if extra_cols:
        errors.append(f"Unexpected extra columns: {extra_cols}")

    dup_rate = float(df.duplicated().mean()) if len(df) > 0 else 0.0
    max_dup_rate = float(contract.get("max_duplicate_rate", 1.0))
    if dup_rate > max_dup_rate:
        errors.append(
            f"Duplicate row rate {dup_rate:.4f} exceeds max_duplicate_rate {max_dup_rate:.4f}."
        )

    for col, spec in col_specs.items():
        if col not in df.columns:
            continue

        series = df[col]
        col_errors: list[str] = []

        dtype_ok, dtype_detail = _check_dtype(series, str(spec["dtype"]))
        if not dtype_ok:
            col_errors.append(f"Column '{col}': dtype mismatch ({dtype_detail}).")

        null_rate = float(series.isna().mean()) if len(series) > 0 else 0.0
        max_null_rate = float(spec.get("max_null_rate", 1.0))
        if null_rate > max_null_rate:
            col_errors.append(
                f"Column '{col}': null rate {null_rate:.4f} exceeds max_null_rate {max_null_rate:.4f}."
            )

        non_null = series.dropna()
        if "allowed_values" in spec and len(non_null) > 0 and dtype_ok:
            allowed = set(spec["allowed_values"])
            observed = set(non_null.unique().tolist())
            invalid = sorted(observed - allowed, key=str)
            if invalid:
                col_errors.append(
                    f"Column '{col}': disallowed values {invalid[:10]} (allowed: {sorted(allowed, key=str)})."
                )

        if (
            spec["dtype"] in ("int", "float")
            and len(non_null) > 0
            and dtype_ok
            and pd.api.types.is_numeric_dtype(non_null.dtype)
        ):
            if "min" in spec:
                min_val = float(non_null.min())
                limit = float(spec["min"])
                if min_val < limit:
                    col_errors.append(
                        f"Column '{col}': minimum value {min_val} is below allowed min {limit}."
                    )
            if "max" in spec:
                max_val = float(non_null.max())
                limit = float(spec["max"])
                if max_val > limit:
                    col_errors.append(
                        f"Column '{col}': maximum value {max_val} exceeds allowed max {limit}."
                    )

        column_reports[col] = {
            "expected_dtype": spec["dtype"],
            "observed_dtype": dtype_detail,
            "null_rate": round(null_rate, 6),
            "max_null_rate": max_null_rate,
            "passed": len(col_errors) == 0,
            "errors": col_errors,
        }
        errors.extend(col_errors)

    # Extra explicit check on target labels when present and required
    if require_target and target_col in df.columns and "allowed_labels" in contract:
        non_null_target = df[target_col].dropna()
        if pd.api.types.is_numeric_dtype(non_null_target.dtype):
            allowed_labels = set(contract["allowed_labels"])
            invalid_labels = sorted(set(non_null_target.unique().tolist()) - allowed_labels, key=str)
            if invalid_labels:
                msg = f"Target '{target_col}': invalid labels {invalid_labels} (allowed: {sorted(allowed_labels, key=str)})."
                if msg not in errors:
                    errors.append(msg)

    report = {
        "timestamp": utc_now_iso(),
        "source": source,
        "require_target": require_target,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "duplicate_rate": round(dup_rate, 6),
        "max_duplicate_rate": max_dup_rate,
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "columns": column_reports,
    }
    return report


def validate_csv(
    csv_path: str | Path,
    config: dict[str, Any],
    report_path: str | Path | None = None,
    require_target: bool = True,
) -> dict[str, Any]:
    """Read a CSV, validate it against config, and optionally save a JSON report."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path)
    report = validate_dataframe(
        df=df,
        config=config,
        require_target=require_target,
        source=str(path),
    )
    report["data_sha256"] = sha256_file(path)

    if report_path is not None:
        write_json(report_path, report)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate CSV dataset against data contract.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--data", default=None, help="Path to CSV file to validate")
    parser.add_argument(
        "--report",
        default=None,
        help="Path to write JSON validation report",
    )
    parser.add_argument(
        "--no-target",
        action="store_true",
        help="Validate feature columns only (for inference inputs)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    data_path = args.data or cfg["paths"]["data_file"]
    report_path = args.report or str(Path(cfg["paths"]["reports_dir"]) / "validation_report.json")

    try:
        report = validate_csv(
            csv_path=data_path,
            config=cfg,
            report_path=report_path,
            require_target=not args.no_target,
        )
    except Exception as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return 1

    if not report["passed"]:
        print(f"VALIDATION FAILED ({report['error_count']} error(s)) for {data_path}:", file=sys.stderr)
        for err in report["errors"]:
            print(f"  - {err}", file=sys.stderr)
        print(f"Report written to {report_path}", file=sys.stderr)
        return 1

    print(
        f"VALIDATION PASSED: {data_path} "
        f"(rows={report['row_count']}, dup_rate={report['duplicate_rate']:.4f}, "
        f"report={report_path})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
