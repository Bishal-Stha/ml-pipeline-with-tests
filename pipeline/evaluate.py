"""Evaluation stage: score staged candidate on validation set and optionally held-out test."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from pipeline.common import load_config, read_json, utc_now_iso, write_json
from pipeline.train import compute_binary_metrics


def _score_split(
    model: Any,
    split_csv: Path,
    feature_cols: list[str],
    target_col: str,
) -> dict[str, float]:
    df = pd.read_csv(split_csv)
    X = df[feature_cols]
    y = df[target_col].to_numpy(dtype=int)
    proba = model.predict_proba(X)[:, 1]
    return compute_binary_metrics(y, proba)


def evaluate_candidate(
    config: dict[str, Any],
    staging_dir: str | Path | None = None,
    include_test: bool = False,
) -> dict[str, Any]:
    """Evaluate the staged candidate model.

    Validation metrics drive the quality gate. Test metrics are computed only when
    include_test=True for final reporting and are never used for selection.
    """
    staging = Path(staging_dir or config["paths"]["staging_dir"])
    model_path = staging / "model.joblib"
    metrics_path = staging / "metrics.json"
    val_csv = staging / "splits" / "val.csv"
    test_csv = staging / "splits" / "test.csv"

    if not model_path.exists():
        raise FileNotFoundError(f"Staged model not found: {model_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Staged metrics not found: {metrics_path}")
    if not val_csv.exists():
        raise FileNotFoundError(f"Validation split not found: {val_csv}")

    model = joblib.load(model_path)
    meta = read_json(metrics_path)
    feature_cols = list(meta["feature_columns"])
    target_col = str(meta["target_column"])

    val_metrics = _score_split(model, val_csv, feature_cols, target_col)
    meta["val_metrics"] = val_metrics
    meta["evaluated_at"] = utc_now_iso()
    meta["test_set_used_for_selection"] = False

    if include_test:
        if not test_csv.exists():
            raise FileNotFoundError(f"Held-out test split not found: {test_csv}")
        meta["test_metrics"] = _score_split(model, test_csv, feature_cols, target_col)
        meta["test_metrics_note"] = (
            "Held-out test set reported for final diagnostics only; "
            "never used for model selection or quality gate."
        )

    write_json(metrics_path, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate staged candidate model.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--staging-dir", default=None, help="Staging directory")
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Also compute held-out test metrics for final reporting only",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    meta = evaluate_candidate(
        config=cfg,
        staging_dir=args.staging_dir,
        include_test=args.include_test,
    )
    metric = meta["primary_metric"]
    msg = (
        f"EVALUATED '{meta['model_name']}': "
        f"val_{metric}={meta['val_metrics'][metric]:.4f}"
    )
    if "test_metrics" in meta:
        msg += f", test_{metric}={meta['test_metrics'][metric]:.4f} (final reporting only)"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
