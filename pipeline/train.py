"""Training stage: leak-free stratified split and sklearn Pipeline training."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline.common import load_config, sha256_file, utc_now_iso, write_json


def split_dataset(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a fixed-seed stratified train/val/test split.

    The held-out test split is isolated and never used during fitting or selection.
    """
    target_col = config["data_contract"]["target_column"]
    split_cfg = config["split"]
    seed = int(split_cfg["random_seed"])
    test_size = float(split_cfg["test_size"])
    val_size = float(split_cfg["val_size"])

    if not (0.0 < test_size < 0.5 and 0.0 < val_size < 0.5 and test_size + val_size < 0.9):
        raise ValueError(f"Invalid split sizes: test_size={test_size}, val_size={val_size}")

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[target_col],
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val_df[target_col],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_estimator(model_name: str, config: dict[str, Any]) -> Any:
    """Instantiate a configured sklearn classifier."""
    models_cfg = config["training"]["models"]
    if model_name not in models_cfg:
        available = ", ".join(sorted(models_cfg.keys()))
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")

    spec = models_cfg[model_name]
    model_type = spec["type"]
    params = dict(spec.get("params", {}))
    seed = int(config["training"]["random_seed"])

    if model_type == "dummy":
        return DummyClassifier(random_state=seed, **params)
    if model_type == "logreg":
        return LogisticRegression(random_state=seed, **params)
    if model_type == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **params)

    raise ValueError(f"Unsupported model type '{model_type}' for '{model_name}'")


def build_pipeline(model_name: str, config: dict[str, Any]) -> Pipeline:
    """Build an sklearn Pipeline with preprocessing fit strictly inside the pipeline."""
    feat_cfg = config["features"]
    numeric_cols = list(feat_cfg["numeric"])
    categorical_cols = list(feat_cfg["categorical"])

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    estimator = build_estimator(model_name, config)
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def compute_binary_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, np.clip(y_proba, 1e-15, 1.0 - 1e-15))),
    }
    return {k: round(v, 6) for k, v in metrics.items()}


def train_candidate(
    data_path: str | Path,
    config: dict[str, Any],
    model_name: str | None = None,
    staging_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train a candidate model on the train split and save artifacts to staging.

    The test split is written to staging/splits/test.csv untouched so evaluate.py
    can report final held-out metrics later without peeking during training.
    """
    start = time.perf_counter()
    data_file = Path(data_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Training data not found: {data_file}")

    chosen_model = model_name or str(config["training"]["default_model"])
    staging = Path(staging_dir or config["paths"]["staging_dir"])
    splits_dir = staging / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_file)
    target_col = config["data_contract"]["target_column"]
    feature_cols = list(config["features"]["numeric"]) + list(config["features"]["categorical"])

    train_df, val_df, test_df = split_dataset(df, config)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy(dtype=int)
    X_val = val_df[feature_cols]
    y_val = val_df[target_col].to_numpy(dtype=int)

    pipe = build_pipeline(chosen_model, config)
    pipe.fit(X_train, y_train)

    train_proba = pipe.predict_proba(X_train)[:, 1]
    val_proba = pipe.predict_proba(X_val)[:, 1]

    train_metrics = compute_binary_metrics(y_train, train_proba)
    val_metrics = compute_binary_metrics(y_val, val_proba)
    elapsed_s = round(time.perf_counter() - start, 4)

    # Save staged artifacts
    model_path = staging / "model.joblib"
    joblib.dump(pipe, model_path)

    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    data_hash = sha256_file(data_file)
    metadata = {
        "timestamp": utc_now_iso(),
        "model_name": chosen_model,
        "model_spec": config["training"]["models"][chosen_model],
        "data_file": str(data_file),
        "data_sha256": data_hash,
        "random_seed": int(config["split"]["random_seed"]),
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "target_column": target_col,
        "feature_columns": feature_cols,
        "train_duration_sec": elapsed_s,
        "test_set_used_for_selection": False,
        "primary_metric": str(config["evaluation"]["metric"]),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
    }
    write_json(staging / "metrics.json", metadata)
    write_json(staging / "config.json", config)
    (staging / "data_hash.txt").write_text(f"{data_hash}\n", encoding="utf-8")

    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train candidate ML model into staging.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--data", default=None, help="Path to validated CSV dataset")
    parser.add_argument("--model", default=None, help="Model key from config.yaml")
    parser.add_argument("--staging-dir", default=None, help="Staging output directory")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    data_path = args.data or cfg["paths"]["data_file"]
    meta = train_candidate(
        data_path=data_path,
        config=cfg,
        model_name=args.model,
        staging_dir=args.staging_dir,
    )
    metric = meta["primary_metric"]
    print(
        f"TRAINED candidate '{meta['model_name']}' -> staging "
        f"(train_{metric}={meta['train_metrics'][metric]:.4f}, "
        f"val_{metric}={meta['val_metrics'][metric]:.4f}, "
        f"time={meta['train_duration_sec']:.3f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
