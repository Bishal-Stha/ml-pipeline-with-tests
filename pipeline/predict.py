"""Inference stage: load promoted champion, validate input rows, and predict churn."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from pipeline.common import load_config
from pipeline.registry import get_champion
from pipeline.validate import validate_dataframe


def load_champion_model(registry_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load the latest promoted champion sklearn pipeline and its metadata."""
    champion = get_champion(registry_dir)
    if champion is None:
        raise FileNotFoundError(
            f"No promoted champion found in '{registry_dir}'. Run the pipeline first."
        )

    reg = Path(registry_dir)
    model_path = reg / str(champion["version"]) / "model.joblib"
    if not model_path.exists():
        # Fall back to stored model_path if absolute/custom
        alt = Path(champion["model_path"])
        if alt.exists():
            model_path = alt
        else:
            raise FileNotFoundError(f"Champion artifact missing: {model_path}")

    return joblib.load(model_path), champion


def predict_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any],
    registry_dir: str | Path | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Validate input rows against the data contract (minus target) and predict."""
    target_col = config["data_contract"]["target_column"]
    features_df = df.drop(columns=[target_col]) if target_col in df.columns else df.copy()

    report = validate_dataframe(
        df=features_df,
        config=config,
        require_target=False,
        source="<predict-input>",
    )
    if not report["passed"]:
        joined = "; ".join(report["errors"])
        raise ValueError(f"Prediction input failed data contract validation: {joined}")

    reg_dir = Path(registry_dir or config["paths"]["registry_dir"])
    model, champion = load_champion_model(reg_dir)

    feature_cols = list(config["features"]["numeric"]) + list(config["features"]["categorical"])
    proba = model.predict_proba(features_df[feature_cols])[:, 1]
    preds = (proba >= threshold).astype(int)

    out = pd.DataFrame(index=features_df.index)
    id_col = config["features"].get("id_column")
    if id_col and id_col in features_df.columns:
        out[id_col] = features_df[id_col].values
    out["predicted_churn"] = preds
    out["churn_probability"] = proba.round(6)
    out.attrs["model_version"] = champion["version"]
    out.attrs["model_name"] = champion["model_name"]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score rows using the latest champion model.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", required=True, help="Input CSV path (with or without target)")
    parser.add_argument("--output", default=None, help="Optional output CSV path for predictions")
    parser.add_argument("--registry-dir", default=None, help="Model registry directory")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"PREDICT ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(input_path)
        preds = predict_dataframe(
            df=df,
            config=cfg,
            registry_dir=args.registry_dir,
            threshold=args.threshold,
        )
    except Exception as exc:
        print(f"PREDICT ERROR: {exc}", file=sys.stderr)
        return 1

    version = preds.attrs.get("model_version", "unknown")
    model_name = preds.attrs.get("model_name", "unknown")
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(out_path, index=False)
        print(
            f"PREDICTED {len(preds)} rows using champion {version} ({model_name}) -> {out_path}"
        )
    else:
        print(
            f"PREDICTED {len(preds)} rows using champion {version} ({model_name}):"
        )
        print(preds.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
