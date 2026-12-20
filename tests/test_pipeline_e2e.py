"""End-to-end smoke tests and split-integrity checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.predict import predict_dataframe
from pipeline.registry import get_champion
from pipeline.run import run_pipeline
from pipeline.train import split_dataset


def test_split_dataset_is_disjoint_and_deterministic(
    synthetic_csv: Path, config: dict[str, Any]
) -> None:
    df = pd.read_csv(synthetic_csv)
    tr1, va1, te1 = split_dataset(df, config)
    tr2, va2, te2 = split_dataset(df, config)

    assert len(tr1) == 720
    assert len(va1) == 240
    assert len(te1) == 240

    ids_tr = set(tr1["customer_id"])
    ids_va = set(va1["customer_id"])
    ids_te = set(te1["customer_id"])
    assert ids_tr.isdisjoint(ids_va)
    assert ids_tr.isdisjoint(ids_te)
    assert ids_va.isdisjoint(ids_te)
    assert tr1["customer_id"].equals(tr2["customer_id"])
    assert va1["customer_id"].equals(va2["customer_id"])
    assert te1["customer_id"].equals(te2["customer_id"])


def test_end_to_end_promotion_rejection_and_upgrade(
    synthetic_csv: Path, sample_df: pd.DataFrame, tmp_path: Path, config: dict[str, Any]
) -> None:
    staging = tmp_path / "staging"
    registry = tmp_path / "registry"
    report = tmp_path / "validation_report.json"

    # Weak dummy model fails absolute gate threshold
    r_dummy = run_pipeline(
        config,
        data_path=synthetic_csv,
        model_name="dummy",
        staging_dir=staging,
        registry_dir=registry,
        report_path=report,
    )
    assert r_dummy["promoted"] is False
    assert get_champion(registry) is None

    # Logistic regression passes threshold -> promoted as v1
    r_lr = run_pipeline(
        config,
        data_path=synthetic_csv,
        model_name="logreg",
        staging_dir=staging,
        registry_dir=registry,
        report_path=report,
    )
    assert r_lr["promoted"] is True
    assert r_lr["version"] == "v1"

    # Gradient boosting scores lower on val -> rejected; v1 stays champion
    r_gb = run_pipeline(
        config,
        data_path=synthetic_csv,
        model_name="gb",
        staging_dir=staging,
        registry_dir=registry,
        report_path=report,
    )
    assert r_gb["promoted"] is False
    assert get_champion(registry)["version"] == "v1"

    # Random forest beats v1 on val by >= min_delta -> promoted as v2
    r_rf = run_pipeline(
        config,
        data_path=synthetic_csv,
        model_name="rf",
        staging_dir=staging,
        registry_dir=registry,
        report_path=report,
    )
    assert r_rf["promoted"] is True
    assert r_rf["version"] == "v2"
    assert get_champion(registry)["version"] == "v2"

    # Inference uses v2 on target-free sample input
    preds = predict_dataframe(sample_df.drop(columns=["churn"]), config, registry_dir=registry)
    assert len(preds) == 200
    assert preds.attrs["model_version"] == "v2"

    # Broken data halts at validation stage without disturbing v2
    bad_csv = tmp_path / "bad.csv"
    sample_df.drop(columns=["support_tickets"]).to_csv(bad_csv, index=False)
    r_bad = run_pipeline(
        config,
        data_path=bad_csv,
        model_name="rf",
        staging_dir=staging,
        registry_dir=registry,
        report_path=report,
    )
    assert r_bad["stage"] == "validate"
    assert r_bad["promoted"] is False
    assert get_champion(registry)["version"] == "v2"
