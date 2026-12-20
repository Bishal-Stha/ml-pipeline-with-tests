"""Tests for quality gate and versioned model registry (pipeline/registry.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.dummy import DummyClassifier

from pipeline.common import write_json
from pipeline.registry import get_champion, main as registry_main, promote_or_reject


def _stage_fake_candidate(
    staging_dir: Path,
    config: dict[str, Any],
    model_name: str,
    val_auc: float,
) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[0.0], [1.0]], [0, 1])
    joblib.dump(model, staging_dir / "model.joblib")
    write_json(
        staging_dir / "metrics.json",
        {
            "model_name": model_name,
            "primary_metric": "roc_auc",
            "val_metrics": {"roc_auc": val_auc, "accuracy": 0.75, "f1": 0.5, "log_loss": 0.5},
            "train_metrics": {"roc_auc": val_auc, "accuracy": 0.75, "f1": 0.5, "log_loss": 0.5},
        },
    )
    write_json(staging_dir / "config.json", config)
    (staging_dir / "data_hash.txt").write_text("deadbeef\n", encoding="utf-8")


def test_gate_rejects_below_threshold_without_creating_version(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    staging = tmp_path / "staging"
    registry = tmp_path / "registry"
    _stage_fake_candidate(staging, config, "weak_model", val_auc=0.60)

    result = promote_or_reject(config, staging_dir=staging, registry_dir=registry)
    assert result["promoted"] is False
    assert "below gate threshold" in result["reason"]
    assert not (registry / "v1").exists()
    assert get_champion(registry) is None


def test_gate_promotes_and_increments_only_on_promotion(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    staging = tmp_path / "staging"
    registry = tmp_path / "registry"

    # 1. Strong baseline promoted to v1
    _stage_fake_candidate(staging, config, "baseline", val_auc=0.80)
    r1 = promote_or_reject(config, staging_dir=staging, registry_dir=registry)
    assert r1["promoted"] is True
    assert r1["version"] == "v1"

    v1_dir = registry / "v1"
    for fname in ("model.joblib", "metrics.json", "config.json", "data_hash.txt", "timestamp.txt"):
        assert (v1_dir / fname).exists()
    assert get_champion(registry)["version"] == "v1"

    # 2. Weaker candidate rejected; version does NOT increment
    _stage_fake_candidate(staging, config, "weaker", val_auc=0.76)
    r2 = promote_or_reject(config, staging_dir=staging, registry_dir=registry)
    assert r2["promoted"] is False
    assert not (registry / "v2").exists()
    assert get_champion(registry)["version"] == "v1"

    # 3. Marginally better (< min_delta=0.005) rejected; version still stays v1
    _stage_fake_candidate(staging, config, "marginal", val_auc=0.802)
    r3 = promote_or_reject(config, staging_dir=staging, registry_dir=registry)
    assert r3["promoted"] is False
    assert "min_delta" in r3["reason"]
    assert not (registry / "v2").exists()
    assert get_champion(registry)["version"] == "v1"

    # 4. Clearly stronger candidate promoted to v2
    _stage_fake_candidate(staging, config, "stronger", val_auc=0.83)
    r4 = promote_or_reject(config, staging_dir=staging, registry_dir=registry)
    assert r4["promoted"] is True
    assert r4["version"] == "v2"
    assert (registry / "v2" / "model.joblib").exists()
    assert get_champion(registry)["version"] == "v2"


def test_registry_cli_returns_nonzero_on_rejection(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    staging = tmp_path / "staging"
    registry = tmp_path / "registry"
    _stage_fake_candidate(staging, config, "weak_cli", val_auc=0.55)

    exit_code = registry_main(
        ["--staging-dir", str(staging), "--registry-dir", str(registry)]
    )
    assert exit_code == 1
