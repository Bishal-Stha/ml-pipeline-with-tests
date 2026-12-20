"""Quality gate and versioned local model registry."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from pipeline.common import load_config, read_json, utc_now_iso, write_json


_VERSION_RE = re.compile(r"^v(\d+)$")


def get_champion(registry_dir: str | Path) -> dict[str, Any] | None:
    """Return champion metadata dict if a promoted champion exists, else None."""
    champion_path = Path(registry_dir) / "champion.json"
    if not champion_path.exists():
        return None
    return read_json(champion_path)


def next_version_number(registry_dir: str | Path) -> int:
    """Compute the next integer version number from existing registry/v{n}/ dirs."""
    reg = Path(registry_dir)
    if not reg.exists():
        return 1
    versions: list[int] = []
    for entry in reg.iterdir():
        if entry.is_dir():
            match = _VERSION_RE.match(entry.name)
            if match:
                versions.append(int(match.group(1)))
    return max(versions, default=0) + 1


def evaluate_gate(
    candidate_metrics: dict[str, Any],
    champion: dict[str, Any] | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Check whether a candidate passes the absolute threshold and beats the champion."""
    metric_name = str(config["evaluation"]["metric"])
    threshold = float(config["gate"]["threshold"])
    min_delta = float(config["gate"].get("min_delta", 0.0))

    candidate_score = float(candidate_metrics["val_metrics"][metric_name])

    if candidate_score < threshold:
        return {
            "passed": False,
            "metric": metric_name,
            "candidate_score": candidate_score,
            "threshold": threshold,
            "champion_score": None if champion is None else float(champion["val_metrics"][metric_name]),
            "min_delta": min_delta,
            "reason": (
                f"Candidate val_{metric_name}={candidate_score:.4f} is below "
                f"gate threshold {threshold:.4f}."
            ),
        }

    if champion is not None:
        champion_score = float(champion["val_metrics"][metric_name])
        delta = candidate_score - champion_score
        if candidate_score <= champion_score or delta < min_delta:
            required = champion_score + min_delta
            return {
                "passed": False,
                "metric": metric_name,
                "candidate_score": candidate_score,
                "threshold": threshold,
                "champion_score": champion_score,
                "champion_version": champion.get("version"),
                "delta": round(delta, 6),
                "min_delta": min_delta,
                "reason": (
                    f"Candidate val_{metric_name}={candidate_score:.4f} does not beat "
                    f"champion {champion.get('version')} ({champion_score:.4f}) by "
                    f"min_delta={min_delta:.4f} (delta={delta:+.4f}, need >= {required:.4f})."
                ),
            }
        reason = (
            f"Candidate val_{metric_name}={candidate_score:.4f} >= threshold {threshold:.4f} "
            f"and beats champion {champion.get('version')} ({champion_score:.4f}) by "
            f"{delta:+.4f} (>= {min_delta:.4f})."
        )
        return {
            "passed": True,
            "metric": metric_name,
            "candidate_score": candidate_score,
            "threshold": threshold,
            "champion_score": champion_score,
            "champion_version": champion.get("version"),
            "delta": round(delta, 6),
            "min_delta": min_delta,
            "reason": reason,
        }

    return {
        "passed": True,
        "metric": metric_name,
        "candidate_score": candidate_score,
        "threshold": threshold,
        "champion_score": None,
        "min_delta": min_delta,
        "reason": (
            f"No existing champion; candidate val_{metric_name}={candidate_score:.4f} "
            f">= threshold {threshold:.4f}."
        ),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(".tmp")
    write_json(tmp_path, payload)
    os.replace(tmp_path, path)


def promote_or_reject(
    config: dict[str, Any],
    staging_dir: str | Path | None = None,
    registry_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the quality gate on the staged candidate and promote on pass."""
    staging = Path(staging_dir or config["paths"]["staging_dir"])
    registry = Path(registry_dir or config["paths"]["registry_dir"])

    model_src = staging / "model.joblib"
    metrics_src = staging / "metrics.json"
    config_src = staging / "config.json"
    hash_src = staging / "data_hash.txt"

    for required_file in (model_src, metrics_src, config_src, hash_src):
        if not required_file.exists():
            raise FileNotFoundError(f"Missing staged artifact: {required_file}")

    candidate_metrics = read_json(metrics_src)
    champion = get_champion(registry)
    gate = evaluate_gate(candidate_metrics, champion, config)

    if not gate["passed"]:
        return {
            "promoted": False,
            "version": None,
            "model_name": candidate_metrics.get("model_name"),
            "gate": gate,
            "reason": gate["reason"],
        }

    version_num = next_version_number(registry)
    version = f"v{version_num}"
    version_dir = registry / version
    version_dir.mkdir(parents=True, exist_ok=True)

    timestamp = utc_now_iso()
    shutil.copy2(model_src, version_dir / "model.joblib")
    shutil.copy2(config_src, version_dir / "config.json")
    shutil.copy2(hash_src, version_dir / "data_hash.txt")
    (version_dir / "timestamp.txt").write_text(f"{timestamp}\n", encoding="utf-8")

    promoted_metrics = dict(candidate_metrics)
    promoted_metrics["version"] = version
    promoted_metrics["promoted_at"] = timestamp
    promoted_metrics["gate"] = gate
    write_json(version_dir / "metrics.json", promoted_metrics)

    champion_record = {
        "version": version,
        "model_name": candidate_metrics.get("model_name"),
        "model_path": str((version_dir / "model.joblib").as_posix()),
        "metrics_path": str((version_dir / "metrics.json").as_posix()),
        "config_path": str((version_dir / "config.json").as_posix()),
        "data_hash_path": str((version_dir / "data_hash.txt").as_posix()),
        "data_sha256": (version_dir / "data_hash.txt").read_text(encoding="utf-8").strip(),
        "promoted_at": timestamp,
        "primary_metric": gate["metric"],
        "val_metrics": candidate_metrics["val_metrics"],
        "test_metrics": candidate_metrics.get("test_metrics"),
    }
    _atomic_write_json(registry / "champion.json", champion_record)

    return {
        "promoted": True,
        "version": version,
        "version_dir": str(version_dir),
        "model_name": candidate_metrics.get("model_name"),
        "gate": gate,
        "reason": gate["reason"],
        "champion": champion_record,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate and promote/reject staged candidate model.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--staging-dir", default=None, help="Staging directory")
    parser.add_argument("--registry-dir", default=None, help="Model registry directory")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    result = promote_or_reject(
        config=cfg,
        staging_dir=args.staging_dir,
        registry_dir=args.registry_dir,
    )

    if not result["promoted"]:
        print(f"GATE REJECTED '{result['model_name']}': {result['reason']}", file=sys.stderr)
        return 1

    print(
        f"GATE PROMOTED '{result['model_name']}' as {result['version']} "
        f"({result['version_dir']}): {result['reason']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
