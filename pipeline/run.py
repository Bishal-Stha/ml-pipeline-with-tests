"""End-to-end orchestrator: validate -> train -> evaluate -> quality gate."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from pipeline.common import load_config, read_json, write_json
from pipeline.evaluate import evaluate_candidate
from pipeline.registry import promote_or_reject
from pipeline.train import train_candidate
from pipeline.validate import validate_csv


def run_pipeline(
    config: dict[str, Any],
    data_path: str | Path | None = None,
    model_name: str | None = None,
    staging_dir: str | Path | None = None,
    registry_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    include_test: bool = True,
) -> dict[str, Any]:
    """Execute all pipeline stages sequentially.

    The held-out test set is only scored *after* the gate decision is finalized,
    ensuring it never influences training, selection, or promotion.
    """
    t0 = time.perf_counter()
    data_file = Path(data_path or config["paths"]["data_file"])
    staging = Path(staging_dir or config["paths"]["staging_dir"])
    registry = Path(registry_dir or config["paths"]["registry_dir"])
    val_report_path = Path(
        report_path or (Path(config["paths"]["reports_dir"]) / "validation_report.json")
    )

    # Stage 1: Validate
    validation = validate_csv(
        csv_path=data_file,
        config=config,
        report_path=val_report_path,
        require_target=True,
    )
    if not validation["passed"]:
        return {
            "stage": "validate",
            "success": False,
            "promoted": False,
            "validation": validation,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }

    # Stage 2: Train (fit strictly on train split; test split untouched)
    train_meta = train_candidate(
        data_path=data_file,
        config=config,
        model_name=model_name,
        staging_dir=staging,
    )

    # Stage 3: Evaluate on validation set only (pre-gate)
    eval_meta = evaluate_candidate(
        config=config,
        staging_dir=staging,
        include_test=False,
    )

    # Stage 4: Quality gate & promote/reject
    gate_result = promote_or_reject(
        config=config,
        staging_dir=staging,
        registry_dir=registry,
    )

    # Stage 5 (post-gate diagnostic only): score held-out test set for reporting
    test_metrics = None
    if include_test:
        final_eval = evaluate_candidate(
            config=config,
            staging_dir=staging,
            include_test=True,
        )
        test_metrics = final_eval.get("test_metrics")
        if gate_result["promoted"] and test_metrics is not None:
            version_dir = Path(gate_result["version_dir"])
            v_metrics_path = version_dir / "metrics.json"
            v_metrics = read_json(v_metrics_path)
            v_metrics["test_metrics"] = test_metrics
            v_metrics["test_metrics_note"] = final_eval["test_metrics_note"]
            write_json(v_metrics_path, v_metrics)

            champ_path = registry / "champion.json"
            champ = read_json(champ_path)
            champ["test_metrics"] = test_metrics
            write_json(champ_path, champ)
            gate_result["champion"] = champ

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "stage": "complete",
        "success": gate_result["promoted"],
        "promoted": gate_result["promoted"],
        "model_name": train_meta["model_name"],
        "version": gate_result.get("version"),
        "primary_metric": eval_meta["primary_metric"],
        "val_metrics": eval_meta["val_metrics"],
        "test_metrics": test_metrics,
        "validation": validation,
        "gate": gate_result["gate"],
        "reason": gate_result["reason"],
        "elapsed_sec": elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run full ML pipeline: validate -> train -> evaluate -> gate."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--data", default=None, help="Input CSV path")
    parser.add_argument("--model", default=None, help="Model key from config.yaml")
    parser.add_argument("--staging-dir", default=None, help="Staging directory")
    parser.add_argument("--registry-dir", default=None, help="Model registry directory")
    parser.add_argument(
        "--skip-test-report",
        action="store_true",
        help="Skip final post-gate held-out test reporting",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    try:
        result = run_pipeline(
            config=cfg,
            data_path=args.data,
            model_name=args.model,
            staging_dir=args.staging_dir,
            registry_dir=args.registry_dir,
            include_test=not args.skip_test_report,
        )
    except Exception as exc:
        print(f"PIPELINE ERROR: {exc}", file=sys.stderr)
        return 1

    if result["stage"] == "validate":
        print(
            f"PIPELINE STOPPED at validation ({result['validation']['error_count']} error(s)):",
            file=sys.stderr,
        )
        for err in result["validation"]["errors"]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    metric = result["primary_metric"]
    val_score = result["val_metrics"][metric]
    test_str = ""
    if result["test_metrics"] is not None:
        test_str = f", test_{metric}={result['test_metrics'][metric]:.4f} (post-gate report)"

    if not result["promoted"]:
        print(
            f"PIPELINE REJECTED '{result['model_name']}' "
            f"(val_{metric}={val_score:.4f}{test_str}, time={result['elapsed_sec']:.3f}s): "
            f"{result['reason']}",
            file=sys.stderr,
        )
        return 1

    print(
        f"PIPELINE PROMOTED '{result['model_name']}' as {result['version']} "
        f"(val_{metric}={val_score:.4f}{test_str}, time={result['elapsed_sec']:.3f}s): "
        f"{result['reason']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
