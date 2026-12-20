"""Generate a reproducible synthetic customer churn CSV dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.common import load_config


def generate_churn_dataframe(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic tabular churn dataset.

    Includes both linear drivers (contract type, tenure, support tickets) and
    non-linear interaction effects so model families differ measurably.
    """
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{i:05d}" for i in range(1, n_rows + 1)]
    tenure_months = rng.integers(0, 73, size=n_rows)

    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=n_rows,
        p=[0.52, 0.26, 0.22],
    )
    payment_method = rng.choice(
        ["credit-card", "bank-transfer", "electronic-check", "mailed-check"],
        size=n_rows,
        p=[0.27, 0.25, 0.30, 0.18],
    )
    internet_service = rng.choice(
        ["fiber", "dsl", "none"],
        size=n_rows,
        p=[0.46, 0.34, 0.20],
    )
    auto_pay = rng.choice(["yes", "no"], size=n_rows, p=[0.45, 0.55])

    base_charge = np.where(
        internet_service == "fiber",
        88.0,
        np.where(internet_service == "dsl", 56.0, 26.0),
    )
    monthly_charges = np.clip(
        base_charge + rng.normal(0.0, 14.0, size=n_rows),
        18.0,
        150.0,
    )
    monthly_charges = np.round(monthly_charges, 2)

    total_charges = np.round(
        np.maximum(
            monthly_charges * np.maximum(tenure_months, 1)
            + rng.normal(0.0, 45.0, size=n_rows),
            0.0,
        ),
        2,
    )

    support_tickets = rng.poisson(
        np.where(internet_service == "fiber", 1.8, 1.1),
        size=n_rows,
    )
    support_tickets = np.clip(support_tickets, 0, 12)

    # Churn log-odds combining additive effects and non-linear interactions
    logit = (
        -1.35
        + 0.95 * (contract_type == "month-to-month")
        - 0.65 * (contract_type == "two-year")
        + 0.45 * (payment_method == "electronic-check")
        - 0.35 * (auto_pay == "yes")
        - 0.032 * tenure_months
        + 0.24 * support_tickets
        + 0.012 * (monthly_charges - 65.0)
        # Non-linear interactions: early-tenure friction & billing shock
        + 1.65 * ((tenure_months <= 10) & (support_tickets >= 2))
        + 1.35 * ((contract_type == "month-to-month") & (monthly_charges >= 85.0))
        + 1.15 * ((internet_service == "fiber") & (auto_pay == "no") & (tenure_months <= 18))
        - 1.10 * ((tenure_months >= 36) & (support_tickets <= 1))
        + rng.normal(0.0, 0.55, size=n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months.astype(int),
            "monthly_charges": monthly_charges.astype(float),
            "total_charges": total_charges.astype(float),
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "support_tickets": support_tickets.astype(int),
            "auto_pay": auto_pay,
            "churn": churn.astype(int),
        }
    )

    # Inject a tiny realistic missing rate (~1%) in total_charges so imputation is exercised
    missing_idx = rng.choice(n_rows, size=max(1, int(0.01 * n_rows)), replace=False)
    df.loc[missing_idx, "total_charges"] = np.nan

    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic churn dataset.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--output", default=None, help="Output CSV path")
    parser.add_argument("--rows", type=int, default=None, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--sample-output",
        default=None,
        help="Optional path to also write a small committed sample CSV",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Number of rows for the sample CSV",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    gen_cfg = cfg["data_generation"]
    paths_cfg = cfg["paths"]

    n_rows = args.rows if args.rows is not None else int(gen_cfg["n_rows"])
    seed = args.seed if args.seed is not None else int(gen_cfg["random_seed"])
    out_path = Path(args.output or paths_cfg["data_file"])

    df = generate_churn_dataframe(n_rows=n_rows, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(
        f"Generated synthetic churn dataset: {out_path} "
        f"(rows={len(df)}, churn_rate={df['churn'].mean():.3f}, seed={seed})"
    )

    if args.sample_output is not None:
        sample_rows = (
            args.sample_rows
            if args.sample_rows is not None
            else int(gen_cfg["sample_rows"])
        )
        sample_path = Path(args.sample_output)
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_df = df.head(sample_rows)
        sample_df.to_csv(sample_path, index=False)
        print(f"Wrote sample dataset: {sample_path} (rows={len(sample_df)})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
