# ml-pipeline-with-tests

An end-to-end tabular ML pipeline for **synthetic** customer churn prediction with strict data validation, leak-free training, an evaluation quality gate, and a versioned local model registry.

## Pipeline flow

```text
raw CSV -> validate -> train (staging) -> evaluate -> quality gate
                                                        |-- pass --> registry/v{n}/ + champion.json
                                                        '-- fail --> reject (non-zero exit)
```

## Implemented so far

- `config.yaml`: explicit data contract, split settings, model definitions, and gate rules.
- `pipeline/generate_data.py`: reproducible synthetic customer churn dataset generator.
- `data/sample_churn.csv`: 200-row committed synthetic sample for quick checks and tests.
- `pipeline/validate.py`: checks schema, dtypes, null rates, duplicate rate, allowed categorical/label values, and numeric ranges, writing a JSON report and exiting non-zero on failure.
- `pipeline/train.py`: fixed-seed stratified 60/20/20 train/val/test split, leak-free sklearn `Pipeline` (preprocessing fit strictly on train), writes staged artifacts to `staging/`.
- `pipeline/evaluate.py`: evaluates staged candidate on validation set and (only with `--include-test`) reports held-out test metrics separately.

## Quick start (through evaluation)

```bash
python -m pipeline.generate_data --sample-output data/sample_churn.csv
python -m pipeline.validate --data data/raw/churn.csv
python -m pipeline.train --model logreg
python -m pipeline.evaluate --include-test
```
