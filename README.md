# ml-pipeline-with-tests

An end-to-end tabular ML pipeline for **synthetic** customer churn prediction with strict data validation, leak-free training, an evaluation quality gate, and a versioned local model registry.

## Pipeline flow

```text
raw CSV -> validate -> train (staging) -> evaluate (val) -> quality gate
                                                              |-- pass --> registry/v{n}/ + champion.json
                                                              '-- fail --> reject (non-zero exit)
                                           (test set scored only after gate decision for reporting)
```

## Registry layout

Generated locally at runtime (gitignored so binaries stay out of git):

```text
registry/
  champion.json       # pointer + metrics for current promoted version
  v1/
    model.joblib      # full sklearn Pipeline (preprocessing + estimator)
    metrics.json      # train, val, post-gate test metrics, and gate decision
    config.json       # exact config snapshot used for this run
    data_hash.txt     # SHA-256 of the training CSV
    timestamp.txt     # UTC promotion timestamp
  v2/
    ...
```

Version numbers increment only when a candidate clears both `gate.threshold` and beats the current champion by `gate.min_delta`.

## Usage

```bash
pip install -r requirements.txt
make generate-data              # creates data/raw/churn.csv (1,200 synthetic rows) + 200-row sample
make pipeline MODEL=logreg      # validate -> train -> evaluate -> gate
make predict                    # score data/sample_churn.csv using latest champion
make test                       # run pytest suite
```

## Modules

- `pipeline/generate_data.py`: reproducible synthetic churn dataset generator.
- `pipeline/validate.py`: data contract validator (schema, dtypes, null rates, duplicates, allowed values, ranges).
- `pipeline/train.py`: fixed-seed stratified 60/20/20 split and leak-free sklearn `Pipeline` training into `staging/`.
- `pipeline/evaluate.py`: validation scoring (and optional `--include-test` final reporting only).
- `pipeline/registry.py`: quality gate, atomic champion pointer updates, and `v{n}/` promotion.
- `pipeline/predict.py`: champion loading, input contract validation (minus target), and batch predictions.
- `pipeline/run.py`: single-command orchestrator with total runtime reporting.

## Tests

```bash
python -m pytest -v
```

Latest run: **20 passed in 2.73s**, covering data contract failures (missing/extra columns, wrong dtypes, non-integer floats, bad labels/categories, high null rates, negative ranges, duplicate rate), gate threshold/delta rejections, version incrementing only on promotion, predictor contract/output checks, split isolation, and an end-to-end promotion/rejection smoke test.
