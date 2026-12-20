# ml-pipeline-with-tests

An end-to-end tabular ML pipeline for **synthetic** customer churn prediction with strict data validation, leak-free training, an evaluation quality gate, and a versioned local model registry.

## Pipeline flow

```text
raw CSV -> validate -> train (staging) -> evaluate -> quality gate
                                                        |-- pass --> registry/v{n}/ + champion.json
                                                        '-- fail --> reject (non-zero exit)
```

## Status

Project scaffold, config contract, and dependencies are in place. Stage modules and tests are being added step by step.
