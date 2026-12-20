PYTHON ?= python
MODEL ?= logreg
DATA ?= data/raw/churn.csv
INPUT ?= data/sample_churn.csv
OUTPUT ?= reports/predictions.csv

.PHONY: generate-data pipeline predict test

generate-data:
	$(PYTHON) -m pipeline.generate_data --sample-output data/sample_churn.csv

pipeline:
	$(PYTHON) -m pipeline.run --data $(DATA) --model $(MODEL)

predict:
	$(PYTHON) -m pipeline.predict --input $(INPUT) --output $(OUTPUT)

test:
	$(PYTHON) -m pytest -v
