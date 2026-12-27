PYTHONPATH := src
export PYTHONPATH

.PHONY: setup data train eval ablation attribution errors case-endings test all

setup:
	pip install -e '.[test]'

data:
	python scripts/fetch_data.py data

train:
	python scripts/train.py --train data/train-00000-of-00003-60227e6156ee0dec.parquet --rows 40000

eval:
	python scripts/evaluate.py --test data/test-00000-of-00001-56edf7a2e1f6defc.parquet \
		--train data/train-00000-of-00003-60227e6156ee0dec.parquet --rows 1000

ablation:
	python scripts/ablation.py --test data/test-00000-of-00001-56edf7a2e1f6defc.parquet --rows 500

attribution:
	python scripts/attribution.py --test data/test-00000-of-00001-56edf7a2e1f6defc.parquet --rows 500

errors:
	python scripts/error_analysis.py --test data/test-00000-of-00001-56edf7a2e1f6defc.parquet --rows 1000

case-endings:
	python scripts/case_endings.py --test data/test-00000-of-00001-56edf7a2e1f6defc.parquet --rows 1000

test:
	pytest tests/ -q

all: test eval ablation attribution errors case-endings

coverage:
	PYTHONPATH=src python3 scripts/coverage.py
