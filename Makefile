.PHONY: install test demo bench bench-quick serve

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

demo:
	python -m patientmatch demo

bench:
	python scripts/benchmark.py

bench-quick:
	python scripts/benchmark.py --quick

serve:
	python -m patientmatch generate --people 5000
	python -m patientmatch resolve
	python -m patientmatch serve --mode shadow
