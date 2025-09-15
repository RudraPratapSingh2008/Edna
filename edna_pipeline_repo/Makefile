.PHONY: setup test run clean docker

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt && pre-commit install || true

test:
	. .venv/bin/activate && pytest -q

run:
	. .venv/bin/activate && python -m edna_ai.cli --help

clean:
	rm -rf data/interim/* data/processed/* .snakemake .pytest_cache

docker:
	docker build -t edna-ai:latest docker/
