.PHONY: install test lint up down ingest eval plot

install:
	pip install -r requirements.txt

test:
	pytest -v

lint:
	ruff check src tests scripts ui

up:
	docker compose up -d --build

down:
	docker compose down

ingest:
	python scripts/ingest.py --input data/sample_docs --reset

eval:
	python scripts/run_eval.py --k 5

plot:
	python scripts/plot_results.py --input evals/results/latest_eval.json
