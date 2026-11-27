.PHONY: install test lint format demo discover download ingest index eval serve docker

install:
	pip install -e ".[dev,dense,llm]"

test:
	python -m pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

# Offline demo on the fictional corpus. No downloads, no API key.
demo:
	rbi-rag --data-dir data/demo --embedder hash ingest --raw examples/demo_corpus
	rbi-rag --data-dir data/demo --embedder hash index --chunk-words 80
	rbi-rag --data-dir data/demo --embedder hash ask "How often must high risk customers be reviewed?" --show-sources
	rbi-rag --data-dir data/demo --embedder hash eval --gold examples/demo_gold.jsonl \
		--split all --chunk-sizes 60 120 --out results/demo

# Real data
discover:
	rbi-rag discover --out data/manifest.csv

download:
	rbi-rag download --manifest data/manifest.csv

ingest:
	rbi-rag ingest

index:
	rbi-rag index --chunk-words 200

eval:
	rbi-rag eval --gold eval/gold_set.jsonl --split test --out results

serve:
	rbi-rag serve

docker:
	docker compose up --build
