IMAGE := voiceguard:latest

.PHONY: run build test docker-test local local-test bench sample clean

## One command: build the pinned image, run tests, then the end-to-end evaluation.
run: build
	docker run --rm $(IMAGE) python -m pytest -q
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

build:
	docker build -t $(IMAGE) .

docker-test: build
	docker run --rm $(IMAGE) python -m pytest -q

## Without Docker (Python 3.11+):
local:
	pip install --no-deps -r requirements.lock
	PYTHONPATH=src python -m voiceguard run --strict

local-test:
	PYTHONPATH=src python -m pytest -q

## Full-day simulation: 100,000 calls through the pipeline.
bench: build
	docker run --rm $(IMAGE) python -m voiceguard run --calls 2000 --bench 100000

sample:
	PYTHONPATH=src python -m voiceguard generate --n 50 --seed 42 --adversarial --out data/sample_calls.jsonl

clean:
	rm -rf reports/* models .pytest_cache .hypothesis
