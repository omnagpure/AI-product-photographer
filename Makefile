# One command per step. Targets for later phases print which phase adds them.
# Usage: make prepare PRODUCT=bottle
PRODUCT ?=
PY ?= python

.PHONY: help install install-dev smoke prepare data-card class-images train generate evaluate api demo test lint format docker

help:
	@echo "install | install-dev | smoke | prepare | data-card | class-images | train | generate | evaluate | api | demo | test | lint | format | docker"

install:            ## full ML stack (torch must already be installed: Colab / Docker)
	$(PY) -m pip install -r requirements.txt

install-dev:        ## light CPU-only tools for tests + linting
	$(PY) -m pip install -r requirements-dev.txt
	pre-commit install

smoke:              ## Phase 0: load SDXL and generate one image (needs a GPU)
	$(PY) -m src.generate.smoke_test

prepare:            ## Phase 1: crop, blur/dup filter, holdout, cut-outs, captions (CPU ok)
	$(PY) -m src.data.prepare --product $(PRODUCT)
	$(PY) -m src.data.data_card

data-card:          ## rebuild data/DATA_CARD.md from reports/data/*.json
	$(PY) -m src.data.data_card

class-images:       ## Phase 1: prior-preservation images with plain SDXL (GPU)
	$(PY) -m src.data.class_images --product $(PRODUCT)

train:
	@echo "Added in Phase 3 (LoRA training). PRODUCT=$(PRODUCT)"

generate:
	@echo "Added in Phase 2/4 (generation). PRODUCT=$(PRODUCT)"

evaluate:
	@echo "Added in Phase 5 (evaluation)."

api:
	@echo "Added in Phase 7 (FastAPI)."

demo:
	@echo "Added in Phase 7 (Gradio demo)."

docker:
	@echo "Added in Phase 7 (CUDA Dockerfile)."

test:
	$(PY) -m pytest -m "not gpu" -q

lint:
	ruff check . && black --check .

format:
	ruff check --fix . && black .
