# One command per step. Targets for later phases print which phase adds them.
# Usage: make prepare PRODUCT=bottle
PRODUCT ?=
PY ?= python

.PHONY: help install install-dev smoke prepare data-card class-images train generate evaluate api demo deploy test lint format docker

help:
	@echo "install | install-dev | smoke | prepare | data-card | class-images | train | generate | evaluate | api | demo | deploy | test | lint | format | docker"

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

train:              ## Phase 3: DreamBooth LoRA (GPU) -> outputs/loras/$(PRODUCT)
	$(PY) -m src.train.train_lora --product $(PRODUCT) --steps 500 --final

generate:           ## Phases 2+4: baseline + A/B/C images (GPU); PRODUCT=all for every product
	$(PY) -m src.generate.run --product $(or $(PRODUCT),all)

evaluate:           ## Phase 5: metrics, grids, reports/results.md
	$(PY) -m src.evaluation.evaluate

api:                ## Phase 7: FastAPI on :8000 (GPU)
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

demo:               ## Phase 7: Gradio demo (gallery on CPU, live generation on GPU)
	$(PY) app/gradio_app.py

deploy:             ## Phase 8: gallery Space on Hugging Face (HF_USER=<name>)
	$(PY) -m src.deploy.space --user $(HF_USER)

docker:             ## Phase 7: build the CUDA image
	docker build -t ai-product-photographer .

test:
	$(PY) -m pytest -m "not gpu" -q

lint:
	ruff check . && black --check .

format:
	ruff check --fix . && black .
