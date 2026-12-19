# GPU image for the generation API.
# Build:  docker build -t ai-product-photographer .
# Run:    docker run --gpus all -p 8000:8000 -e HF_USER=<hf-username> ai-product-photographer
# Model weights are NOT in the image: SDXL, ControlNet and LoRAs download from the
# Hugging Face Hub at start-up (mount a cache volume to keep them between runs:
# -v hf-cache:/root/.cache/huggingface).
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 APP_OUTPUT_DIR=/app/outputs
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# PyTorch with CUDA 12.8 wheels, then the pinned project packages (layer cached).
RUN pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu128
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY data/products.yaml data/products.yaml
COPY data/prompts/ data/prompts/

EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=600s CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python3", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
