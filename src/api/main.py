"""FastAPI generation API.

Run: `make api` (uvicorn src.api.main:app --port 8000). On start-up the SDXL model
is loaded once; LoRAs are swapped per request (load_lora_weights/unload).

Endpoints
- GET  /health             status, GPU available, loaded LoRAs
- GET  /products           products and whether their LoRA is available
- POST /generate           generate now (blocks ~30 s per image on a T4)
- POST /jobs/generate      same, as a background job -> {"job_id"}; poll GET /jobs/{id}
- POST /remove-background  one image -> cut-out PNG with transparency
"""

from __future__ import annotations

import io
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from src.api.safety import check_prompt
from src.api.schemas import (
    GeneratedImage,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    Product,
)
from src.api.service import GenerationService, to_base64_png

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def create_app(service: GenerationService | None = None, segmenter=None) -> FastAPI:
    """App factory: tests pass a service with a fake engine; production loads SDXL."""
    state = {"service": service, "segmenter": segmenter, "jobs": {}}
    executor = ThreadPoolExecutor(max_workers=1)  # one GPU -> one generation at a time

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["service"] is None:
            state["service"] = GenerationService(hf_user=os.environ.get("HF_USER")).load()
        yield
        executor.shutdown(wait=False)

    app = FastAPI(title="AI Product Photographer", version="0.1.0", lifespan=lifespan)

    def svc() -> GenerationService:
        return state["service"]

    def resolve_prompt(req: GenerateRequest) -> str:
        from src.generate.run import load_prompts, subject_for

        if req.product_id not in svc().products:
            raise HTTPException(404, f"unknown product '{req.product_id}'")
        if req.preset:
            presets = {p["id"]: p["text"] for p in load_prompts()["prompts"]}
            if req.preset not in presets:
                raise HTTPException(
                    422, f"unknown preset '{req.preset}', options: {sorted(presets)}"
                )
            from src.config import TrainingSettings

            info = svc().products[req.product_id]
            subject = subject_for(req.approach, info, TrainingSettings().identifier_token)
            return presets[req.preset].format(subject=subject)
        if not req.prompt:
            raise HTTPException(422, "give a prompt or a preset")
        ok, reason = check_prompt(req.prompt)
        if not ok:
            raise HTTPException(400, reason)
        return svc().build_prompt(req.product_id, req.approach, req.prompt)

    def run_generation(req: GenerateRequest, prompt: str) -> GenerateResponse:
        seeds = [req.seed + i for i in range(req.num_images)]
        images, seconds, settings = svc().generate(req.product_id, req.approach, prompt, seeds)
        return GenerateResponse(
            product_id=req.product_id,
            approach=req.approach,
            prompt=prompt,
            images=[
                GeneratedImage(seed=s, png_base64=to_base64_png(i))
                for s, i in zip(seeds, images, strict=True)
            ],
            seconds_taken=seconds,
            settings=settings,
        )

    @app.get("/health", response_model=HealthResponse)
    def health():
        s = svc()
        return HealthResponse(
            status="ok", gpu_available=s.gpu_available(), loaded_loras=s.loaded_loras()
        )

    @app.get("/products", response_model=list[Product])
    def products():
        s = svc()
        return [
            Product(
                id=k,
                class_noun=v["class_noun"],
                description=v["description"],
                lora_available=s.lora_available(k),
            )
            for k, v in s.products.items()
        ]

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest):
        prompt = resolve_prompt(req)
        return executor.submit(run_generation, req, prompt).result()

    @app.post("/jobs/generate")
    def generate_job(req: GenerateRequest):
        prompt = resolve_prompt(req)  # validate before queueing
        job_id = uuid.uuid4().hex[:12]
        state["jobs"][job_id] = executor.submit(run_generation, req, prompt)
        return {"job_id": job_id, "status": "queued"}

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str):
        fut = state["jobs"].get(job_id)
        if fut is None:
            raise HTTPException(404, "unknown job")
        if not fut.done():
            return {"job_id": job_id, "status": "running"}
        if fut.exception():
            return {"job_id": job_id, "status": "failed", "error": str(fut.exception())}
        return {"job_id": job_id, "status": "done", "result": fut.result()}

    @app.post("/remove-background")
    async def remove_background_endpoint(file: UploadFile = File(...)):
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(415, f"unsupported type {file.content_type}; use PNG, JPEG or WebP")
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "image larger than 10 MB")
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except UnidentifiedImageError as err:
            raise HTTPException(400, "file is not a readable image") from err
        if state["segmenter"] is None:
            from src.config import REMBG_MODEL
            from src.data.remove_bg import make_rembg_segmenter

            state["segmenter"] = make_rembg_segmenter(REMBG_MODEL)
        from src.data.remove_bg import remove_background

        cutout, _ = remove_background(img, state["segmenter"])
        buf = io.BytesIO()
        cutout.save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    return app


app = create_app()  # SDXL loads in lifespan (server start), not at import
