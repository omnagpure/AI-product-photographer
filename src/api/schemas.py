"""Request/response models: Pydantic validates inputs and returns clear 422 errors."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_PROMPT_CHARS = 300
MAX_IMAGES = 4


class GenerateRequest(BaseModel):
    product_id: str = Field(..., examples=["vase"])
    prompt: str | None = Field(
        None, max_length=MAX_PROMPT_CHARS, description="Scene description, e.g. 'on a marble table'"
    )
    preset: str | None = Field(None, description="Preset scene id from eval_prompts.yaml")
    approach: Literal["A", "B", "C"] = "C"
    num_images: int = Field(1, ge=1, le=MAX_IMAGES)
    seed: int = Field(42, ge=0, le=2**32 - 1)


class GeneratedImage(BaseModel):
    seed: int
    png_base64: str


class GenerateResponse(BaseModel):
    product_id: str
    approach: str
    prompt: str
    images: list[GeneratedImage]
    seconds_taken: float
    settings: dict


class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    loaded_loras: list[str]


class Product(BaseModel):
    id: str
    class_noun: str
    description: str
    lora_available: bool
