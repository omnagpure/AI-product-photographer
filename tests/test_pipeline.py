"""Tests for src/generate/pipeline.py using a fake pipeline (no GPU, no downloads)."""

from types import SimpleNamespace

from PIL import Image

from src.config import GenerationSettings
from src.generate.pipeline import GenerationResult, generate


class FakePipeline:
    """Stands in for StableDiffusionXLPipeline: records the call, returns blank images."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        n = kwargs["num_images_per_prompt"]
        size = (kwargs["width"], kwargs["height"])
        return SimpleNamespace(images=[Image.new("RGB", size) for _ in range(n)])


def _run(**overrides):
    pipe = FakePipeline()
    settings = GenerationSettings(width=64, height=64)
    result = generate(
        pipe, "a photo of a bottle", settings, device="cpu", generator="fake-gen", **overrides
    )
    return pipe, result


def test_generate_returns_result_with_requested_number_of_images():
    _, result = _run(num_images=3)
    assert isinstance(result, GenerationResult)
    assert len(result.images) == 3
    assert result.images[0].size == (64, 64)


def test_generate_passes_settings_to_pipeline():
    pipe, _ = _run()
    call = pipe.calls[0]
    assert call["num_inference_steps"] == 30
    assert call["guidance_scale"] == 6.0
    assert call["generator"] == "fake-gen"
    assert call["prompt"] == "a photo of a bottle"


def test_generate_records_settings_and_timing():
    _, result = _run(num_images=2)
    assert result.settings["seed"] == 42
    assert result.settings["num_images"] == 2
    assert result.seconds_total >= 0
    assert result.seconds_per_image <= result.seconds_total or result.seconds_total == 0


def test_no_gpu_memory_reported_on_cpu():
    _, result = _run()
    assert result.peak_gpu_memory_gb is None
