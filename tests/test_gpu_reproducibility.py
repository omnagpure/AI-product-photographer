"""GPU-only checks (roadmap testing plan). Skipped in CI and on machines without CUDA.

Run on Colab:  python -m pytest -m gpu -q
"""

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


@pytest.fixture(scope="module")
def pipe():
    from src.generate.pipeline import load_sdxl_pipeline

    p = load_sdxl_pipeline()
    yield p
    del p
    torch.cuda.empty_cache()


def _gen(pipe, seed: int):
    import numpy as np

    from src.config import GenerationSettings
    from src.generate.pipeline import generate

    s = GenerationSettings(num_inference_steps=8, width=512, height=512, seed=seed)
    img = generate(pipe, "product photo of a ceramic vase on a wooden table", s).images[0]
    return np.asarray(img).astype(int)


def test_same_seed_gives_same_image(pipe):
    """Fixed seed -> same image: the whole evaluation relies on this to compare approaches."""
    a, b = _gen(pipe, 42), _gen(pipe, 42)
    # Bit-exact equality is not guaranteed by CUDA kernels; allow tiny rounding differences.
    assert abs(a - b).mean() < 1.0


def test_different_seed_gives_different_image(pipe):
    a, b = _gen(pipe, 42), _gen(pipe, 43)
    assert abs(a - b).mean() > 10.0


def test_generated_image_has_watermark(pipe):
    from PIL import Image

    from src.generate.postprocess import detect_watermark, embed_watermark

    img = Image.fromarray(_gen(pipe, 7).astype("uint8"))
    assert detect_watermark(embed_watermark(img))[0]
