"""API tests with a fake generation service (no GPU, no model downloads)."""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import create_app
from src.api.service import GenerationService


class FakeService(GenerationService):
    def __init__(self):
        super().__init__(engine=object())
        self.calls = []

    def gpu_available(self):
        return False

    def lora_available(self, product):
        return product == "vase"

    def generate(self, product, approach, prompt, seeds):
        self.calls.append((product, approach, prompt, seeds))
        return [Image.new("RGB", (8, 8), "red") for _ in seeds], 0.01, {"steps": 30}


def fake_segmenter(img):
    rgba = img.convert("RGBA")
    rgba.putalpha(255)
    return rgba


@pytest.fixture
def client():
    svc = FakeService()
    with TestClient(create_app(service=svc, segmenter=fake_segmenter)) as c:
        c.svc = svc
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "gpu_available": False, "loaded_loras": []}


def test_products_lists_yaml_products(client):
    ids = {p["id"]: p for p in client.get("/products").json()}
    assert {"vase", "clock", "terrarium", "pillow"} <= set(ids)
    assert ids["vase"]["lora_available"] and not ids["clock"]["lora_available"]


def test_generate_returns_schema(client):
    r = client.post(
        "/generate",
        json={
            "product_id": "vase",
            "prompt": "on a marble table",
            "approach": "A",
            "num_images": 2,
            "seed": 7,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert [i["seed"] for i in body["images"]] == [7, 8]
    assert "sks vase" in body["prompt"] and body["seconds_taken"] >= 0
    png = base64.b64decode(body["images"][0]["png_base64"])
    assert Image.open(io.BytesIO(png)).size == (8, 8)


def test_generate_with_preset(client):
    r = client.post("/generate", json={"product_id": "vase", "preset": "diwali", "approach": "B"})
    assert r.status_code == 200 and "Diwali" in r.json()["prompt"]


@pytest.mark.parametrize(
    "payload,code",
    [
        ({"product_id": "vase", "prompt": "x", "num_images": 5}, 422),  # too many images
        ({"product_id": "vase", "prompt": "x" * 301}, 422),  # prompt too long
        ({"product_id": "vase", "prompt": "x", "approach": "Z"}, 422),  # bad approach
        ({"product_id": "teapot", "prompt": "on a table"}, 404),  # unknown product
        ({"product_id": "vase"}, 422),  # no prompt or preset
        ({"product_id": "vase", "preset": "moon"}, 422),  # unknown preset
        ({"product_id": "vase", "prompt": "held by a woman"}, 400),  # blocked
    ],
)
def test_generate_rejects_bad_input(client, payload, code):
    assert client.post("/generate", json=payload).status_code == code


def test_background_job_flow(client):
    job = client.post("/jobs/generate", json={"product_id": "vase", "prompt": "on a desk"}).json()
    import time

    for _ in range(50):
        status = client.get(f"/jobs/{job['job_id']}").json()
        if status["status"] == "done":
            break
        time.sleep(0.02)
    assert status["status"] == "done" and len(status["result"]["images"]) == 1
    assert client.get("/jobs/nope").status_code == 404


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "blue").save(buf, format="PNG")
    return buf.getvalue()


def test_remove_background_returns_transparent_png(client):
    r = client.post("/remove-background", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(r.content)).mode == "RGBA"


def test_remove_background_rejects_bad_type(client):
    r = client.post("/remove-background", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_remove_background_rejects_corrupt_image(client):
    r = client.post("/remove-background", files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 400
