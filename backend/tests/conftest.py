import io
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.main import create_app

FIXTURES = Path(__file__).parent / "fixtures"
SURPRISED = FIXTURES / "03-01-08-02-02-02-24.wav"
HAPPY = FIXTURES / "03-01-03-01-01-01-01.wav"


@pytest.fixture(scope="session")
def client():
    """The real app with the real models. Nothing is mocked."""
    with TestClient(create_app(Settings(rate_limit_per_minute=100_000))) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def service(client):
    return client.app.state.service


@pytest.fixture(scope="session")
def portrait() -> Image.Image:
    return Image.open(FIXTURES / "astronaut.png").convert("RGB")


def image_bytes(image: Image.Image, fmt: str = "PNG", **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def solid(value: int, size=(400, 400)) -> Image.Image:
    return Image.fromarray(np.full((size[1], size[0], 3), value, np.uint8))


def wav_bytes(samples: np.ndarray, rate: int = 16_000, fmt: str = "WAV", subtype: str | None = None) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format=fmt, subtype=subtype)
    return buffer.getvalue()


def noise(seconds: float, rate: int = 16_000) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 0.1, int(seconds * rate)).astype(np.float32)
