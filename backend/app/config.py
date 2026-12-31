"""Settings. Every value can be overridden with an environment variable, e.g. MIRA_MAX_AUDIO_SECONDS=30."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MIRA_")

    models_dir: Path = ROOT / "models"
    metrics_dir: Path = ROOT / "artifacts" / "metrics"
    frontend_dist: Path = ROOT / "frontend" / "dist"
    # Comma-separated. Only needed when the frontend runs on another origin (the Vite dev server).
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_image_bytes: int = 5 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    max_audio_bytes: int = 10 * 1024 * 1024
    max_audio_seconds: float = 60.0
    min_audio_seconds: float = 1.0
    # Audio windows quieter than this (about -60 dBFS) are treated as silence.
    silence_rms: float = 0.001

    face_detection_score: float = 0.7
    # Extra context around the detected face, as a fraction of its longer side, on each side.
    face_margin: float = 0.1

    # Starting points, NOT tuned. training/fusion_eval.ipynb tunes them on validation actors.
    uncertain_threshold: float = 0.35
    disagreement_threshold: float = 0.35

    inference_threads: int = 2
    # Live face mode sends about 120 requests per minute.
    rate_limit_per_minute: int = 240


@lru_cache
def get_settings() -> Settings:
    return Settings()
