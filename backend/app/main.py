"""Run with: uvicorn backend.app.main:app"""

import logging
import os
from contextlib import asynccontextmanager

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import anyio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from backend.app.api import face, fusion, health, models, stress, voice
from backend.app.config import Settings, get_settings
from backend.app.errors import install_error_handlers
from backend.app.limits import LimitsMiddleware
from backend.app.ml.registry import Registry
from backend.app.service import Service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = Service(settings, Registry(settings.models_dir))
        app.state.inference_limiter = anyio.CapacityLimiter(settings.inference_threads)
        await anyio.to_thread.run_sync(app.state.service.warm_up)
        yield

    app = FastAPI(title="MIRA API", version="2.0.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    install_error_handlers(app)
    app.add_middleware(
        LimitsMiddleware,
        per_minute=settings.rate_limit_per_minute,
        max_body=settings.max_image_bytes + settings.max_audio_bytes + 64 * 1024,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    for module in (health, models, face, voice, stress, fusion):
        app.include_router(module.router, prefix="/api/v1")

    index = settings.frontend_dist / "index.html"
    if index.is_file():
        app.mount("/assets", StaticFiles(directory=settings.frontend_dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            """Unknown paths return the app, so reloading /voice works. Unknown API paths stay 404."""
            if path.startswith(("api/", "assets/")):
                raise HTTPException(404, "Not found")
            candidate = (settings.frontend_dist / path).resolve()
            if path and candidate.is_file() and candidate.is_relative_to(settings.frontend_dist.resolve()):
                return FileResponse(candidate)
            return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
