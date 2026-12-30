"""Shared by the routes: access to the service, bounded upload reading, and the inference thread pool."""

from collections.abc import Callable
from typing import Annotated

import anyio
from fastapi import Depends, Form, Request, UploadFile

from backend.app.errors import InvalidInput, TooLarge
from backend.app.schemas import ErrorBody
from backend.app.service import Service


def get_service(request: Request) -> Service:
    return request.app.state.service


ServiceDep = Annotated[Service, Depends(get_service)]
Threshold = Annotated[float | None, Form(ge=0, le=1, allow_inf_nan=False)]
RESPONSES: dict[int | str, dict] = {c: {"model": ErrorBody} for c in (413, 422, 429, 500, 503)}


async def read_upload(upload: UploadFile, limit: int, kind: str) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise TooLarge(f"The {kind} is larger than {limit // (1024 * 1024)} MB.")
    if not data:
        raise InvalidInput(f"The {kind} file is empty.")
    return data


async def in_pool[T](request: Request, run: Callable[[], T]) -> T:
    """Inference is slow and blocking, so it must not run on the event loop."""
    return await anyio.to_thread.run_sync(run, limiter=request.app.state.inference_limiter)
