"""Typed errors. Each one becomes the same JSON shape: {"code": ..., "message": ...}."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

log = logging.getLogger("mira")


class AppError(Exception):
    code = "internal_error"
    status = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ModelUnavailable(AppError):
    code, status = "model_unavailable", 503


class InferenceFailed(AppError):
    code, status = "inference_failed", 500


class InvalidImage(AppError):
    code, status = "invalid_image", 422


class NoFace(AppError):
    code, status = "no_face", 422


class InvalidAudio(AppError):
    code, status = "invalid_audio", 422


class AudioTooShort(AppError):
    code, status = "audio_too_short", 422


class AudioTooLong(AppError):
    code, status = "audio_too_long", 422


class SilentAudio(AppError):
    code, status = "silent_audio", 422


class InvalidInput(AppError):
    code, status = "invalid_input", 422


class TooLarge(AppError):
    code, status = "too_large", 413


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"code": code, "message": message}, status_code=status)


def describe_validation(errors) -> str:
    """Say which field is wrong and why, without echoing the submitted value."""
    parts = []
    for error in errors:
        field = ".".join(str(p) for p in error["loc"] if p != "body")
        parts.append(f"{field}: {error['msg']}" if field else error["msg"])
    return "; ".join(parts)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        return error_response(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return error_response(422, "invalid_input", describe_validation(exc.errors()))

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException):
        return error_response(exc.status_code, "not_found" if exc.status_code == 404 else "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        log.error("Unhandled %s on %s", type(exc).__name__, request.url.path, exc_info=exc)
        return error_response(500, "internal_error", "Something went wrong on the server. The cause is in the server log.")
