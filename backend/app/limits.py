"""ASGI middleware: request size, a basic per-client rate limit, and security headers."""

import time
from collections import defaultdict, deque

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app.errors import error_response

CSP = (
    "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
    "font-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
)


class LimitsMiddleware:
    """Counts are in memory, so the limit is per process. That is enough for one small server."""

    def __init__(self, app: ASGIApp, per_minute: int, max_body: int) -> None:
        self.app, self.per_minute, self.max_body = app, per_minute, max_body
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def _limited(self, client: str) -> bool:
        now = time.monotonic()
        if len(self.hits) > 10_000:
            self.hits = defaultdict(deque, {k: v for k, v in self.hits.items() if v and now - v[-1] < 60})
        hits = self.hits[client]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return True
        hits.append(now)
        return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Permissions-Policy"] = "camera=(self), microphone=(self), geolocation=()"
                if not scope["path"].startswith("/api/docs"):  # Swagger UI loads from a CDN
                    headers["Content-Security-Policy"] = CSP
                if scope["path"].startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        if scope["method"] == "POST":
            length = Headers(scope=scope).get("content-length", "")
            refusal = None
            # The server never reads past Content-Length, so checking it bounds the whole upload.
            if not length.isdigit():
                refusal = error_response(411, "length_required", "The request must state its Content-Length.")
            elif int(length) > self.max_body:
                refusal = error_response(413, "too_large", "The upload is too large.")
            elif self._limited(scope["client"][0] if scope.get("client") else "unknown"):
                refusal = error_response(429, "rate_limited", "Too many requests. Wait a moment and try again.")
                refusal.headers["Retry-After"] = "10"
            if refusal:
                return await refusal(scope, receive, send_with_headers)
        await self.app(scope, receive, send_with_headers)
