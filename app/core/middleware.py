"""FastAPI middleware registration for CORS, request logging, and timing."""

import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core import constants
from app.core.logging import logger


class RequestTimingMiddleware:
    """Pure ASGI middleware for request logging and X-Process-Time-Ms timing."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_time = time.perf_counter()
        method = scope.get("method", "")
        path = scope.get("path", "")
        raw_query = scope.get("query_string", b"")
        query = f"?{raw_query.decode('latin-1')}" if raw_query else ""
        client = scope.get("client")
        client_ip = client[0] if client else "unknown"
        logger.info(f"Incoming request: {method} {path}{query} from {client_ip}")

        status_code: int | None = None

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                duration_ms = (time.perf_counter() - start_time) * 1000
                headers = MutableHeaders(scope=message)
                headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            duration_ms = (time.perf_counter() - start_time) * 1000
            logger.error(f"Failed request: {method} {path}{query} after {duration_ms:.2f}ms")
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.info(f"Completed request: {method} {path} -> {status_code} ({duration_ms:.2f}ms)")


def register_middleware(app: FastAPI) -> None:
    """Register CORS, request logging, and execution timing middleware."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=constants.CORS_ORIGINS,
        allow_credentials=constants.CORS_ALLOW_CREDENTIALS,
        allow_methods=constants.CORS_ALLOW_METHODS,
        allow_headers=constants.CORS_ALLOW_HEADERS,
    )
    app.add_middleware(RequestTimingMiddleware)
