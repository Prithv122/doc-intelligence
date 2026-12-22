"""Outermost ASGI layer: what is checked before, and added after, everything else."""

from __future__ import annotations

import logging
import re
import uuid

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 16 * 1024
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_METHODS = frozenset({"GET", "HEAD", "POST", "OPTIONS"})
_DOC_PAGES = frozenset({"/docs", "/redoc"})
_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}

log = logging.getLogger(__name__)


class Guard:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope["headers"])
        given = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = given if _SAFE_REQUEST_ID.fullmatch(given) else uuid.uuid4().hex
        # The inner logging middleware trusts both of these headers: it would copy any
        # request id into logs and replies, and write an X-API-Key value into every line.
        scope = dict(
            scope,
            headers=[
                (name, value)
                for name, value in scope["headers"]
                if name not in (b"x-request-id", b"x-api-key")
            ]
            + [(b"x-request-id", request_id.encode("ascii"))],
        )
        started = False

        async def reply(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                out = MutableHeaders(scope=message)
                out.update(_HEADERS)
                out["X-Request-ID"] = request_id
                if scope["path"] not in _DOC_PAGES:
                    out["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
            await send(message)

        async def refuse(status: int, detail: str) -> None:
            body = {"detail": detail, "request_id": request_id}
            await JSONResponse(body, status)(scope, receive, reply)

        # An unknown method would become a new metric series.
        if scope["method"] not in _METHODS:
            await refuse(405, "Method not allowed")
            return

        # Read the body here so the cap also holds for chunked uploads.
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > MAX_BODY_BYTES:
                await refuse(413, "Request body too large")
                return

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        try:
            await self.app(scope, replay, reply)
        except Exception:
            log.exception("unhandled error, request %s", request_id)
            if started:
                raise
            await refuse(500, "Internal server error")
