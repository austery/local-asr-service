"""Reject oversized and cross-origin transcription uploads before parsing."""

import re
from collections.abc import Sequence
from urllib.parse import SplitResult, urlsplit

from starlette.datastructures import URL, Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src import config

_UPLOAD_PATH = "/v1/audio/transcriptions"
_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_DEFAULT_PORTS = {"http": 80, "https": 443}
# A serialized origin has only a scheme and authority. URL parsing validates the address and port.
_ORIGIN_PATTERN = re.compile(
    r"[a-zA-Z][a-zA-Z0-9+.-]*://(?:[a-zA-Z0-9._-]+|\[[a-fA-F0-9:.]+\])(?::[0-9]+)?"
)


def _origin_parts(url: SplitResult) -> tuple[str, str | None, int | None]:
    port = url.port
    return url.scheme, url.hostname, _DEFAULT_PORTS.get(url.scheme) if port is None else port


def _content_length(headers: Headers) -> int:
    try:
        return int(headers.get("content-length", "0"))
    except ValueError:
        return 0


def is_transcription_upload(scope: Scope) -> bool:
    if scope["type"] != "http" or scope["method"] != "POST":
        return False
    path: str = scope["path"]
    root_path: str = scope.get("root_path", "")
    if path == root_path or path.startswith(root_path + "/"):
        path = path.removeprefix(root_path)
    return path == _UPLOAD_PATH


class UploadGuardMiddleware:
    def __init__(self, app: ASGIApp, allowed_origins: Sequence[str]) -> None:
        self.app = app
        self.allowed_origins = allowed_origins

    def _allows_origin(self, origin: str, scope: Scope) -> bool:
        wildcard = "*" in self.allowed_origins
        if origin == "null":
            return wildcard
        if not _ORIGIN_PATTERN.fullmatch(origin):
            return False
        try:
            origin_parts = _origin_parts(urlsplit(origin))
        except ValueError:
            return False
        return (
            wildcard
            or origin in self.allowed_origins
            or origin_parts == _origin_parts(URL(scope=scope).components)
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not is_transcription_upload(scope):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        origins = headers.getlist("origin")
        if origins and (len(origins) != 1 or not self._allows_origin(origins[0], scope)):
            await JSONResponse({"detail": "Origin not allowed"}, status_code=403)(scope, receive, send)
            return

        max_file_mb = config.MAX_UPLOAD_SIZE_MB
        max_body_bytes = max_file_mb * 1024 * 1024 + _MULTIPART_OVERHEAD_BYTES
        detail = f"File size exceeds maximum allowed ({max_file_mb} MB)"
        if _content_length(headers) > max_body_bytes:
            await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
            return

        received_bytes = 0

        async def receive_limited() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > max_body_bytes:
                    # Starlette closes partial multipart files. FastAPI preserves the HTTP status.
                    raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, receive_limited, send)
