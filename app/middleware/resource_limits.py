"""Bounded request protection for the future analytics endpoint."""

import json
import re
from typing import Any
from json.decoder import scanstring

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.errors import error_body

MAX_REQUEST_BODY_BYTES = 8 * 1024 * 1024
MAX_READINGS_PER_ARRAY = 10_000
MAX_TOTAL_READINGS = 40_000
ANALYTICS_PATH = "/api/v1/analytics"
PUBLIC_LIMIT_MESSAGE = "The request could not be processed."
_NUMBER_PATTERN = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_CONTAINER_KEYS = {"current_readings", "comparison_readings"}
_ARRAY_KEYS = {"blood_pressure_readings", "blood_glucose_readings"}
_TARGET_PATHS = {
    (container, array)
    for container in _CONTAINER_KEYS
    for array in _ARRAY_KEYS
}


class _MalformedJSON(ValueError):
    """Internal signal to leave malformed JSON to downstream validation."""


class _ReadingArrayScanner:
    """Validate JSON syntax while counting only arrays at the approved paths."""

    def __init__(self, body: bytes) -> None:
        self.text = body.decode(json.detect_encoding(body))
        self.position = 0

    def counts(self) -> tuple[int, int, int, int]:
        self._whitespace()
        summary = self._value(())
        self._whitespace()
        if self.position != len(self.text):
            raise _MalformedJSON

        current = summary.get("current_readings") if isinstance(summary, dict) else None
        comparison = summary.get("comparison_readings") if isinstance(summary, dict) else None
        current = current if isinstance(current, dict) else {}
        comparison = comparison if isinstance(comparison, dict) else {}
        return (
            current.get("blood_pressure_readings") or 0,
            current.get("blood_glucose_readings") or 0,
            comparison.get("blood_pressure_readings") or 0,
            comparison.get("blood_glucose_readings") or 0,
        )

    def _value(self, path: tuple[str, ...] | None) -> Any:
        self._whitespace()
        if self.position >= len(self.text):
            raise _MalformedJSON

        char = self.text[self.position]
        if char == "{":
            return self._object(path)
        if char == "[":
            return self._array(path)
        if char == '"':
            self._string()
            return None
        if char == "t":
            self._literal("true")
            return None
        if char == "f":
            self._literal("false")
            return None
        if char == "n":
            self._literal("null")
            return None
        match = _NUMBER_PATTERN.match(self.text, self.position)
        if match is not None:
            self.position = match.end()
            return None
        raise _MalformedJSON

    def _object(self, path: tuple[str, ...] | None) -> dict[str, Any] | None:
        self.position += 1
        self._whitespace()
        track_root = path == ()
        track_container = path in (("current_readings",), ("comparison_readings",))
        summary: dict[str, Any] | None = {} if track_root or track_container else None

        if self._consume("}"):
            return summary

        while True:
            self._whitespace()
            key = self._string()
            self._whitespace()
            if not self._consume(":"):
                raise _MalformedJSON

            child_path: tuple[str, ...] | None = None
            if track_root and key in _CONTAINER_KEYS:
                child_path = (key,)
            elif track_container and key in _ARRAY_KEYS:
                child_path = path + (key,)

            value = self._value(child_path)
            if summary is not None and child_path is not None:
                # Assigning again matches JSON object's last-duplicate-key behavior.
                summary[key] = value

            self._whitespace()
            if self._consume("}"):
                return summary
            if not self._consume(","):
                raise _MalformedJSON

    def _array(self, path: tuple[str, ...] | None) -> int | None:
        self.position += 1
        self._whitespace()
        is_target = path in _TARGET_PATHS
        length = 0
        if self._consume("]"):
            return 0 if is_target else None

        while True:
            self._value(None)
            length += 1
            self._whitespace()
            if self._consume("]"):
                return length if is_target else None
            if not self._consume(","):
                raise _MalformedJSON

    def _string(self) -> str:
        if self.position >= len(self.text) or self.text[self.position] != '"':
            raise _MalformedJSON
        try:
            value, self.position = scanstring(self.text, self.position + 1, True)
        except ValueError as exc:
            raise _MalformedJSON from exc
        return value

    def _literal(self, literal: str) -> None:
        if not self.text.startswith(literal, self.position):
            raise _MalformedJSON
        self.position += len(literal)

    def _whitespace(self) -> None:
        while self.position < len(self.text) and self.text[self.position] in " \t\r\n":
            self.position += 1

    def _consume(self, char: str) -> bool:
        if self.position < len(self.text) and self.text[self.position] == char:
            self.position += 1
            return True
        return False


def _recognized_array_counts(body: bytes) -> tuple[int, int, int, int]:
    """Count recognized arrays without materializing arbitrary JSON values."""
    return _ReadingArrayScanner(body).counts()


def _count_limit_violation(counts: tuple[int, int, int, int]) -> str | None:
    """Report total first so its independent guard remains explicit and testable."""
    if sum(counts) > MAX_TOTAL_READINGS:
        return "total"
    if any(count > MAX_READINGS_PER_ARRAY for count in counts):
        return "array"
    return None


class AnalyticsRequestResourceProtectionMiddleware:
    """Enforce the approved body and reading-count limits before request parsing."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("path") != ANALYTICS_PATH
            or scope.get("method") != "POST"
        ):
            await self.app(scope, receive, send)
            return

        content_length = self._content_length(scope.get("headers", ()))
        if content_length is not None and content_length > MAX_REQUEST_BODY_BYTES:
            await self._reject(scope, receive, send, 413, "request_too_large")
            return

        body_buffer = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue

            chunk = message.get("body", b"")
            if len(body_buffer) + len(chunk) > MAX_REQUEST_BODY_BYTES:
                body_buffer.clear()
                del body_buffer
                await self._reject(scope, receive, send, 413, "request_too_large")
                return

            body_buffer.extend(chunk)
            if not message.get("more_body", False):
                break

        body = bytes(body_buffer)
        body_buffer.clear()
        del body_buffer

        try:
            counts = _recognized_array_counts(body)
        except (UnicodeDecodeError, _MalformedJSON):
            # Let the downstream route/parser produce its established validation response.
            await self._call_with_body(scope, receive, send, body)
            return
        except RecursionError:
            # The inspection did not complete, so fail closed using the existing
            # validation error contract instead of forwarding an unchecked body.
            del body
            await self._reject(scope, receive, send, 422, "validation_error")
            return

        if _count_limit_violation(counts) is not None:
            del body
            await self._reject(scope, receive, send, 422, "analysis_limit_exceeded")
            return

        await self._call_with_body(scope, receive, send, body)

    @staticmethod
    def _content_length(headers: list[tuple[bytes, bytes]]) -> int | None:
        for name, value in headers:
            if name.lower() == b"content-length":
                try:
                    parsed = int(value)
                except ValueError:
                    return None
                return parsed if parsed >= 0 else None
        return None

    async def _call_with_body(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        body: bytes,
    ) -> None:
        delivered = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        code: str,
    ) -> None:
        response = JSONResponse(
            status_code=status_code,
            content=error_body(code, PUBLIC_LIMIT_MESSAGE, []),
        )
        await response(scope, receive, send)
