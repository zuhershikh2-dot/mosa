"""Authenticate internal service-to-service API requests."""

from secrets import compare_digest

from pydantic import SecretStr
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class ServiceApiKeyMiddleware:
    """Protect API routes with the configured shared service API key."""

    def __init__(self, app: ASGIApp, *, api_key: SecretStr | None) -> None:
        self.app = app
        configured_value = api_key.get_secret_value() if api_key is not None else ""
        if not configured_value or configured_value.strip() != configured_value:
            self.configured_key: bytes | None = None
        else:
            try:
                encoded_key = configured_value.encode("ascii")
            except UnicodeEncodeError:
                self.configured_key = None
            else:
                self.configured_key = (
                    encoded_key
                    if encoded_key and all(33 <= character <= 126 for character in encoded_key)
                    else None
                )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._is_protected_api(scope):
            await self.app(scope, receive, send)
            return

        if self.configured_key is None:
            await self._reject(
                scope,
                send,
                status_code=503,
                code="service_authentication_unavailable",
                message="Service authentication is unavailable.",
            )
            return

        supplied_keys = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"x-service-api-key"
        ]
        if len(supplied_keys) != 1 or not compare_digest(supplied_keys[0], self.configured_key):
            await self._reject(
                scope,
                send,
                status_code=401,
                code="service_authentication_failed",
                message="Authentication failed.",
            )
            return

        await self.app(scope, receive, send)

    @staticmethod
    def _is_protected_api(scope: Scope) -> bool:
        path = scope.get("path", "")
        is_health_check = path == "/api/v1/health" and scope.get("method") == "GET"
        return path.startswith("/api/") and not is_health_check

    @staticmethod
    async def _reject(
        scope: Scope,
        send: Send,
        *,
        status_code: int,
        code: str,
        message: str,
    ) -> None:
        response = JSONResponse(
            status_code=status_code,
            content={"error": {"code": code, "message": message}},
        )
        await response(scope, None, send)
