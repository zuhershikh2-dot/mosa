import logging
from collections import Counter
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("sanad_ai")

_ENUM_ERROR_TYPES = frozenset({"enum"})
_MISSING_ERROR_TYPES = frozenset({"missing"})
_TYPE_ERROR_TYPES = frozenset({"string_type"})


def _fact_type_error_category(error_type: object) -> str:
    """Map known Pydantic error identifiers to fixed, safe log categories."""
    if not isinstance(error_type, str):
        return "other_validation_error"
    if error_type in _ENUM_ERROR_TYPES:
        return "enum_validation_error"
    if error_type in _MISSING_ERROR_TYPES:
        return "missing_field_error"
    if error_type in _TYPE_ERROR_TYPES:
        return "type_validation_error"

    return "other_validation_error"


def _log_fact_type_validation_errors(exc: RequestValidationError) -> None:
    """Log fixed categories for fact_type errors without exposing request data."""
    try:
        counts: Counter[str] = Counter()
        for error in exc.errors():
            if not isinstance(error, dict):
                continue
            location = error.get("loc")
            if (
                isinstance(location, (tuple, list))
                and location
                and location[-1] == "fact_type"
            ):
                counts[_fact_type_error_category(error.get("type"))] += 1

        for category, count in sorted(counts.items()):
            logger.warning(
                "assistant.validation.fact_type category=%s error_count=%d",
                category,
                count,
            )
    except Exception:
        # Diagnostic logging must not change the existing 422 response behavior.
        return


class ServiceError(Exception):
    """An expected error safe to return to an API client."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(message)


def error_body(code: str, message: str, details: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"error": error}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.code, exc.message),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body("http_error", "Request failed."),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        _log_fact_type_validation_errors(exc)
        # Expose field locations and error kinds only; never echo rejected values.
        details = [
            {"location": list(error.get("loc", ())), "type": error.get("type", "invalid")}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=error_body("validation_error", "Request validation failed.", details),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        # Do not log exception text or payloads; they may contain sensitive data.
        logger.error("Unhandled application error (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content=error_body("internal_error", "An internal error occurred."),
        )
