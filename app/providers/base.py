"""Provider-neutral request, result, error, and interface contracts.

These types intentionally have no dependency on provider SDKs, FastAPI, or the
deterministic analytics implementation.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt, StringConstraints


NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ProviderIdentifier = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,31}$")
]
ModelIdentifier = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]


class ProviderRequest(BaseModel):
    """Minimal application-owned input for a single generation operation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    system_instruction: NonEmptyText = Field(max_length=8_000)
    task_input: NonEmptyText = Field(max_length=32_000)
    output_schema: dict[str, JsonValue] | None = None
    output_token_limit: StrictInt | None = Field(default=None, ge=1, le=32_768)


class TokenUsage(BaseModel):
    """Optional normalized token counts; providers may not report both values."""

    model_config = ConfigDict(extra="forbid", strict=True)

    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)


class OperationalMetadata(BaseModel):
    """Small allowlist of operational values safe to retain for diagnostics."""

    model_config = ConfigDict(extra="forbid", strict=True)

    latency_ms: StrictInt | None = Field(default=None, ge=0)
    finish_reason: Literal["complete", "length", "blocked", "unknown"] | None = None


class ProviderResult(BaseModel):
    """Normalized generated content with no provider SDK response objects."""

    model_config = ConfigDict(extra="forbid", strict=True)

    content: NonEmptyText | dict[str, JsonValue]
    provider: ProviderIdentifier
    model: ModelIdentifier
    usage: TokenUsage | None = None
    operational: OperationalMetadata | None = None


class ProviderErrorCategory(StrEnum):
    """Application-owned classification of provider failures."""

    CONFIGURATION = "configuration"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    INVALID_RESPONSE = "invalid_response"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNKNOWN = "unknown"


_SAFE_ERROR_CODES = {
    ProviderErrorCategory.CONFIGURATION: "provider_configuration_error",
    ProviderErrorCategory.RATE_LIMITED: "provider_rate_limited",
    ProviderErrorCategory.TIMEOUT: "provider_timeout",
    ProviderErrorCategory.UNAVAILABLE: "provider_unavailable",
    ProviderErrorCategory.INVALID_RESPONSE: "provider_invalid_response",
    ProviderErrorCategory.UNSUPPORTED_CAPABILITY: "provider_unsupported_capability",
    ProviderErrorCategory.UNKNOWN: "provider_error",
}


class ProviderError(Exception):
    """Normalized provider failure with a safe code and retryability signal.

    Provider-specific exception text must not be passed to this constructor or
    attached as its public message.
    """

    def __init__(
        self,
        category: ProviderErrorCategory,
        *,
        retryable: bool = False,
    ) -> None:
        if not isinstance(category, ProviderErrorCategory):
            raise TypeError("category must be a ProviderErrorCategory")
        if not isinstance(retryable, bool):
            raise TypeError("retryable must be a bool")
        self.category = category
        self.code = _SAFE_ERROR_CODES[category]
        self.retryable = retryable
        super().__init__(self.code)


@runtime_checkable
class TextGenerationProvider(Protocol):
    """Asynchronous provider contract for application-owned generation DTOs."""

    async def generate(self, request: ProviderRequest) -> ProviderResult:
        """Generate content or raise a normalized ``ProviderError``."""
        ...

