"""Single-request assistant orchestration over the provider-neutral interface."""

from __future__ import annotations

import hashlib
import json
import logging

from pydantic import ValidationError

from app.assistant.prompts import build_provider_request
from app.assistant.schemas import (
    AssistantErrorCategory,
    AssistantRequest,
    AssistantResponse,
    AssistantStatus,
    ConversationIntent,
    ConversationRequest,
    DIRECT_CONVERSATION_FACT_TYPES,
    GeneratedExplanation,
    GENERATION_FACT_TYPES,
)
from app.providers.base import (
    ProviderError,
    ProviderErrorCategory,
    ProviderResult,
    TextGenerationProvider,
)

logger = logging.getLogger("sanad_ai")
class AssistantService:
    """Generate one grounded explanation without retaining request content."""

    def __init__(self, provider: TextGenerationProvider | None, *, enabled: bool) -> None:
        self._provider = provider
        self._enabled = enabled

    async def respond(self, request: AssistantRequest) -> AssistantResponse:
        provider_error_category: ProviderErrorCategory | None = None
        provider_http_status: int | None = None
        if not self._enabled:
            return self._finish(request, self._error(request, AssistantErrorCategory.DISABLED))
        direct = isinstance(request, ConversationRequest) and request.intent is ConversationIntent.DIRECT_QUERY
        allowed_types = GENERATION_FACT_TYPES | (DIRECT_CONVERSATION_FACT_TYPES if direct else set())
        if any(fact.fact_type not in allowed_types for fact in request.facts):
            return self._finish(request, self._error(request, AssistantErrorCategory.UNSUPPORTED_INPUT))
        if not request.facts:
            return self._finish(request, self._error(request, AssistantErrorCategory.INSUFFICIENT_DATA))
        if self._provider is None:
            return self._finish(request, self._error(request, AssistantErrorCategory.UNAVAILABLE))

        try:
            provider_result = await self._provider.generate(build_provider_request(request))
        except ProviderError as exc:
            provider_error_category = exc.category
            status = getattr(exc, "http_status", None)
            if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
                provider_http_status = status
            return self._finish(
                request,
                self._error(request, self._map_provider_error(exc.category)),
                provider_error_category=provider_error_category,
                provider_http_status=provider_http_status,
            )
        except Exception:
            # Never propagate provider internals or request content to public callers.
            provider_error_category = ProviderErrorCategory.UNKNOWN
            return self._finish(
                request,
                self._error(request, AssistantErrorCategory.UNAVAILABLE),
                provider_error_category=provider_error_category,
            )

        if not isinstance(provider_result, ProviderResult):
            return self._finish(request, self._error(request, AssistantErrorCategory.INVALID_OUTPUT))

        try:
            generated = self._parse_generated(provider_result.content)
            allowed_fact_ids = {fact.fact_id for fact in request.facts}
            if any(fact_id not in allowed_fact_ids for fact_id in generated.referenced_fact_ids):
                return self._finish(request, self._error(request, AssistantErrorCategory.INVALID_OUTPUT))
        except (ValueError, TypeError, ValidationError, json.JSONDecodeError):
            return self._finish(request, self._error(request, AssistantErrorCategory.INVALID_OUTPUT))

        response = AssistantResponse(
            request_id=request.request_id,
            status=AssistantStatus.COMPLETED,
            language=request.language,
            facts=request.facts,
            explanation=generated.explanation,
            referenced_fact_ids=generated.referenced_fact_ids,
        )
        completed_response = self._finish(request, response)
        return completed_response

    def _finish(
        self,
        request: AssistantRequest,
        response: AssistantResponse,
        *,
        provider_error_category: ProviderErrorCategory | None = None,
        provider_http_status: int | None = None,
    ) -> AssistantResponse:
        """Record fixed, request-scoped diagnostic metadata without content."""
        try:
            metadata = {
                "event": "assistant.response.diagnostic",
                "correlation_id": hashlib.sha256(request.request_id.encode("ascii")).hexdigest()[:16],
                "ai_enabled": self._enabled,
                "provider_available": self._provider is not None,
                "provider_error_category": (
                    provider_error_category.value if provider_error_category is not None else None
                ),
                "provider_http_status": provider_http_status,
                "assistant_status": response.status.value,
                "assistant_error_category": (
                    response.error_category.value if response.error_category is not None else None
                ),
            }
            logger.info("assistant.response.diagnostic %s", json.dumps(metadata, separators=(",", ":")))
        except Exception:
            # Temporary diagnostics must never change response handling.
            pass
        return response

    @staticmethod
    def _parse_generated(content: str | dict) -> GeneratedExplanation:
        if isinstance(content, str):
            def reject_constant(value: str) -> None:
                raise ValueError(f"invalid JSON constant: {value}")

            payload = json.loads(content, parse_constant=reject_constant)
        elif isinstance(content, dict):
            payload = content
        else:
            raise TypeError("provider content must be text or an object")
        return GeneratedExplanation.model_validate(payload)

    @staticmethod
    def _map_provider_error(category: ProviderErrorCategory) -> AssistantErrorCategory:
        if category is ProviderErrorCategory.TIMEOUT:
            return AssistantErrorCategory.TIMEOUT
        if category is ProviderErrorCategory.INVALID_RESPONSE:
            return AssistantErrorCategory.INVALID_OUTPUT
        return AssistantErrorCategory.UNAVAILABLE

    @staticmethod
    def _error(request: AssistantRequest, category: AssistantErrorCategory) -> AssistantResponse:
        return AssistantResponse(
            request_id=request.request_id,
            status=AssistantStatus.ERROR,
            language=request.language,
            error_category=category,
        )
