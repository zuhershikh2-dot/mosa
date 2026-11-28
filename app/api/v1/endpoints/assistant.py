"""HTTP endpoint for request-scoped assistant generation."""

from fastapi import APIRouter, Request

from app.assistant.schemas import (
    AssistantErrorCategory,
    AssistantRequest,
    AssistantResponse,
    AssistantStatus,
)

router = APIRouter(tags=["assistant"])


@router.post("/assistant", response_model=AssistantResponse)
async def assistant(request: AssistantRequest, http_request: Request) -> AssistantResponse:
    """Delegate validated input to the lifespan-managed assistant service."""
    service = getattr(http_request.app.state, "assistant_service", None)
    if service is None:
        return AssistantResponse(
            request_id=request.request_id,
            status=AssistantStatus.ERROR,
            language=request.language,
            error_category=AssistantErrorCategory.UNAVAILABLE,
        )

    try:
        return await service.respond(request)
    except Exception:
        # Keep unexpected orchestration failures safe and request-scoped.
        return AssistantResponse(
            request_id=request.request_id,
            status=AssistantStatus.ERROR,
            language=request.language,
            error_category=AssistantErrorCategory.UNAVAILABLE,
        )
