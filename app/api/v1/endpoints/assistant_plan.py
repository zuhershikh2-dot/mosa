from fastapi import APIRouter, Request
from app.assistant.schemas import AssistantPlanRequest, AssistantQueryPlan

router = APIRouter(tags=["assistant"])

@router.post("/assistant/plan", response_model=AssistantQueryPlan)
async def assistant_plan(request: AssistantPlanRequest, http_request: Request) -> AssistantQueryPlan:
    service = getattr(http_request.app.state, "assistant_planner", None)
    if service is None:
        return AssistantQueryPlan(status="ambiguous")
    try:
        return await service.plan(request)
    except Exception:
        return AssistantQueryPlan(status="ambiguous")
