"""HTTP endpoint for the Version 1 analytics contract."""

from fastapi import APIRouter

from app.analytics.service import calculate_analytics
from app.schemas.analytics_request import AnalyticsRequestInput
from app.schemas.analytics_response import AnalyticsResponseOutput

router = APIRouter(tags=["analytics"])


@router.post("/analytics", response_model=AnalyticsResponseOutput)
def analytics(request: AnalyticsRequestInput) -> AnalyticsResponseOutput:
    """Validate and run analytics computation directly."""
    return calculate_analytics(request)
