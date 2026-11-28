"""HTTP endpoint for the Version 1 analytics contract."""

from fastapi import APIRouter

from app.analytics.service import (
    AnalyticsComputationTimeout,
    SAFE_TIMEOUT_MESSAGE,
    calculate_analytics_with_timeout,
)
from app.core.errors import ServiceError
from app.schemas.analytics_request import AnalyticsRequestInput
from app.schemas.analytics_response import AnalyticsResponseOutput

router = APIRouter(tags=["analytics"])


@router.post("/analytics", response_model=AnalyticsResponseOutput)
def analytics(request: AnalyticsRequestInput) -> AnalyticsResponseOutput:
    """Validate and delegate analytics computation without logging input data."""
    try:
        return calculate_analytics_with_timeout(request)
    except AnalyticsComputationTimeout:
        raise ServiceError(504, "processing_timeout", SAFE_TIMEOUT_MESSAGE) from None
