from fastapi import APIRouter

from app.api.v1.endpoints import analytics, assistant, assistant_plan, health

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(analytics.router)
api_router.include_router(assistant.router)
api_router.include_router(assistant_plan.router)
