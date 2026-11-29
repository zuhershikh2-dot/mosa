from contextlib import asynccontextmanager
from collections.abc import Mapping
from inspect import isawaitable
from typing import AsyncIterator
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI

from app.assistant.service import AssistantService
from app.assistant.planner import AssistantPlanner
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import install_error_handlers
from app.core.logging import configure_logging
from app.middleware.resource_limits import AnalyticsRequestResourceProtectionMiddleware
from app.middleware.service_api_key import ServiceApiKeyMiddleware
from app.providers.base import TextGenerationProvider
from app.providers.factory import ProviderConstructor, create_provider


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    provider_factories: Mapping[str, ProviderConstructor] | None = app.state.provider_factories
    # Custom registries supply externally owned providers; only the default registry is app-owned.
    owns_provider = provider_factories is None
    provider: TextGenerationProvider | None = None
    configure_logging(settings.log_level)
    app.state.text_generation_provider = None
    app.state.assistant_service = None
    app.state.assistant_planner = None
    try:
        provider = create_provider(settings, provider_factories=provider_factories)
        app.state.text_generation_provider = provider
        app.state.assistant_service = AssistantService(provider, enabled=settings.ai_enabled)
        app.state.assistant_planner = AssistantPlanner(provider, enabled=settings.ai_enabled)
        yield
    finally:
        try:
            if owns_provider and provider is not None:
                close = getattr(provider, "aclose", None)
                if callable(close):
                    close_result = close()
                    if isawaitable(close_result):
                        await close_result
        finally:
            app.state.text_generation_provider = None
            app.state.assistant_service = None
            app.state.assistant_planner = None


def create_app(
    *,
    settings: Settings | None = None,
    provider_factories: Mapping[str, ProviderConstructor] | None = None,
) -> FastAPI:
    """Create the FastAPI application and configure its provider registry.

    ``provider_factories`` maps provider names to constructors. Passing ``None``
    selects the default registry, and the application owns and closes providers
    created from it during shutdown. Providers created through a supplied custom
    registry are externally owned; the caller supplying that registry is
    responsible for cleaning them up. The application only closes providers it
    owns.
    """
    settings = settings if settings is not None else get_settings()
    application = FastAPI(
        application.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.provider_factories = provider_factories
    application.state.text_generation_provider = None
    application.state.assistant_service = None
    application.state.assistant_planner = None
    application.add_middleware(AnalyticsRequestResourceProtectionMiddleware)
    # Registered after resource protection so authentication rejects requests before body parsing.
    application.add_middleware(ServiceApiKeyMiddleware, api_key=settings.service_api_key)
    application.include_router(api_router, prefix="/api/v1")
    install_error_handlers(application)

    @application.get("/", tags=["service"])
    def root() -> dict[str, str]:
        return {"service": settings.app_name, "version": settings.app_version}

    return application


app = create_app()
