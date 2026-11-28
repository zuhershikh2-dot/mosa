"""Small explicit factory for configured text-generation providers."""

from collections.abc import Callable, Mapping

from app.core.config import Settings
from app.providers.base import (
    ProviderError,
    ProviderErrorCategory,
    TextGenerationProvider,
)

ProviderConstructor = Callable[[Settings], TextGenerationProvider]


def _create_gemini_provider(settings: Settings) -> TextGenerationProvider:
    """Import the adapter only after Gemini has been selected and enabled."""
    from app.providers.gemini_provider import GeminiProvider

    return GeminiProvider(settings)


_REGISTERED_PROVIDERS: Mapping[str, ProviderConstructor] = {
    "gemini": _create_gemini_provider,
}


def create_provider(
    settings: Settings,
    *,
    provider_factories: Mapping[str, ProviderConstructor] | None = None,
) -> TextGenerationProvider | None:
    """Construct only the explicitly selected provider, or return None if disabled.

    Custom registrations replace the default registry, which keeps providers
    injectable for tests and future application wiring.
    """
    if not settings.ai_enabled:
        return None

    factories = _REGISTERED_PROVIDERS if provider_factories is None else provider_factories
    constructor = factories.get(settings.ai_provider)
    if constructor is None:
        raise ProviderError(ProviderErrorCategory.CONFIGURATION) from None

    try:
        provider = constructor(settings)
    except Exception:
        # Constructor details can contain credentials or SDK internals.
        raise ProviderError(ProviderErrorCategory.CONFIGURATION) from None

    if not isinstance(provider, TextGenerationProvider):
        raise ProviderError(ProviderErrorCategory.CONFIGURATION) from None
    return provider

