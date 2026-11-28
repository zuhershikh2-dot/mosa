import importlib
import sys

import pytest

from app.core.config import Settings
from app.providers.base import ProviderError, ProviderRequest, ProviderResult
from app.providers.factory import create_provider


@pytest.fixture(autouse=True)
def clear_gemini_sdk_modules():
    """Keep the SDK-import assertions independent of earlier test modules."""
    for name in tuple(sys.modules):
        if name == "google.genai" or name.startswith("google.genai."):
            sys.modules.pop(name, None)
    yield


def enabled_settings(*, provider="gemini"):
    values = {
        "_env_file": None,
        "ai_enabled": True,
        "ai_provider": provider,
    }
    if provider == "gemini":
        values.update(
            gemini_api_key="synthetic-test-key",
            gemini_model="synthetic-test-model",
        )
    return Settings(**values)


class FakeProvider:
    def __init__(self):
        self.close_count = 0

    async def generate(self, request: ProviderRequest) -> ProviderResult:
        return ProviderResult(content="fake", provider="fake", model="test")

    async def aclose(self):
        self.close_count += 1


def test_importing_factory_does_not_import_gemini_sdk(monkeypatch):
    original_import = __import__

    def guarded_import(name, *args, **kwargs):
        if name == "google" or name.startswith("google.genai"):
            raise AssertionError("factory import must not load Gemini SDK")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded_import)
    factory_module = importlib.import_module("app.providers.factory")
    importlib.reload(factory_module)

    assert callable(factory_module.create_provider)
    assert "google.genai" not in sys.modules


def test_factory_registers_gemini_without_constructing_sdk_client(monkeypatch):
    from app.providers import gemini_provider

    fake = FakeProvider()
    calls = []

    def construct(settings):
        calls.append(settings)
        return fake

    monkeypatch.setattr(gemini_provider, "GeminiProvider", construct)

    provider = create_provider(enabled_settings())

    assert provider is fake
    assert len(calls) == 1
    assert calls[0].ai_provider == "gemini"
    assert "google.genai" not in sys.modules


def test_factory_does_not_construct_gemini_when_disabled(monkeypatch):
    from app.providers import gemini_provider

    def fail_if_constructed(settings):
        raise AssertionError("disabled AI must not construct Gemini")

    monkeypatch.setattr(gemini_provider, "GeminiProvider", fail_if_constructed)
    settings = Settings(_env_file=None, ai_enabled=False, gemini_model=None)

    assert create_provider(settings) is None


def test_factory_unknown_provider_fails_safely_without_fallback():
    settings = enabled_settings(provider="unknown")

    with pytest.raises(ProviderError) as error:
        create_provider(settings)

    assert str(error.value) == "provider_configuration_error"


@pytest.mark.anyio
async def test_ai_disabled_lifespan_sets_state_none_without_initializing_provider():
    from app.main import create_app

    def fail_if_constructed(settings):
        raise AssertionError("disabled startup must not construct a provider")

    application = create_app(
        settings=Settings(_env_file=None, ai_enabled=False),
        provider_factories={"gemini": fail_if_constructed},
    )

    async with application.router.lifespan_context(application):
        assert application.state.text_generation_provider is None
    assert application.state.text_generation_provider is None


@pytest.mark.anyio
async def test_ai_enabled_lifespan_constructs_once_stores_and_closes_owned_provider(monkeypatch):
    from app.main import create_app
    from app.providers import gemini_provider

    provider = FakeProvider()
    calls = []

    def construct(settings):
        calls.append(settings)
        return provider

    monkeypatch.setattr(gemini_provider, "GeminiProvider", construct)
    application = create_app(settings=enabled_settings())

    async with application.router.lifespan_context(application):
        assert application.state.text_generation_provider is provider
        assert len(calls) == 1
        assert provider.close_count == 0

    assert len(calls) == 1
    assert provider.close_count == 1
    assert application.state.text_generation_provider is None


@pytest.mark.anyio
async def test_startup_failure_is_safe_and_does_not_expose_constructor_details(monkeypatch):
    from app.main import create_app
    from app.providers import gemini_provider

    def fail_initialization(settings):
        raise RuntimeError("private credential initialization detail")

    monkeypatch.setattr(gemini_provider, "GeminiProvider", fail_initialization)
    application = create_app(settings=enabled_settings())

    with pytest.raises(ProviderError) as error:
        async with application.router.lifespan_context(application):
            pytest.fail("startup should not complete")

    assert str(error.value) == "provider_configuration_error"
    assert "private credential" not in str(error.value)
    assert application.state.text_generation_provider is None


@pytest.mark.anyio
async def test_owned_provider_is_closed_when_application_body_raises(monkeypatch):
    from app.main import create_app
    from app.providers import gemini_provider

    provider = FakeProvider()
    monkeypatch.setattr(gemini_provider, "GeminiProvider", lambda settings: provider)
    application = create_app(settings=enabled_settings())

    with pytest.raises(RuntimeError, match="application failure"):
        async with application.router.lifespan_context(application):
            raise RuntimeError("application failure")

    assert provider.close_count == 1
    assert application.state.text_generation_provider is None


@pytest.mark.anyio
async def test_injected_provider_is_not_closed_by_application():
    from app.main import create_app

    provider = FakeProvider()
    application = create_app(
        settings=enabled_settings(provider="fake"),
        provider_factories={"fake": lambda settings: provider},
    )

    async with application.router.lifespan_context(application):
        assert application.state.text_generation_provider is provider

    assert provider.close_count == 0
