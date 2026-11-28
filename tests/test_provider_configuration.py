import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.providers.base import (
    ProviderError,
    ProviderErrorCategory,
    ProviderRequest,
    ProviderResult,
    TextGenerationProvider,
)
from app.providers.factory import create_provider


def settings_without_env(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_ai_settings_default_to_disabled_gemini_and_bounded_retry():
    settings = settings_without_env()

    assert settings.ai_enabled is False
    assert settings.ai_provider == "gemini"
    assert settings.ai_timeout_seconds == 20.0
    assert settings.ai_max_retries == 1
    assert settings.ai_retry_backoff_seconds == 1.0
    assert settings.gemini_api_key is None
    assert settings.gemini_model is None


def test_valid_gemini_settings_are_accepted():
    settings = settings_without_env(
        ai_enabled=True,
        ai_provider="gemini",
        gemini_api_key="placeholder-secret",
        gemini_model="approved-model",
    )

    assert settings.ai_enabled is True
    assert settings.gemini_model == "approved-model"


@pytest.mark.parametrize("timeout", [0, -1, 120.1, "not-a-number"])
def test_invalid_timeout_values_are_rejected(timeout):
    with pytest.raises(ValidationError):
        settings_without_env(ai_timeout_seconds=timeout)


def test_boolean_timeout_is_rejected():
    with pytest.raises(ValidationError):
        settings_without_env(ai_timeout_seconds=True)


@pytest.mark.parametrize("retry_count", [-1, 2, True, "many"])
def test_invalid_retry_counts_are_rejected(retry_count):
    with pytest.raises(ValidationError):
        settings_without_env(ai_max_retries=retry_count)


@pytest.mark.parametrize("backoff", [-0.1, 10.1, "later"])
def test_invalid_retry_backoff_values_are_rejected(backoff):
    with pytest.raises(ValidationError):
        settings_without_env(ai_retry_backoff_seconds=backoff)


def test_boolean_retry_backoff_is_rejected():
    with pytest.raises(ValidationError):
        settings_without_env(ai_retry_backoff_seconds=False)


def test_ai_settings_load_uppercase_environment_names(monkeypatch):
    monkeypatch.setenv("AI_ENABLED", "true")
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("AI_TIMEOUT_SECONDS", "25")
    monkeypatch.setenv("AI_MAX_RETRIES", "1")
    monkeypatch.setenv("AI_RETRY_BACKOFF_SECONDS", "2.5")
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder-secret")
    monkeypatch.setenv("GEMINI_MODEL", "approved-model")

    settings = Settings(_env_file=None)

    assert settings.ai_enabled is True
    assert settings.ai_provider == "gemini"
    assert settings.ai_timeout_seconds == 25
    assert settings.ai_max_retries == 1
    assert settings.ai_retry_backoff_seconds == 2.5
    assert settings.gemini_model == "approved-model"


def test_gemini_credentials_are_not_required_while_ai_is_disabled():
    settings = settings_without_env(ai_enabled=False, gemini_api_key=None)

    assert settings.gemini_api_key is None


def test_secret_is_masked_in_representation_and_serialization():
    secret = "never-print-this-secret"
    settings = settings_without_env(gemini_api_key=secret)

    assert secret not in repr(settings)
    assert secret not in settings.model_dump_json()


def test_factory_returns_none_when_ai_is_disabled_without_constructing_provider():
    calls = []

    def constructor(settings):
        calls.append(settings)
        raise AssertionError("disabled factory must not construct")

    provider = create_provider(
        settings_without_env(),
        provider_factories={"gemini": constructor},
    )

    assert provider is None
    assert calls == []


def test_factory_selects_registered_fake_using_server_settings():
    class FakeProvider:
        async def generate(self, request: ProviderRequest) -> ProviderResult:
            return ProviderResult(content="fake", provider="fake", model="test")

    fake = FakeProvider()
    received = []

    def construct(settings):
        received.append(settings.ai_provider)
        return fake

    settings = settings_without_env(ai_enabled=True, ai_provider="fake")
    provider = create_provider(settings, provider_factories={"fake": construct})

    assert isinstance(provider, TextGenerationProvider)
    assert provider is fake
    assert received == ["fake"]


def test_factory_fails_safely_for_unregistered_provider_without_fallback():
    calls = []

    def gemini_constructor(settings):
        calls.append("gemini")
        return object()

    settings = settings_without_env(ai_enabled=True, ai_provider="unknown")

    with pytest.raises(ProviderError) as error:
        create_provider(settings, provider_factories={"gemini": gemini_constructor})

    assert error.value.category is ProviderErrorCategory.CONFIGURATION
    assert str(error.value) == "provider_configuration_error"
    assert calls == []


def test_factory_hides_provider_constructor_exception_message():
    sensitive_message = "credential=must-not-escape"

    def failing_constructor(settings):
        raise RuntimeError(sensitive_message)

    settings = settings_without_env(ai_enabled=True, ai_provider="fake")

    with pytest.raises(ProviderError) as error:
        create_provider(settings, provider_factories={"fake": failing_constructor})

    assert error.value.category is ProviderErrorCategory.CONFIGURATION
    assert str(error.value) == "provider_configuration_error"
    assert sensitive_message not in str(error.value)


def test_explicitly_empty_registry_does_not_construct_or_fallback():
    calls = []

    def fallback_constructor(settings):
        calls.append(settings.ai_provider)
        raise AssertionError("empty registry must not use a fallback")

    settings = settings_without_env(ai_enabled=True, ai_provider="fake")

    with pytest.raises(ProviderError) as error:
        create_provider(settings, provider_factories={})

    assert error.value.category is ProviderErrorCategory.CONFIGURATION
    assert calls == []


def test_enabled_gemini_requires_key_and_model_without_echoing_secret():
    with pytest.raises(ValidationError) as error:
        settings_without_env(ai_enabled=True, ai_provider="gemini")

    assert "GEMINI_API_KEY" in str(error.value)
    assert "secret" not in str(error.value).lower()

    with pytest.raises(ValidationError) as model_error:
        settings_without_env(
            ai_enabled=True,
            ai_provider="gemini",
            gemini_api_key="placeholder-secret",
        )

    assert "GEMINI_MODEL" in str(model_error.value)
    assert "placeholder-secret" not in str(model_error.value)



