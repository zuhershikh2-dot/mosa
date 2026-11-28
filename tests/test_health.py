import pytest

from app.core.config import Settings
from app.schemas.common import HealthResponse


pytestmark = pytest.mark.anyio


async def test_application_initializes() -> None:
    from app.main import create_app

    application = create_app()
    assert application.title == "SANAD AI Intelligence Service"
    assert application.version == "0.1.0"


async def test_health_endpoint_returns_expected_schema(client) -> None:
    response = await client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "SANAD AI Intelligence Service",
        "status": "ok",
        "version": "0.1.0",
    }
    assert HealthResponse.model_validate(response.json())
    assert set(response.json()) == {"service", "status", "version"}


async def test_root_endpoint_returns_service_information(client) -> None:
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "service": "SANAD AI Intelligence Service",
        "version": "0.1.0",
    }


async def test_unknown_route_uses_standard_error_response(client) -> None:
    response = await client.get("/not-a-route")

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "http_error", "message": "Request failed."}
    }


async def test_settings_have_safe_local_defaults(monkeypatch) -> None:
    for name in ("APP_NAME", "APP_VERSION", "APP_ENV", "DEBUG", "HOST", "PORT", "LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_name == "SANAD AI Intelligence Service"
    assert settings.app_version == "0.1.0"
    assert settings.app_env == "development"
    assert settings.debug is False
    assert settings.host == "127.0.0.1"
    assert settings.port == 8001
    assert settings.log_level == "INFO"
