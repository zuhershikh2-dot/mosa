import logging

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, ConfigDict, ValidationError

from app.assistant.schemas import AssistantRequest
from app.core.errors import (
    ServiceError,
    _fact_type_error_category,
    _log_fact_type_validation_errors,
    install_error_handlers,
)
from app.core.logging import configure_logging

pytestmark = pytest.mark.anyio


@pytest.fixture
async def error_client():
    application = FastAPI()
    install_error_handlers(application)

    @application.get("/http-sensitive")
    async def http_sensitive():
        raise HTTPException(
            status_code=418,
            detail="credential=do-not-return-this",
            headers={"X-Error-Context": "preserved"},
        )

    @application.get("/validation")
    async def validation(value: int):
        return {"value": value}

    @application.post("/assistant-validation")
    async def assistant_validation(request: AssistantRequest):
        return {"request_id": request.request_id}

    @application.get("/synthetic-fact-type-validation")
    async def synthetic_fact_type_validation():
        raise RequestValidationError(
            errors=[
                {
                    "type": "synthetic_unrecognized_error_type",
                    "loc": ("body", "synthetic_untrusted_segment", "facts", 0, "fact_type"),
                    "input": "synthetic_rejected_fact_type",
                }
            ]
        )

    @application.get("/unexpected")
    async def unexpected():
        raise RuntimeError("database password=do-not-return-this")

    @application.get("/service-error")
    async def service_error():
        raise ServiceError(409, "conflict", "The request cannot be completed.")

    async with AsyncClient(
        transport=ASGITransport(app=application, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        yield client


async def test_http_exception_hides_arbitrary_detail_and_preserves_status_and_headers(error_client):
    response = await error_client.get("/http-sensitive")

    assert response.status_code == 418
    assert response.headers["x-error-context"] == "preserved"
    assert response.json() == {
        "error": {"code": "http_error", "message": "Request failed."}
    }
    assert "do-not-return-this" not in response.text


async def test_validation_error_does_not_echo_rejected_input(error_client):
    response = await error_client.get("/validation", params={"value": "secret-input-value"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert response.json()["error"]["message"] == "Request validation failed."
    assert "secret-input-value" not in response.text


async def test_invalid_fact_type_logs_fixed_enum_category_and_preserves_422_body(error_client, caplog):
    payload = _synthetic_assistant_payload()
    rejected_value = "synthetic_invalid_fact_type_value"
    payload["facts"][0]["fact_type"] = rejected_value

    with caplog.at_level(logging.WARNING, logger="sanad_ai"):
        response = await error_client.post("/assistant-validation", json=payload)

    assert response.status_code == 422
    assert response.json() == {
        "error": {
            "code": "validation_error",
            "message": "Request validation failed.",
            "details": [{
                "location": ["body", "summary", "facts", 0, "fact_type"],
                "type": "enum",
            }],
        }
    }
    assert "assistant.validation.fact_type category=enum_validation_error error_count=1" in caplog.text
    assert rejected_value not in caplog.text
    assert rejected_value not in response.text


async def test_missing_fact_type_logs_fixed_missing_category(error_client, caplog):
    payload = _synthetic_assistant_payload()
    payload["facts"][0].pop("fact_type")

    with caplog.at_level(logging.WARNING, logger="sanad_ai"):
        response = await error_client.post("/assistant-validation", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["type"] == "missing"
    assert "assistant.validation.fact_type category=missing_field_error error_count=1" in caplog.text


@pytest.mark.parametrize(
    "wrong_type",
    [7, True, None, [], {}],
    ids=["integer", "boolean", "null", "list", "object"],
)
async def test_wrong_fact_type_input_uses_pydantic_enum_classification(error_client, caplog, wrong_type):
    payload = _synthetic_assistant_payload()
    payload["facts"][0]["fact_type"] = wrong_type

    with caplog.at_level(logging.WARNING, logger="sanad_ai"):
        response = await error_client.post("/assistant-validation", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["type"] == "enum"
    assert "assistant.validation.fact_type category=enum_validation_error error_count=1" in caplog.text


def test_known_pydantic_type_error_maps_to_fixed_type_category():
    class StrictFactTypeModel(BaseModel):
        model_config = ConfigDict(strict=True)
        fact_type: str

    with pytest.raises(ValidationError) as caught:
        StrictFactTypeModel.model_validate_json('{"fact_type":7}')

    error_type = caught.value.errors()[0]["type"]
    assert error_type == "string_type"
    assert _fact_type_error_category(error_type) == "type_validation_error"


def test_fact_type_logger_emits_only_fixed_categories_and_safe_counts(caplog):
    unsafe_type = "synthetic_unknown_error_type"
    unsafe_location = "synthetic_unknown_location"
    rejected_value = "synthetic_rejected_input"
    errors = [
        {"type": "enum", "loc": ("body", "summary", "facts", 0, "fact_type"), "input": rejected_value},
        {"type": "missing", "loc": ("body", "summary", "facts", 1, "fact_type")},
        {"type": "string_type", "loc": ("body", "summary", "facts", 2, "fact_type")},
        {
            "type": unsafe_type,
            "loc": ("body", unsafe_location, "facts", 3, "fact_type"),
            "input": rejected_value,
        },
        {"type": "enum", "loc": ("body", unsafe_location, "some_other_field")},
    ]
    validation_error = RequestValidationError(errors=errors)

    with caplog.at_level(logging.WARNING, logger="sanad_ai"):
        _log_fact_type_validation_errors(validation_error)

    assert set(caplog.messages) == {
        "assistant.validation.fact_type category=enum_validation_error error_count=1",
        "assistant.validation.fact_type category=missing_field_error error_count=1",
        "assistant.validation.fact_type category=type_validation_error error_count=1",
        "assistant.validation.fact_type category=other_validation_error error_count=1",
    }
    for unsafe in (unsafe_type, unsafe_location, rejected_value):
        assert unsafe not in caplog.text


def test_fact_type_diagnostic_logging_failure_is_suppressed(monkeypatch):
    def fail_warning(*args, **kwargs):
        raise RuntimeError("synthetic logging failure")

    monkeypatch.setattr("app.core.errors.logger.warning", fail_warning)
    validation_error = RequestValidationError(errors=[
        {"type": "enum", "loc": ("body", "summary", "facts", 0, "fact_type")}
    ])

    _log_fact_type_validation_errors(validation_error)


async def test_unrecognized_type_maps_to_other_category_without_logging_untrusted_data(error_client, caplog):
    untrusted_type = "synthetic_unrecognized_error_type"
    untrusted_location = "synthetic_untrusted_segment"
    rejected_value = "synthetic_rejected_fact_type"

    with caplog.at_level(logging.WARNING, logger="sanad_ai"):
        response = await error_client.get("/synthetic-fact-type-validation")

    assert response.status_code == 422
    assert "assistant.validation.fact_type category=other_validation_error error_count=1" in caplog.text
    assert untrusted_type not in caplog.text
    assert untrusted_location not in caplog.text
    assert rejected_value not in caplog.text


async def test_fact_type_diagnostic_logging_failure_does_not_change_422_response(error_client, monkeypatch):
    def fail_warning(*args, **kwargs):
        raise RuntimeError("synthetic logging failure detail")

    monkeypatch.setattr("app.core.errors.logger.warning", fail_warning)
    payload = _synthetic_assistant_payload()
    payload["facts"][0]["fact_type"] = "synthetic_invalid_fact_type"

    response = await error_client.post("/assistant-validation", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert response.json()["error"]["details"][0]["type"] == "enum"
    assert "synthetic logging failure detail" not in response.text


def _synthetic_assistant_payload():
    return {
        "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
        "request_type": "summary",
        "language": "ar",
        "context": {"period": "7d", "timezone": "Asia/Aden", "as_of": "2026-11-25"},
        "facts": [{
            "fact_id": "f_1234abcd",
            "fact_type": "reading_count",
            "value": {"kind": "count", "metric": "bp_reading_count", "value": 2},
        }],
    }


async def test_unexpected_exception_returns_generic_safe_response(error_client):
    response = await error_client.get("/unexpected")

    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_error", "message": "An internal error occurred."}
    }
    assert "database password" not in response.text
    assert "do-not-return-this" not in response.text


async def test_service_error_preserves_public_structure_and_status(error_client):
    response = await error_client.get("/service-error")

    assert response.status_code == 409
    assert response.json() == {
        "error": {"code": "conflict", "message": "The request cannot be completed."}
    }


def test_environment_variables_override_configuration_defaults(monkeypatch):
    monkeypatch.setenv("APP_NAME", "Configured Service")
    monkeypatch.setenv("APP_VERSION", "0.2.0")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("PORT", "8123")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    from app.core.config import Settings

    settings = Settings(_env_file=None)

    assert settings.app_name == "Configured Service"
    assert settings.app_version == "0.2.0"
    assert settings.app_env == "test"
    assert settings.debug is True
    assert settings.host == "0.0.0.0"
    assert settings.port == 8123
    assert settings.log_level == "DEBUG"


def test_logging_preserves_existing_root_and_service_handlers(monkeypatch):
    root = logging.getLogger()
    original_root_handlers = root.handlers[:]
    original_root_level = root.level
    service_logger = logging.Logger("sanad_ai_test")
    existing_handler = logging.NullHandler()
    service_logger.addHandler(existing_handler)
    monkeypatch.setattr(logging, "getLogger", lambda name=None: service_logger)

    configure_logging("WARNING")

    assert root.handlers == original_root_handlers
    assert root.level == original_root_level
    assert service_logger.handlers == [existing_handler]
    assert service_logger.level == logging.WARNING
