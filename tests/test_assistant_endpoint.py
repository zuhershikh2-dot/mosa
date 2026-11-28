from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from app.assistant.schemas import AssistantResponse, AssistantStatus
from app.core.config import Settings
from app.main import create_app
from app.providers.base import ProviderError, ProviderErrorCategory, ProviderRequest, ProviderResult

pytestmark = pytest.mark.anyio
SERVICE_API_KEY = "synthetic-test-service-key"
REQUEST_ID = "b645fbe5-093d-4aab-ae4b-d680035f12ac"


def summary_payload(**extra):
    return {
        "request_id": REQUEST_ID,
        "request_type": "summary",
        "language": "ar",
        "context": {"period": "7d", "timezone": "Asia/Riyadh", "as_of": "2026-11-25"},
        "facts": [{
            "fact_id": "f_1234abcd",
            "fact_type": "reading_count",
            "value": {"kind": "count", "metric": "bp_reading_count", "value": 4},
        }],
        **extra,
    }


class FakeProvider:
    def __init__(self, *, error=None):
        self.calls = []
        self.error = error

    async def generate(self, request: ProviderRequest) -> ProviderResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return ProviderResult(
            content={
                "explanation": "تتضمن الفترة أربعة قياسات.",
                "referenced_fact_ids": ["f_1234abcd"],
            },
            provider="fake",
            model="test-model",
        )


@asynccontextmanager
async def enabled_client(provider):
    application = create_app(
        settings=Settings(
            _env_file=None,
            ai_enabled=True,
            ai_provider="fake",
            service_api_key=SERVICE_API_KEY,
        ),
        provider_factories={"fake": lambda settings: provider},
    )
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application, raise_app_exceptions=False),
            base_url="http://testserver",
            headers={"X-Service-API-Key": SERVICE_API_KEY},
        ) as client:
            yield application, client


async def test_valid_authenticated_request_returns_validated_assistant_response(caplog):
    provider = FakeProvider()
    async with enabled_client(provider) as (application, client):
        response = await client.post("/api/v1/assistant", json=summary_payload())

    assert response.status_code == 200
    result = AssistantResponse.model_validate_json(response.text)
    assert result.status is AssistantStatus.COMPLETED
    assert result.explanation == "تتضمن الفترة أربعة قياسات."
    assert result.referenced_fact_ids == ["f_1234abcd"]
    assert len(provider.calls) == 1
    assert "synthetic-test-service-key" not in caplog.text
    assert "f_1234abcd" not in caplog.text
    assert "Asia/Riyadh" not in caplog.text
    assert result.explanation not in caplog.text
    assert application.state.text_generation_provider is None


async def test_endpoint_reuses_one_lifecycle_managed_provider_for_multiple_requests():
    provider = FakeProvider()
    constructor_calls = []

    def construct(settings):
        constructor_calls.append(settings.ai_provider)
        return provider

    application = create_app(
        settings=Settings(
            _env_file=None,
            ai_enabled=True,
            ai_provider="fake",
            service_api_key=SERVICE_API_KEY,
        ),
        provider_factories={"fake": construct},
    )
    async with application.router.lifespan_context(application):
        managed_provider = application.state.text_generation_provider
        service = application.state.assistant_service
        async with AsyncClient(
            transport=ASGITransport(app=application, raise_app_exceptions=False),
            base_url="http://testserver",
            headers={"X-Service-API-Key": SERVICE_API_KEY},
        ) as client:
            first = await client.post("/api/v1/assistant", json=summary_payload())
            second = await client.post("/api/v1/assistant", json=summary_payload())

        assert first.status_code == second.status_code == 200
        assert application.state.text_generation_provider is managed_provider is provider
        assert application.state.assistant_service is service
        assert service._provider is provider
        assert constructor_calls == ["fake"]
        assert len(provider.calls) == 2


async def test_missing_and_invalid_api_keys_are_rejected_before_assistant_validation(client):
    client.headers.pop("X-Service-API-Key")
    missing = await client.post("/api/v1/assistant", content=b"not-json")
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "service_authentication_failed"

    client.headers["X-Service-API-Key"] = "synthetic-wrong-service-key"
    invalid = await client.post("/api/v1/assistant", json=summary_payload())
    assert invalid.status_code == 401
    assert invalid.json()["error"]["message"] == "Authentication failed."
    assert SERVICE_API_KEY not in invalid.text
    assert "synthetic-wrong-service-key" not in invalid.text


async def test_missing_server_api_key_fails_closed_before_assistant_processing():
    application = create_app(settings=Settings(_env_file=None, ai_enabled=False))
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application, raise_app_exceptions=False),
            base_url="http://testserver",
            headers={"X-Service-API-Key": "synthetic-supplied-key"},
        ) as client:
            response = await client.post("/api/v1/assistant", content=b"not-json")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_authentication_unavailable"
    assert "synthetic-supplied-key" not in response.text


async def test_disabled_assistant_returns_safe_structured_error(client):
    response = await client.post("/api/v1/assistant", json=summary_payload())

    assert response.status_code == 200
    result = AssistantResponse.model_validate_json(response.text)
    assert result.status is AssistantStatus.ERROR
    assert result.error_category == "disabled"
    assert result.facts == []


async def test_unavailable_provider_returns_safe_structured_error():
    from app.assistant.service import AssistantService

    application = create_app(
        settings=Settings(_env_file=None, ai_enabled=False, service_api_key=SERVICE_API_KEY)
    )
    async with application.router.lifespan_context(application):
        application.state.assistant_service = AssistantService(None, enabled=True)
        async with AsyncClient(
            transport=ASGITransport(app=application, raise_app_exceptions=False),
            base_url="http://testserver",
            headers={"X-Service-API-Key": SERVICE_API_KEY},
        ) as client:
            response = await client.post("/api/v1/assistant", json=summary_payload())

    assert response.status_code == 200
    result = AssistantResponse.model_validate_json(response.text)
    assert result.status is AssistantStatus.ERROR
    assert result.error_category == "unavailable"
    assert result.facts == []


async def test_direct_query_with_validated_facts_uses_provider():
    provider = FakeProvider()
    payload = summary_payload(request_type="conversation", intent="direct_query", scope="overall", question="ما عدد القراءات؟")
    async with enabled_client(provider) as (_, client):
        response = await client.post("/api/v1/assistant", json=payload)

    assert response.status_code == 200, response.text
    result = AssistantResponse.model_validate_json(response.text)
    assert result.status is AssistantStatus.COMPLETED
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    ("fact_type", "scope", "value"),
    [
        (
            "medication_schedule", "medication_schedule",
            {"kind":"medication_schedule","medication_name":"دواء تجريبي","status":"ACTIVE","frequency_type":"daily","frequency_interval":None,"scheduled_times":["08:00"],"scheduled_days":[],"timezone":"Asia/Aden","medication_start_date":"2026-01-01","medication_end_date":None,"effective_start_date":"2026-01-01","effective_end_date":None},
        ),
        (
            "dose_occurrence", "dose_adherence",
            {"kind":"dose_occurrence","medication_name":"دواء تجريبي","scheduled_at":"2026-11-25T08:00:00Z","timezone":"Asia/Aden","status":"SCHEDULED","actual_intake_at":None,"taken_recorded_at":None,"skipped_at":None,"missed_at":None},
        ),
        (
            "medication_reminder", "medication_reminders",
            {"kind":"medication_reminder","reminder_type":"DOSE_DUE","reminder_status":"SENT","scheduled_for":"2026-11-25T08:00:00Z","sent_at":"2026-11-25T08:00:01Z","related_occurrence_status":"DUE"},
        ),
    ],
)
async def test_direct_medication_fact_reaches_provider_through_authenticated_endpoint(fact_type, scope, value):
    provider = FakeProvider()
    payload = summary_payload(
        request_type="conversation", intent="direct_query", scope=scope,
        question="ما المعلومات المتاحة؟",
        facts=[{"fact_id":"f_1234abcd","fact_type":fact_type,"value":value}],
    )
    async with enabled_client(provider) as (_, client):
        response = await client.post("/api/v1/assistant", json=payload)

    assert response.status_code == 200, response.text
    result = AssistantResponse.model_validate_json(response.text)
    assert result.status is AssistantStatus.COMPLETED
    assert len(provider.calls) == 1
    assert '"fact_type":"' + fact_type + '"' in provider.calls[0].task_input


async def test_invalid_schema_rejects_free_text_question_safely(client):
    payload = summary_payload(question="synthetic private question")
    response = await client.post("/api/v1/assistant", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert "synthetic private question" not in response.text


async def test_provider_errors_are_mapped_without_exposing_exception_details(caplog):
    provider = FakeProvider(error=ProviderError(ProviderErrorCategory.UNAVAILABLE))
    async with enabled_client(provider) as (_, client):
        response = await client.post("/api/v1/assistant", json=summary_payload())

    assert response.status_code == 200
    result = AssistantResponse.model_validate_json(response.text)
    assert result.status is AssistantStatus.ERROR
    assert result.error_category == "unavailable"
    assert "provider_unavailable" not in response.text
    assert "synthetic-test-service-key" not in caplog.text


async def test_unexpected_provider_error_is_safe_and_not_logged(caplog):
    provider = FakeProvider(error=RuntimeError("synthetic sensitive provider detail"))
    async with enabled_client(provider) as (_, client):
        response = await client.post("/api/v1/assistant", json=summary_payload())

    assert response.status_code == 200
    assert response.json()["error_category"] == "unavailable"
    assert "synthetic sensitive provider detail" not in response.text
    assert "synthetic sensitive provider detail" not in caplog.text
