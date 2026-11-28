import json

import pytest
from httpx import ASGITransport, AsyncClient

from app.analytics.service import (
    AnalyticsComputationTimeout,
    calculate_analytics,
    calculate_analytics_with_timeout,
)
from app.core.config import Settings
from app.main import create_app
from app.schemas.analytics_request import AnalyticsRequestInput
from app.schemas.analytics_response import AnalyticsResponseOutput

pytestmark = pytest.mark.anyio
SERVICE_API_KEY = "synthetic-test-service-key"


def _reading(at: str, systolic: int, diastolic: int, glucose: str):
    return {
        "blood_pressure_readings": [{
            "measured_at": at, "systolic": systolic, "diastolic": diastolic,
            "pulse": None, "unit": "mmHg",
        }],
        "blood_glucose_readings": [{
            "measured_at": at, "value": glucose, "unit": "mmol/L",
            "context": "unspecified",
        }],
    }


def request_payload(*, comparison=False, current_pressure=True, current_glucose=True,
                    comparison_data=True):
    period = {
        "period": "custom", "timezone": "UTC",
        "start_date": "2026-11-20", "end_date": "2026-11-22",
        "current_window": {
            "start_utc": "2026-11-20T00:00:00Z",
            "end_utc": "2026-11-23T00:00:00Z",
        },
    }
    payload = {
        "contract_version": "1",
        "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
        "as_of": "2026-11-23T00:00:00Z",
        "analysis_period": period,
        "current_readings": {
            "blood_pressure_readings": (
                [_reading("2026-11-20T12:00:00Z", 130, 90, "5.0")["blood_pressure_readings"][0],
                 _reading("2026-11-21T12:00:00Z", 132, 92, "5.2")["blood_pressure_readings"][0]]
                if current_pressure else []
            ),
            "blood_glucose_readings": (
                [_reading("2026-11-20T12:00:00Z", 130, 90, "5.0")["blood_glucose_readings"][0],
                 _reading("2026-11-21T12:00:00Z", 132, 92, "5.2")["blood_glucose_readings"][0]]
                if current_glucose else []
            ),
        },
    }
    if comparison:
        period["comparison_window"] = {
            "start_utc": "2026-11-17T00:00:00Z",
            "end_utc": "2026-11-20T00:00:00Z",
        }
        payload["comparison_readings"] = {
            "blood_pressure_readings": (
                [_reading("2026-11-17T12:00:00Z", 120, 80, "4.0")["blood_pressure_readings"][0],
                 _reading("2026-11-18T12:00:00Z", 122, 82, "4.2")["blood_pressure_readings"][0]]
                if comparison_data else []
            ),
            "blood_glucose_readings": (
                [_reading("2026-11-17T12:00:00Z", 120, 80, "4.0")["blood_glucose_readings"][0],
                 _reading("2026-11-18T12:00:00Z", 122, 82, "4.2")["blood_glucose_readings"][0]]
                if comparison_data else []
            ),
        }
    return payload


@pytest.fixture
async def analytics_client():
    application = create_app(
        settings=Settings(_env_file=None, ai_enabled=False, service_api_key=SERVICE_API_KEY)
    )
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application, raise_app_exceptions=False),
            base_url="http://testserver",
            headers={"X-Service-API-Key": SERVICE_API_KEY},
        ) as client:
            yield client


async def test_valid_request_returns_typed_response_and_preserves_contract_metadata(analytics_client):
    payload = request_payload(comparison=True)
    response = await analytics_client.post("/api/v1/analytics", json=payload)

    assert response.status_code == 200
    result = AnalyticsResponseOutput.model_validate_json(response.text)
    assert result.contract_version == "1"
    assert result.algorithm_version == "1.0.0"
    assert str(result.request_id) == payload["request_id"]
    assert result.analysis.current_window.start_utc.isoformat() == "2026-11-20T00:00:00+00:00"
    assert result.analysis.current_window.end_utc.isoformat() == "2026-11-23T00:00:00+00:00"
    assert result.analysis.comparison_window.start_utc.isoformat() == "2026-11-17T00:00:00+00:00"
    assert result.analysis.comparison_window.end_utc.isoformat() == "2026-11-20T00:00:00+00:00"
    assert result.status == "complete"
    assert result.trends.systolic.status == "complete"


async def test_empty_readings_return_valid_insufficient_response(analytics_client):
    response = await analytics_client.post(
        "/api/v1/analytics",
        json=request_payload(current_pressure=False, current_glucose=False),
    )
    result = AnalyticsResponseOutput.model_validate_json(response.text)

    assert response.status_code == 200
    assert result.status == "insufficient_data"
    assert result.summary.blood_pressure == "insufficient_data"
    assert result.summary.blood_glucose == "insufficient_data"
    assert result.metrics.blood_pressure.reading_count == 0
    assert result.metrics.blood_glucose.reading_count == 0


async def test_empty_measurement_category_produces_partial_overall_status(analytics_client):
    payload = request_payload(current_glucose=False)
    response = await analytics_client.post("/api/v1/analytics", json=payload)
    result = AnalyticsResponseOutput.model_validate_json(response.text)

    assert result.status == "partial"
    assert result.summary.blood_pressure == "complete"
    assert result.summary.blood_glucose == "insufficient_data"


async def test_comparison_insufficiency_keeps_current_analysis_partial_not_failed(analytics_client):
    payload = request_payload(comparison=True, comparison_data=False)
    response = await analytics_client.post("/api/v1/analytics", json=payload)
    result = AnalyticsResponseOutput.model_validate_json(response.text)

    assert response.status_code == 200
    assert result.status == "partial"
    assert result.summary.blood_pressure == "partial"
    assert result.trends.systolic.status == "insufficient_data"
    assert result.metrics.blood_pressure.reading_count == 2


async def test_invalid_request_uses_safe_validation_envelope(analytics_client):
    payload = request_payload()
    payload["current_readings"]["blood_pressure_readings"][0]["systolic"] = "private-value"
    response = await analytics_client.post("/api/v1/analytics", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert response.json()["error"]["message"] == "Request validation failed."
    assert "private-value" not in response.text


async def test_resource_limit_error_keeps_safe_envelope(analytics_client):
    payload = request_payload()
    record = payload["current_readings"]["blood_pressure_readings"][0]
    payload["current_readings"]["blood_pressure_readings"] = [record] * 10_001
    response = await analytics_client.post("/api/v1/analytics", content=json.dumps(payload))

    assert response.status_code == 422
    assert response.json() == {
        "error": {"code": "analysis_limit_exceeded", "message": "The request could not be processed.", "details": []}
    }


async def test_unexpected_failure_is_generic_and_does_not_leak(monkeypatch, analytics_client):
    from app.api.v1.endpoints import analytics as analytics_endpoint

    def fail(request):
        raise RuntimeError("sensitive measurement internal-detail")

    monkeypatch.setattr(analytics_endpoint, "calculate_analytics_with_timeout", fail)
    response = await analytics_client.post("/api/v1/analytics", json=request_payload())

    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_error", "message": "An internal error occurred."}
    }
    assert "sensitive measurement" not in response.text


async def test_timeout_maps_to_safe_504_without_partial_output(monkeypatch, analytics_client):
    from app.api.v1.endpoints import analytics as analytics_endpoint

    def timeout(request):
        raise AnalyticsComputationTimeout

    monkeypatch.setattr(analytics_endpoint, "calculate_analytics_with_timeout", timeout)
    response = await analytics_client.post("/api/v1/analytics", json=request_payload())

    assert response.status_code == 504
    assert response.json() == {
        "error": {"code": "processing_timeout", "message": "The request could not be processed."}
    }
    assert "status" not in response.json()


async def test_health_endpoint_remains_functional(analytics_client):
    analytics_client.headers.pop("X-Service-API-Key")
    response = await analytics_client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


async def test_missing_service_api_key_is_rejected_before_request_validation(analytics_client):
    analytics_client.headers.pop("X-Service-API-Key")
    response = await analytics_client.post("/api/v1/analytics", content=b"not-json")

    assert response.status_code == 401
    assert response.json() == {
        "error": {"code": "service_authentication_failed", "message": "Authentication failed."}
    }
    assert SERVICE_API_KEY not in response.text


async def test_incorrect_service_api_key_is_rejected_without_leaking_either_key(analytics_client, caplog):
    wrong_key = "synthetic-wrong-service-key"
    analytics_client.headers["X-Service-API-Key"] = wrong_key
    response = await analytics_client.post("/api/v1/analytics", json=request_payload())

    assert response.status_code == 401
    assert wrong_key not in response.text
    assert SERVICE_API_KEY not in response.text
    assert wrong_key not in caplog.text
    assert SERVICE_API_KEY not in caplog.text


async def test_missing_server_service_api_key_fails_closed():
    application = create_app(settings=Settings(_env_file=None, ai_enabled=False))
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client:
            response = await client.post("/api/v1/analytics", json=request_payload())

    assert response.status_code == 503
    assert "service_api_key" not in response.text


async def test_other_api_routes_inherit_service_authentication(analytics_client):
    analytics_client.headers.pop("X-Service-API-Key")
    response = await analytics_client.post("/api/v1/assistant/summaries", json={})

    assert response.status_code == 401


def test_application_service_returns_response_model_without_fastapi():
    request = AnalyticsRequestInput.model_validate(request_payload(comparison=True))
    result = calculate_analytics(request)
    assert isinstance(result, AnalyticsResponseOutput)
    assert result.status == "complete"


def test_worker_timeout_terminates_computation_without_partial_result():
    request = AnalyticsRequestInput.model_validate(request_payload())
    with pytest.raises(AnalyticsComputationTimeout):
        calculate_analytics_with_timeout(request, timeout_seconds=0.001)


def test_subprocess_calculation_returns_complete_typed_response():
    request = AnalyticsRequestInput.model_validate(request_payload())
    result = calculate_analytics_with_timeout(request)
    assert isinstance(result, AnalyticsResponseOutput)
    assert result.status == "complete"
