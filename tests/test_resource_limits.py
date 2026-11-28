import json
import tracemalloc

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from app.core.errors import install_error_handlers
from app.middleware.resource_limits import (
    MAX_READINGS_PER_ARRAY,
    MAX_REQUEST_BODY_BYTES,
    MAX_TOTAL_READINGS,
    AnalyticsRequestResourceProtectionMiddleware,
    _count_limit_violation,
    _recognized_array_counts,
)

pytestmark = pytest.mark.anyio

ARRAY_PATHS = (
    ("current_readings", "blood_pressure_readings"),
    ("current_readings", "blood_glucose_readings"),
    ("comparison_readings", "blood_pressure_readings"),
    ("comparison_readings", "blood_glucose_readings"),
)


def make_payload(array_path: tuple[str, str] | None = None, count: int = 0) -> dict:
    payload = {
        "current_readings": {
            "blood_pressure_readings": [],
            "blood_glucose_readings": [],
        }
    }
    if array_path is not None:
        parent_name, field_name = array_path
        payload.setdefault(parent_name, {})[field_name] = [None] * count
    return payload


@pytest.fixture
async def protected_client():
    application = FastAPI()
    install_error_handlers(application)
    application.add_middleware(AnalyticsRequestResourceProtectionMiddleware)
    received_bodies: list[bytes] = []

    @application.post("/api/v1/analytics")
    async def analytics_stub(request: Request):
        body = await request.body()
        received_bodies.append(body)
        return {"body_length": len(body), "content_length": request.headers.get("content-length")}

    @application.post("/unrelated")
    async def unrelated(request: Request):
        return {"body": (await request.body()).decode("utf-8")}

    async with AsyncClient(
        transport=ASGITransport(app=application, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        yield client, received_bodies


async def test_body_below_limit_is_accepted_and_preserved(protected_client):
    client, received_bodies = protected_client
    body = b"x" * (MAX_REQUEST_BODY_BYTES - 1)

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 200
    assert response.json()["body_length"] == len(body)
    assert received_bodies == [body]


async def test_body_exactly_at_limit_is_accepted_and_preserved(protected_client):
    client, received_bodies = protected_client
    body = b"x" * MAX_REQUEST_BODY_BYTES

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 200
    assert response.json()["body_length"] == MAX_REQUEST_BODY_BYTES
    assert received_bodies == [body]


async def test_body_above_limit_returns_safe_413(protected_client):
    client, _ = protected_client
    secret = b"credential=must-not-be-returned"
    body = secret + b"x" * (MAX_REQUEST_BODY_BYTES + 1 - len(secret))

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 413
    assert response.json() == {
        "error": {
            "code": "request_too_large",
            "message": "The request could not be processed.",
            "details": [],
        }
    }
    assert secret.decode() not in response.text


async def test_stream_without_content_length_is_still_protected(protected_client):
    client, received_bodies = protected_client
    body = b'{"current_readings":{"blood_pressure_readings":[]}}'

    async def stream_body():
        yield body[:10]
        yield body[10:]

    response = await client.post("/api/v1/analytics", content=stream_body())

    assert response.status_code == 200
    assert response.json()["content_length"] is None
    assert received_bodies == [body]


async def test_chunked_stream_exceeding_limit_returns_safe_413(protected_client):
    client, _ = protected_client
    secret = b"token=stream-secret"

    async def stream_body():
        yield secret
        chunk = b"x" * (1024 * 1024)
        for _ in range(8):
            yield chunk

    response = await client.post("/api/v1/analytics", content=stream_body())

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.json()["error"]["details"] == []
    assert secret.decode() not in response.text


@pytest.mark.parametrize("array_path", ARRAY_PATHS)
async def test_each_array_accepts_its_limit(protected_client, array_path):
    client, _ = protected_client
    body = json.dumps(make_payload(array_path, MAX_READINGS_PER_ARRAY), separators=(",", ":"))

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 200


@pytest.mark.parametrize("array_path", ARRAY_PATHS)
async def test_each_array_rejects_one_over_its_limit(protected_client, array_path):
    client, _ = protected_client
    body = json.dumps(make_payload(array_path, MAX_READINGS_PER_ARRAY + 1), separators=(",", ":"))

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 422
    assert response.json() == {
        "error": {
            "code": "analysis_limit_exceeded",
            "message": "The request could not be processed.",
            "details": [],
        }
    }


async def test_total_limit_accepts_40000_records(protected_client):
    client, _ = protected_client
    payload = make_payload()
    for parent_name, field_name in ARRAY_PATHS:
        payload.setdefault(parent_name, {})[field_name] = [None] * MAX_READINGS_PER_ARRAY
    body = json.dumps(payload, separators=(",", ":"))

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 200
    assert sum(
        len(payload[parent].get(field, []))
        for parent, field in ARRAY_PATHS
    ) == MAX_TOTAL_READINGS


def test_total_limit_is_checked_independently_of_array_limit():
    counts = (
        MAX_READINGS_PER_ARRAY + 1,
        MAX_READINGS_PER_ARRAY,
        MAX_READINGS_PER_ARRAY,
        MAX_READINGS_PER_ARRAY,
    )

    assert sum(counts) == MAX_TOTAL_READINGS + 1
    assert _count_limit_violation(counts) == "total"


async def test_empty_arrays_and_omitted_comparison_are_accepted(protected_client):
    client, _ = protected_client

    response = await client.post(
        "/api/v1/analytics",
        json={"current_readings": {"blood_pressure_readings": [], "blood_glucose_readings": []}},
    )

    assert response.status_code == 200


async def test_malformed_json_is_passed_downstream_not_counted_as_a_limit(protected_client):
    client, received_bodies = protected_client
    malformed = b'{"current_readings":['

    response = await client.post("/api/v1/analytics", content=malformed)

    assert response.status_code == 200
    assert response.json()["body_length"] == len(malformed)
    assert received_bodies == [malformed]


async def test_malformed_json_with_an_oversized_looking_array_is_not_a_limit_error(protected_client):
    client, received_bodies = protected_client
    readings = b",".join([b"null"] * (MAX_READINGS_PER_ARRAY + 1))
    malformed = b'{"current_readings":{"blood_pressure_readings":[' + readings + b"]}} trailing"

    response = await client.post("/api/v1/analytics", content=malformed)

    assert response.status_code == 200
    assert received_bodies == [malformed]


def test_json_count_scanner_does_not_materialize_unrelated_arrays():
    body = b'{"unrelated":[' + b"{}," * 30_000 + b"{}]}"

    tracemalloc.start()
    try:
        counts = _recognized_array_counts(body)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert counts == (0, 0, 0, 0)
    assert peak_bytes < 1_000_000


async def test_unrelated_route_is_not_subject_to_analytics_limits(protected_client):
    client, _ = protected_client
    secret = "not-inspected-as-an-analytics-array"

    response = await client.post(
        "/unrelated",
        json={"current_readings": {"blood_pressure_readings": [secret]}},
    )

    assert response.status_code == 200
    assert response.json() == {
        "body": json.dumps(
            {"current_readings": {"blood_pressure_readings": [secret]}},
            separators=(",", ":"),
        )
    }


async def test_unrelated_json_fields_are_not_counted_as_measurement_arrays(protected_client):
    client, _ = protected_client
    body = b'{"unrelated":[' + b"null," * 99_999 + b"null]}"

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 200


async def test_escaped_measurement_container_keys_are_still_counted(protected_client):
    client, _ = protected_client
    readings = ",".join("null" for _ in range(MAX_READINGS_PER_ARRAY + 1))
    body = (
        '{"\\u0063urrent_readings":{"blood_pressure_readings":['
        + readings
        + ']}}'
    )

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "analysis_limit_exceeded"


async def test_deep_unrelated_field_cannot_bypass_oversized_reading_array(protected_client):
    client, received_bodies = protected_client
    readings = b",".join([b"null"] * (MAX_READINGS_PER_ARRAY + 1))
    nested = b"[" * 1_200 + b"0" + b"]" * 1_200
    secret = b"private-recursion-test-content"
    body = (
        b'{"current_readings":{"blood_pressure_readings":['
        + readings
        + b']},"unrelated":'
        + nested
        + b',"secret":"'
        + secret
        + b'"}'
    )

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 422
    assert response.json() == {
        "error": {
            "code": "validation_error",
            "message": "The request could not be processed.",
            "details": [],
        }
    }
    assert received_bodies == []
    assert secret.decode() not in response.text
    assert "blood_pressure_readings" not in response.text


async def test_deep_request_without_oversized_array_returns_safe_validation_error(protected_client):
    client, received_bodies = protected_client
    nested = b"[" * 1_200 + b"0" + b"]" * 1_200
    secret = b"private-deep-field"
    body = b'{"unrelated":' + nested + b',"secret":"' + secret + b'"}'

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 422
    assert response.json() == {
        "error": {
            "code": "validation_error",
            "message": "The request could not be processed.",
            "details": [],
        }
    }
    assert received_bodies == []
    assert secret.decode() not in response.text


async def test_duplicate_recognized_array_key_uses_last_value(protected_client):
    client, received_bodies = protected_client
    oversized = b",".join([b"null"] * (MAX_READINGS_PER_ARRAY + 1))
    body = (
        b'{"current_readings":{"blood_pressure_readings":['
        + oversized
        + b'],"blood_pressure_readings":[null]}}'
    )

    response = await client.post("/api/v1/analytics", content=body)

    assert response.status_code == 200
    assert received_bodies == [body]
