import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.providers.base import ProviderError, ProviderErrorCategory, ProviderRequest
from app.providers.gemini_provider import (
    GeminiProvider,
    _log_sdk_failure,
    _safe_api_version,
    _safe_backend_type,
    _safe_base_url_is_default,
    _safe_provider_error_reason,
)


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.models = FakeModels(response=response, error=error)


def make_settings(*, timeout=1.0, api_key=None):
    values = {
        "_env_file": None,
        "ai_enabled": False,
        "gemini_model": "test-model",
        "ai_timeout_seconds": timeout,
    }
    if api_key is not None:
        values["gemini_api_key"] = api_key
    return Settings(**values)


def response(
    text="generated text",
    *,
    finish_reason="STOP",
    prompt_tokens=None,
    candidate_tokens=None,
    candidates=True,
    prompt_block=None,
):
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish_reason)] if candidates else [],
        prompt_feedback=SimpleNamespace(block_reason=prompt_block),
        usage_metadata=(
            SimpleNamespace(
                prompt_token_count=prompt_tokens,
                candidates_token_count=candidate_tokens,
            )
            if prompt_tokens is not None or candidate_tokens is not None
            else None
        ),
    )


def request(*, output_schema=None):
    return ProviderRequest(
        system_instruction="Follow the provided task only.",
        task_input="A minimized synthetic indicator set.",
        output_schema=output_schema,
        output_token_limit=128,
    )


@pytest.mark.anyio
async def test_successful_text_generation_uses_async_sdk_shape_and_normalizes_result():
    client = FakeClient(response=response(prompt_tokens=17, candidate_tokens=9))
    provider = GeminiProvider(make_settings(), client=client)

    result = await provider.generate(request())

    assert result.content == "generated text"
    assert result.provider == "gemini"
    assert result.model == "test-model"
    assert result.usage.input_tokens == 17
    assert result.usage.output_tokens == 9
    assert result.operational.finish_reason == "complete"
    assert client.models.calls[0]["contents"] == "A minimized synthetic indicator set."
    assert client.models.calls[0]["config"]["system_instruction"] == "Follow the provided task only."
    assert client.models.calls[0]["config"]["max_output_tokens"] == 128


@pytest.mark.anyio
async def test_successful_structured_generation_passes_schema_and_validates_content():
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string", "minLength": 1}},
        "required": ["summary"],
        "additionalProperties": False,
    }
    client = FakeClient(response=response('{"summary":"synthetic summary"}'))
    provider = GeminiProvider(make_settings(), client=client)

    result = await provider.generate(request(output_schema=schema))

    assert result.content == {"summary": "synthetic summary"}
    assert client.models.calls[0]["config"]["response_mime_type"] == "application/json"
    assert client.models.calls[0]["config"]["response_json_schema"] == schema


@pytest.mark.anyio
async def test_token_usage_can_be_absent():
    provider = GeminiProvider(make_settings(), client=FakeClient(response=response()))

    result = await provider.generate(request())

    assert result.usage is None


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("STOP", "complete"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "blocked"),
        ("OTHER", "unknown"),
    ],
)
@pytest.mark.anyio
async def test_finish_reason_is_normalized(reason, expected):
    provider = GeminiProvider(
        make_settings(),
        client=FakeClient(response=response(finish_reason=reason)),
    )

    assert (await provider.generate(request())).operational.finish_reason == expected


@pytest.mark.anyio
async def test_prompt_block_without_candidate_maps_to_blocked():
    provider = GeminiProvider(
        make_settings(),
        client=FakeClient(response=response(candidates=False, prompt_block="SAFETY")),
    )

    result = await provider.generate(request())

    assert result.operational.finish_reason == "blocked"


@pytest.mark.anyio
async def test_api_key_is_not_exposed_in_adapter_repr_or_logs(caplog):
    secret = "synthetic-test-key-do-not-leak"
    client = FakeClient(response=response())
    provider = GeminiProvider(make_settings(api_key=secret), client=client)

    with caplog.at_level(logging.DEBUG):
        await provider.generate(request())

    assert secret not in repr(provider)
    assert secret not in caplog.text
    assert "synthetic indicator" not in caplog.text


class ClientError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__("sensitive provider detail with credential")


class ServerError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__("raw server response must not escape")


def sdk_metadata_client(*, vertexai=False, api_version="v1beta", base_url="https://generativelanguage.googleapis.com/"):
    api_client = SimpleNamespace(
        vertexai=vertexai,
        _http_options=SimpleNamespace(api_version=api_version, base_url=base_url),
    )
    return SimpleNamespace(_api_client=api_client)


@pytest.mark.parametrize(
    ("vertexai", "expected"),
    [(False, "gemini_developer_api"), (True, "vertex_ai"), (None, "unknown")],
)
def test_safe_backend_classification(vertexai, expected):
    client = sdk_metadata_client(vertexai=vertexai)
    assert _safe_backend_type(client) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [("v1", "v1"), ("v1beta", "v1beta"), ("v1beta1", "v1beta1"), ("private-version", "unknown"), (None, "unknown")],
)
def test_safe_api_version_allowlist(version, expected):
    assert _safe_api_version(sdk_metadata_client(api_version=version)) == expected


def test_safe_default_and_custom_base_url_detection_never_returns_url():
    default_url = "https://generativelanguage.googleapis.com/"
    private_custom_url = "https://user:private-token@proxy.invalid/private-path"

    assert _safe_base_url_is_default(sdk_metadata_client(base_url=default_url)) is True
    custom_result = _safe_base_url_is_default(sdk_metadata_client(base_url=private_custom_url))
    assert custom_result is False
    assert private_custom_url not in repr(custom_result)
    assert _safe_base_url_is_default(sdk_metadata_client(vertexai=None)) == "unknown"
    assert _safe_base_url_is_default(None) == "unknown"


@pytest.mark.parametrize(
    ("status", "expected"),
    [("NOT_FOUND", "not_found"), ("INVALID_ARGUMENT", "invalid_argument"), ("private-reason", "unknown"), (None, "unknown")],
)
def test_safe_provider_error_reason_allowlist(status, expected):
    error = SimpleNamespace(status=status)
    assert _safe_provider_error_reason(error) == expected


def test_sdk_failure_log_contains_only_allowlisted_metadata(caplog, monkeypatch):
    private_custom_url = "https://user:private-token@proxy.invalid/private-path"
    raw_message = "raw exception text containing private-token"
    raw_details = "raw response body with health data"
    error = ClientError(404)
    error.status = "NOT_FOUND"
    error.details = {"message": raw_details, "reason": "arbitrary-untrusted-reason"}
    error.args = (raw_message,)
    logger = logging.getLogger("sanad_ai")
    monkeypatch.setattr(logger, "propagate", True)
    client = sdk_metadata_client(vertexai=False, api_version="v1beta", base_url=private_custom_url)

    with caplog.at_level(logging.WARNING, logger="sanad_ai"):
        _log_sdk_failure(client, error, 404)

    record = next(record for record in caplog.records if "gemini.sdk_failure" in record.getMessage())
    message = record.getMessage()
    assert '"backend_type":"gemini_developer_api"' in message
    assert '"api_version":"v1beta"' in message
    assert '"base_url_is_default":false' in message
    assert '"provider_http_status":404' in message
    assert '"provider_error_reason":"not_found"' in message
    assert private_custom_url not in message
    assert "private-token" not in message
    assert raw_message not in message
    assert raw_details not in message
    assert "arbitrary-untrusted-reason" not in message


@pytest.mark.parametrize(
    ("error", "category", "retryable"),
    [
        (ClientError(401), ProviderErrorCategory.CONFIGURATION, False),
        (ClientError(403), ProviderErrorCategory.CONFIGURATION, False),
        (ClientError(404), ProviderErrorCategory.UNKNOWN, False),
        (ClientError(408), ProviderErrorCategory.TIMEOUT, True),
        (ClientError(429), ProviderErrorCategory.RATE_LIMITED, True),
        (ServerError(500), ProviderErrorCategory.UNAVAILABLE, True),
        (ServerError(502), ProviderErrorCategory.UNAVAILABLE, True),
        (ServerError(503), ProviderErrorCategory.UNAVAILABLE, True),
        (ServerError(504), ProviderErrorCategory.TIMEOUT, True),
        (ServerError(501), ProviderErrorCategory.UNKNOWN, False),
    ],
)
@pytest.mark.anyio
async def test_sdk_errors_are_normalized_without_raw_exception_text(error, category, retryable):
    provider = GeminiProvider(make_settings(), client=FakeClient(error=error))

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request())

    assert raised.value.category is category
    assert raised.value.retryable is retryable
    assert raised.value.http_status == error.code
    assert str(raised.value) == raised.value.code
    assert "sensitive provider detail" not in str(raised.value)
    assert "raw server response" not in str(raised.value)


@pytest.mark.anyio
async def test_transport_subclass_is_classified_by_exception_hierarchy():
    class ConnectError(Exception):
        pass

    class TemporaryConnectionFailure(ConnectError):
        pass

    provider = GeminiProvider(
        make_settings(),
        client=FakeClient(error=TemporaryConnectionFailure("sensitive connection detail")),
    )

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request())

    assert raised.value.category is ProviderErrorCategory.UNAVAILABLE
    assert raised.value.retryable is True
    assert "sensitive connection detail" not in str(raised.value)


@pytest.mark.anyio
async def test_timeout_maps_to_retryable_timeout_error():
    class SlowModels(FakeModels):
        async def generate_content(self, **kwargs):
            await asyncio.sleep(1)

    provider = GeminiProvider(make_settings(timeout=0.01), client=SimpleNamespace(models=SlowModels()))

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request())

    assert raised.value.category is ProviderErrorCategory.TIMEOUT
    assert raised.value.retryable is True


@pytest.mark.parametrize("text", [None, "", "   "])
@pytest.mark.anyio
async def test_empty_or_missing_text_is_invalid_response(text):
    provider = GeminiProvider(make_settings(), client=FakeClient(response=response(text)))

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request())

    assert raised.value.category is ProviderErrorCategory.INVALID_RESPONSE


@pytest.mark.parametrize(
    "text",
    ["not-json", "[]", '{"summary": 42}', '{"summary":"ok","extra":"bad"}', '{"summary":NaN}'],
)
@pytest.mark.anyio
async def test_invalid_structured_output_is_rejected(text):
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    }
    provider = GeminiProvider(make_settings(), client=FakeClient(response=response(text)))

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request(output_schema=schema))

    assert raised.value.category is ProviderErrorCategory.INVALID_RESPONSE


@pytest.mark.parametrize(
    ("number", "valid"),
    [(12, True), (12.0, True), (12.5, False), (True, False), (False, False)],
)
@pytest.mark.anyio
async def test_json_schema_integer_semantics(number, valid):
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
    }
    client = FakeClient(response=response('{"count":' + json.dumps(number) + '}'))
    provider = GeminiProvider(make_settings(), client=client)

    if valid:
        result = await provider.generate(request(output_schema=schema))
        assert result.content == {"count": number}
        assert type(result.content["count"]) is type(number)
    else:
        with pytest.raises(ProviderError) as raised:
            await provider.generate(request(output_schema=schema))
        assert raised.value.category is ProviderErrorCategory.INVALID_RESPONSE


@pytest.mark.anyio
async def test_non_finite_overflow_number_is_rejected_even_without_numeric_schema():
    schema = {"type": "object", "properties": {}}
    provider = GeminiProvider(
        make_settings(),
        client=FakeClient(response=response('{"value":1e999}')),
    )

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request(output_schema=schema))

    assert raised.value.category is ProviderErrorCategory.INVALID_RESPONSE
    assert "1e999" not in str(raised.value)


@pytest.mark.anyio
async def test_unsupported_schema_capability_is_rejected_without_calling_provider():
    client = FakeClient(response=response('{"summary":"ok"}'))
    provider = GeminiProvider(make_settings(), client=client)

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request(output_schema={"$ref": "#/defs/summary"}))

    assert raised.value.category is ProviderErrorCategory.UNSUPPORTED_CAPABILITY
    assert client.models.calls == []


@pytest.mark.anyio
async def test_malformed_schema_type_is_unsupported_without_calling_provider():
    client = FakeClient(response=response('{"summary":"ok"}'))
    provider = GeminiProvider(make_settings(), client=client)

    with pytest.raises(ProviderError) as raised:
        await provider.generate(request(output_schema={"type": ["object", "null"]}))

    assert raised.value.category is ProviderErrorCategory.UNSUPPORTED_CAPABILITY
    assert client.models.calls == []


@pytest.mark.anyio
async def test_sdk_schema_capability_error_is_normalized():
    client = FakeClient(error=ValueError("unsupported schema details"))
    provider = GeminiProvider(make_settings(), client=client)

    with pytest.raises(ProviderError) as raised:
        await provider.generate(
            request(output_schema={"type": "object", "properties": {}})
        )

    assert raised.value.category is ProviderErrorCategory.UNSUPPORTED_CAPABILITY
    assert "unsupported schema details" not in str(raised.value)


@pytest.mark.anyio
async def test_cancellation_propagates_to_inflight_sdk_coroutine():
    cancelled = asyncio.Event()

    class WaitingModels(FakeModels):
        async def generate_content(self, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    provider = GeminiProvider(make_settings(timeout=5), client=SimpleNamespace(models=WaitingModels()))
    task = asyncio.create_task(provider.generate(request()))
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled.is_set()

