import pytest
from pydantic import ValidationError

from app.providers.base import (
    OperationalMetadata,
    ProviderError,
    ProviderErrorCategory,
    ProviderRequest,
    ProviderResult,
    TextGenerationProvider,
    TokenUsage,
)


def test_provider_request_accepts_minimal_required_values():
    request = ProviderRequest(
        system_instruction="Respond using only the supplied facts.",
        task_input="Summarize the supplied indicators.",
    )

    assert request.output_schema is None
    assert request.output_token_limit is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("system_instruction", ""),
        ("system_instruction", "   "),
        ("task_input", ""),
        ("task_input", "   "),
        ("unknown", "value"),
        ("api_key", "secret"),
    ],
)
def test_provider_request_rejects_empty_or_unapproved_values(field, value):
    payload = {
        "system_instruction": "Instruction",
        "task_input": "Task",
        field: value,
    }

    with pytest.raises(ValidationError):
        ProviderRequest.model_validate(payload)


def test_provider_request_accepts_optional_structured_output_schema():
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    }

    request = ProviderRequest(
        system_instruction="Instruction",
        task_input="Task",
        output_schema=schema,
    )

    assert request.output_schema == schema


@pytest.mark.parametrize("limit", [0, -1, 32_769, True, "128"])
def test_provider_request_rejects_invalid_output_token_limit(limit):
    with pytest.raises(ValidationError):
        ProviderRequest(
            system_instruction="Instruction",
            task_input="Task",
            output_token_limit=limit,
        )


def test_provider_result_accepts_structured_content_and_optional_usage():
    result = ProviderResult(
        content={"summary": "ملخص"},
        provider="gemini",
        model="model-name",
        usage=TokenUsage(input_tokens=12, output_tokens=None),
        operational=OperationalMetadata(latency_ms=250, finish_reason="complete"),
    )

    assert result.content == {"summary": "ملخص"}
    assert result.usage.input_tokens == 12
    assert result.usage.output_tokens is None
    assert result.operational.latency_ms == 250


def test_provider_result_allows_usage_metadata_to_be_absent():
    result = ProviderResult(content="Generated text", provider="gemini", model="model-name")

    assert result.usage is None
    assert result.operational is None


@pytest.mark.parametrize(
    "payload",
    [
        {"content": " ", "provider": "gemini", "model": "model"},
        {"content": "text", "provider": "", "model": "model"},
        {"content": "text", "provider": "gemini", "model": " "},
        {"content": "text", "provider": "gemini", "model": "model", "api_key": "secret"},
        {
            "content": "text",
            "provider": "gemini",
            "model": "model",
            "operational": {"raw_response": "sensitive"},
        },
        {
            "content": "text",
            "provider": "gemini",
            "model": "model",
            "usage": {"input_tokens": -1},
        },
    ],
)
def test_provider_result_rejects_invalid_or_unapproved_values(payload):
    with pytest.raises(ValidationError):
        ProviderResult.model_validate(payload)


@pytest.mark.parametrize(
    "category",
    [
        ProviderErrorCategory.CONFIGURATION,
        ProviderErrorCategory.RATE_LIMITED,
        ProviderErrorCategory.TIMEOUT,
        ProviderErrorCategory.UNAVAILABLE,
        ProviderErrorCategory.INVALID_RESPONSE,
        ProviderErrorCategory.UNSUPPORTED_CAPABILITY,
        ProviderErrorCategory.UNKNOWN,
    ],
)
def test_provider_error_exposes_normalized_safe_category(category):
    error = ProviderError(category)

    assert error.category is category
    assert error.code.startswith("provider_")
    assert str(error) == error.code
    assert error.retryable is False


def test_provider_error_retryable_flag_is_explicit_and_validated():
    assert ProviderError(ProviderErrorCategory.UNAVAILABLE, retryable=True).retryable is True
    with pytest.raises(TypeError, match="retryable must be a bool"):
        ProviderError(ProviderErrorCategory.UNAVAILABLE, retryable=1)


def test_provider_contract_needs_no_credentials_or_external_sdk():
    class FakeProvider:
        async def generate(self, request: ProviderRequest) -> ProviderResult:
            return ProviderResult(
                content="fake output",
                provider="fake",
                model="test-model",
            )

    assert isinstance(FakeProvider(), TextGenerationProvider)
    assert ProviderRequest(
        system_instruction="Instruction",
        task_input="Task",
    )

