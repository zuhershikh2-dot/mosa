"""Cross-language contract check.

Run from the repository root with:
`python-service/.venv/Scripts/python.exe -m pytest python-service/tests/test_laravel_assistant_contract.py -q`
The test invokes PHP CLI without booting Laravel, so it does not load `.env`.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PYTHON_SERVICE_ROOT = REPOSITORY_ROOT / "python-service"
sys.path.insert(0, str(PYTHON_SERVICE_ROOT))

from app.assistant.schemas import AssistantRequest  # noqa: E402

PHP_FIXTURE = REPOSITORY_ROOT / "tests" / "Support" / "assistant_builder_contract_payloads.php"
REQUEST_ADAPTER = TypeAdapter(AssistantRequest)


def test_laravel_builder_json_matches_the_python_assistant_request_contract():
    php = shutil.which("php")
    if php is None:
        pytest.skip("PHP CLI is required to exercise the actual Laravel AssistantFactBuilder")

    result = subprocess.run(
        [php, str(PHP_FIXTURE)],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    serialized_requests = result.stdout.splitlines()
    assert len(serialized_requests) == 2

    full_request_raw, no_comparison_raw = serialized_requests
    full_payload = json.loads(full_request_raw)
    no_comparison_payload = json.loads(no_comparison_raw)

    # FastAPI parses request JSON first, then validates the resulting Python
    # objects. Use that same mode so strict enum behavior matches production.
    full_request = REQUEST_ADAPTER.validate_python(full_payload)
    no_comparison_request = REQUEST_ADAPTER.validate_python(no_comparison_payload)

    expected_request_keys = ["request_id", "request_type", "language", "context", "facts"]
    expected_context_keys = {"period", "timezone", "as_of"}
    for payload, request in (
        (full_payload, full_request),
        (no_comparison_payload, no_comparison_request),
    ):
        assert list(payload) == expected_request_keys
        assert request.request_type == "summary"
        assert request.language == "ar"
        assert set(payload["context"]) == expected_context_keys
        assert payload["context"] == {
            "period": "7d",
            "timezone": "Asia/Aden",
            "as_of": "2026-11-25",
        }
        assert len(payload["facts"]) <= 10
        for fact in payload["facts"]:
            assert re.fullmatch(r"f_[0-9a-f]{8}", fact["fact_id"])
            assert isinstance(fact["fact_type"], str)
            assert isinstance(fact["value"], dict)
            assert fact["value"]["kind"] in {
                "count", "statistic", "trend", "comparison", "quality", "latest_reading", "finding"
            }

    assert len(full_payload["facts"]) == 10
    assert {fact["fact_type"] for fact in full_payload["facts"]} == {
        "reading_count", "statistic", "trend"
    }
    count_facts = [fact for fact in full_payload["facts"] if fact["fact_type"] == "reading_count"]
    assert len(count_facts) == 2
    assert all(type(fact["value"]["value"]) is int for fact in count_facts)
    statistic_facts = [fact for fact in full_payload["facts"] if fact["fact_type"] == "statistic"]
    assert len(statistic_facts) == 4
    assert all(
        value is None or isinstance(value, str)
        for fact in statistic_facts
        for value in (fact["value"]["mean"], fact["value"]["minimum"], fact["value"]["maximum"])
    )
    trend_facts = [fact for fact in full_payload["facts"] if fact["fact_type"] == "trend"]
    assert len(trend_facts) == 4
    assert all(
        type(fact["value"]["current_count"]) is int
        and type(fact["value"]["comparison_count"]) is int
        for fact in trend_facts
    )

    assert len(no_comparison_payload["facts"]) == 6
    assert {fact["fact_type"] for fact in no_comparison_payload["facts"]} == {
        "reading_count", "statistic"
    }

    invalid_fact_type_payload = json.loads(full_request_raw)
    invalid_fact_type_payload["facts"][0]["fact_type"] = "synthetic_unknown_kind"
    with pytest.raises(ValidationError):
        REQUEST_ADAPTER.validate_python(invalid_fact_type_payload)

