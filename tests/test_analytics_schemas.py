import json
from datetime import date, datetime, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest
from pydantic import ValidationError

import app.schemas.analytics_request as request_schemas
from app.schemas.analytics_request import (
    AnalyticsRequestInput,
    BloodGlucoseReadingInput,
    BloodPressureReadingInput,
    local_midnight_utc,
)
from app.schemas.analytics_response import AnalyticsResponseOutput, IntegerStatisticOutput, TrendOutput

UTC = timezone.utc
AS_OF = "2026-11-23T09:00:00Z"
CURRENT_START = "2026-11-16T21:00:00Z"
CURRENT_END = AS_OF
COMPARISON_START = "2026-11-10T09:00:00Z"
COMPARISON_END = CURRENT_START


def valid_request(*, comparison: bool = False) -> dict:
    analysis_period = {
        "period": "7d",
        "timezone": "Asia/Riyadh",
        "start_date": None,
        "end_date": None,
        "current_window": {"start_utc": CURRENT_START, "end_utc": CURRENT_END},
    }
    payload = {
        "contract_version": "1",
        "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
        "as_of": AS_OF,
        "analysis_period": analysis_period,
        "current_readings": {
            "blood_pressure_readings": [],
            "blood_glucose_readings": [],
        },
    }
    if comparison:
        analysis_period["comparison_window"] = {
            "start_utc": COMPARISON_START,
            "end_utc": COMPARISON_END,
        }
        payload["comparison_readings"] = {
            "blood_pressure_readings": [],
            "blood_glucose_readings": [],
        }
    return payload


def valid_response() -> dict:
    statistic_int = {"reading_count": 1, "mean": "120.00", "minimum": 120, "maximum": 120}
    statistic_decimal = {
        "reading_count": 1,
        "mean": "5.28",
        "minimum": "5.28",
        "maximum": "5.28",
    }
    empty_decimal = {"reading_count": 0, "mean": None, "minimum": None, "maximum": None}
    empty_int = {"reading_count": 0, "mean": None, "minimum": None, "maximum": None}
    counts = {"blood_pressure": 1, "blood_glucose": 1}
    duplicates = {"blood_pressure": 0, "blood_glucose": 0}
    day_quality = {
        "blood_pressure": {"fully_missing_days": [], "partial_coverage_days": []},
        "blood_glucose": {"fully_missing_days": [], "partial_coverage_days": []},
    }
    empty_exclusions = {
        "blood_pressure": {"after_as_of": 0, "outside_window": 0},
        "blood_glucose": {"after_as_of": 0, "outside_window": 0},
    }
    trend = {"status": "insufficient_data", "delta": None, "percent_delta": None, "direction": None}
    return {
        "contract_version": "1",
        "algorithm_version": "1.0.0",
        "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
        "status": "partial",
        "analysis": {
            "period": "7d",
            "timezone": "Asia/Riyadh",
            "as_of": AS_OF,
            "current_window": {"start_utc": CURRENT_START, "end_utc": CURRENT_END},
            "comparison_window": None,
        },
        "summary": {"blood_pressure": "partial", "blood_glucose": "partial"},
        "metrics": {
            "blood_pressure": {
                "reading_count": 1,
                "unit": "mmHg",
                "systolic": statistic_int,
                "diastolic": statistic_int,
                "pulse": empty_int,
            },
            "blood_glucose": {
                "reading_count": 1,
                "unit": "mmol/L",
                "mean": "5.28",
                "minimum": "5.28",
                "maximum": "5.28",
                "by_context": {
                    "fasting": statistic_decimal,
                    "after_meal": empty_decimal,
                    "random": empty_decimal,
                    "unspecified": empty_decimal,
                },
            },
        },
        "time_series": {
            "blood_pressure": [
                {
                    "date": "2026-11-22",
                    "reading_count": 1,
                    "systolic_mean": "120.00",
                    "diastolic_mean": "80.00",
                    "coverage": "complete_day",
                }
            ],
            "blood_glucose": [
                {
                    "date": "2026-11-22",
                    "reading_count": 1,
                    "mean": "5.28",
                    "coverage": "complete_day",
                }
            ],
        },
        "trends": {"systolic": trend, "diastolic": trend, "pulse": trend, "blood_glucose": trend},
        "data_quality": {
            "received": {"current": counts, "comparison": {"blood_pressure": 0, "blood_glucose": 0}},
            "included": {"current": counts, "comparison": {"blood_pressure": 0, "blood_glucose": 0}},
            "excluded": {"current": empty_exclusions, "comparison": empty_exclusions},
            "duplicate_timestamp_groups": {"current": duplicates, "comparison": duplicates},
            "duplicate_excess_readings": {"current": duplicates, "comparison": duplicates},
            "null_pulse_count": {"current": 1, "comparison": 0},
            "incomplete_current_day": {
                "date": "2026-11-23",
                "cutoff_utc": AS_OF,
                "blood_pressure_readings": 0,
                "blood_glucose_readings": 0,
            },
            "day_coverage": {"current": day_quality, "comparison": day_quality},
            "warnings": [],
        },
        "limitations": ["Descriptive summaries only; no diagnosis or treatment advice."],
    }


def test_valid_minimal_request_and_empty_arrays():
    request = AnalyticsRequestInput.model_validate(valid_request())

    assert request.contract_version == "1"
    assert request.current_readings.blood_pressure_readings == []
    assert request.current_readings.blood_glucose_readings == []
    assert request.comparison_readings is None


def test_reading_sets_and_measurement_arrays_are_required_but_may_be_empty():
    payload = valid_request()
    del payload["current_readings"]
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)

    for required_array in ("blood_pressure_readings", "blood_glucose_readings"):
        payload = valid_request()
        del payload["current_readings"][required_array]
        with pytest.raises(ValidationError):
            AnalyticsRequestInput.model_validate(payload)

    request = AnalyticsRequestInput.model_validate(valid_request())
    assert request.current_readings.blood_pressure_readings == []
    assert request.current_readings.blood_glucose_readings == []


def test_comparison_reading_sets_require_both_arrays_when_requested():
    for required_array in ("blood_pressure_readings", "blood_glucose_readings"):
        payload = valid_request(comparison=True)
        del payload["comparison_readings"][required_array]
        with pytest.raises(ValidationError):
            AnalyticsRequestInput.model_validate(payload)

    request = AnalyticsRequestInput.model_validate(valid_request(comparison=True))
    assert request.comparison_readings is not None
    assert request.comparison_readings.blood_pressure_readings == []
    assert request.comparison_readings.blood_glucose_readings == []


def test_valid_complete_request_with_comparison_and_measurements():
    payload = valid_request(comparison=True)
    payload["current_readings"]["blood_pressure_readings"] = [
        {
            "measured_at": "2026-11-22T09:30:00+03:00",
            "systolic": 120,
            "diastolic": 80,
            "pulse": None,
            "unit": "mmHg",
        }
    ]
    payload["current_readings"]["blood_glucose_readings"] = [
        {"measured_at": "2026-11-22T07:00:00Z", "value": "5.275", "unit": "mmol/L", "context": "fasting"}
    ]

    request = AnalyticsRequestInput.model_validate(payload)

    assert len(request.current_readings.blood_pressure_readings) == 1
    assert request.comparison_readings is not None
    assert request.analysis_period.comparison_window is not None


@pytest.mark.parametrize("bad_value", [True, False, 120.0, "120", "120.0"])
@pytest.mark.parametrize("field", ["systolic", "diastolic", "pulse"])
def test_blood_pressure_integer_fields_reject_coercion(field, bad_value):
    reading = {"measured_at": AS_OF, "systolic": 120, "diastolic": 80, "unit": "mmHg"}
    reading[field] = bad_value

    with pytest.raises(ValidationError):
        BloodPressureReadingInput.model_validate(reading)


@pytest.mark.parametrize("value", [1, 1.0, True, None, "NaN", "Infinity", "-Infinity", "0", "-0.1"])
def test_glucose_rejects_non_string_non_finite_nonpositive_values(value):
    reading = {"measured_at": AS_OF, "value": value, "unit": "mmol/L", "context": "fasting"}

    with pytest.raises(ValidationError):
        BloodGlucoseReadingInput.model_validate(reading)


@pytest.mark.parametrize("value", ["1234567.89", "1.2345", " 1.0 ", "not-a-decimal"])
def test_glucose_rejects_excess_precision_or_non_decimal_string(value):
    reading = {"measured_at": AS_OF, "value": value, "unit": "mmol/L", "context": "fasting"}

    with pytest.raises(ValidationError):
        BloodGlucoseReadingInput.model_validate(reading)


@pytest.mark.parametrize("value", ["0.001", "1.000", "99999.999", "1e3", "5.275e0"])
def test_glucose_accepts_decimal_precision_boundaries(value):
    reading = {"measured_at": AS_OF, "value": value, "unit": "mg/dL", "context": "unspecified"}

    assert BloodGlucoseReadingInput.model_validate(reading).value == Decimal(value)


@pytest.mark.parametrize(
    ("field", "value"),
    [("unit", "mmHg"), ("context", "before_meal")],
)
def test_glucose_rejects_unsupported_unit_and_context(field, value):
    reading = {"measured_at": AS_OF, "value": "5.275", "unit": "mmol/L", "context": "fasting"}
    reading[field] = value

    with pytest.raises(ValidationError):
        BloodGlucoseReadingInput.model_validate(reading)


def test_unknown_fields_are_rejected():
    payload = valid_request()
    payload["patient_id"] = "must-not-be-accepted"

    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)


def test_blood_pressure_requires_exact_unit_and_rejects_unknown_fields():
    reading = {"measured_at": AS_OF, "systolic": 120, "diastolic": 80, "unit": "kPa"}
    with pytest.raises(ValidationError):
        BloodPressureReadingInput.model_validate(reading)

    reading["unit"] = "mmHg"
    reading["patient_id"] = "forbidden"
    with pytest.raises(ValidationError):
        BloodPressureReadingInput.model_validate(reading)


def test_naive_timestamp_is_rejected_and_offset_timestamp_is_normalized():
    with pytest.raises(ValidationError):
        BloodPressureReadingInput.model_validate(
            {"measured_at": "2026-11-23T09:00:00", "systolic": 120, "diastolic": 80, "unit": "mmHg"}
        )
    with pytest.raises(ValidationError):
        BloodPressureReadingInput.model_validate(
            {"measured_at": 1795424400, "systolic": 120, "diastolic": 80, "unit": "mmHg"}
        )

    reading = BloodPressureReadingInput.model_validate(
        {"measured_at": "2026-11-23T12:00:00+03:00", "systolic": 120, "diastolic": 80, "unit": "mmHg"}
    )
    assert reading.measured_at == datetime(2026, 11, 23, 9, tzinfo=UTC)


@pytest.mark.parametrize("timezone_name", ["Not/A_Real_Zone", ""])
def test_invalid_timezone_identifier_is_rejected(timezone_name):
    payload = valid_request()
    payload["analysis_period"]["timezone"] = timezone_name

    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)


def test_unavailable_timezone_data_is_validation_error(monkeypatch):
    def unavailable(_name):
        raise ZoneInfoNotFoundError("sensitive local detail")

    monkeypatch.setattr(request_schemas, "ZoneInfo", unavailable)
    with pytest.raises(ValidationError):
        request_schemas.AnalysisPeriodInput.model_validate(
            {
                "period": "7d",
                "timezone": "Asia/Riyadh",
                "current_window": {"start_utc": CURRENT_START, "end_utc": CURRENT_END},
            }
        )


def test_custom_period_requires_both_dates_and_preset_rejects_dates():
    payload = valid_request()
    payload["analysis_period"].update(period="custom", start_date="2026-11-17")
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)

    payload = valid_request()
    payload["analysis_period"]["start_date"] = "2026-11-17"
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)


@pytest.mark.parametrize(
    "invalid_date",
    [20261117, "2026-11-17T00:00:00Z", "2026-02-30", "2026-1-07", "11/17/2026"],
)
def test_custom_dates_require_valid_yyyy_mm_dd_strings(invalid_date):
    payload = valid_request()
    payload["analysis_period"].update(
        period="custom",
        start_date=invalid_date,
        end_date="2026-11-23",
        current_window={"start_utc": "2026-11-16T21:00:00Z", "end_utc": AS_OF},
    )

    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)


def test_custom_dates_accept_iso_calendar_date_strings():
    payload = valid_request()
    payload["analysis_period"].update(
        period="custom",
        start_date="2026-11-17",
        end_date="2026-11-23",
    )

    request = AnalyticsRequestInput.model_validate(payload)

    assert request.analysis_period.start_date == date(2026, 11, 17)
    assert request.analysis_period.end_date == date(2026, 11, 23)


def test_future_custom_start_is_rejected_and_future_end_is_clipped_at_as_of():
    future_start = valid_request()
    future_start["analysis_period"].update(
        period="custom", start_date="2026-11-24", end_date="2026-11-25"
    )
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(future_start)

    future_end = valid_request()
    future_end["analysis_period"].update(
        period="custom",
        start_date="2026-11-22",
        end_date="2026-11-24",
        current_window={"start_utc": "2026-11-21T21:00:00Z", "end_utc": AS_OF},
    )
    request = AnalyticsRequestInput.model_validate(future_end)
    assert request.analysis_period.current_window.end_utc == datetime(2026, 11, 23, 9, tzinfo=UTC)


def test_as_of_local_date_uses_selected_timezone_across_utc_date_boundary():
    payload = valid_request()
    payload["as_of"] = "2026-11-23T22:30:00Z"
    payload["analysis_period"].update(
        timezone="Asia/Aden",
        current_window={
            "start_utc": "2026-11-17T21:00:00Z",
            "end_utc": "2026-11-23T22:30:00Z",
        },
    )

    request = AnalyticsRequestInput.model_validate(payload)

    assert request.as_of.astimezone(ZoneInfo("Asia/Aden")).date() == date(2026, 11, 24)
    assert request.analysis_period.current_window.start_utc == datetime(2026, 11, 17, 21, tzinfo=UTC)
    assert request.analysis_period.current_window.end_utc == datetime(2026, 11, 23, 22, 30, tzinfo=UTC)


def test_invalid_current_window_and_comparison_reading_pair_are_rejected():
    payload = valid_request()
    payload["analysis_period"]["current_window"]["start_utc"] = "2026-11-16T22:00:00Z"
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)

    payload = valid_request()
    payload["comparison_readings"] = {"blood_pressure_readings": [], "blood_glucose_readings": []}
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)

    payload = valid_request(comparison=True)
    del payload["comparison_readings"]
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)


def test_non_utc_as_of_and_overlapping_comparison_window_are_rejected():
    payload = valid_request()
    payload["as_of"] = "2026-11-23T12:00:00+03:00"
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)

    payload = valid_request(comparison=True)
    payload["analysis_period"]["comparison_window"] = {
        "start_utc": "2026-11-10T09:00:00Z",
        "end_utc": "2026-11-16T21:00:01Z",
    }
    with pytest.raises(ValidationError):
        AnalyticsRequestInput.model_validate(payload)


def test_utc_windows_must_have_positive_duration_and_zero_offset():
    for start, end in [
        ("2026-11-16T21:00:00Z", "2026-11-16T21:00:00Z"),
        ("2026-11-16T21:00:00+03:00", "2026-11-16T22:00:00+03:00"),
    ]:
        payload = valid_request()
        payload["analysis_period"]["current_window"] = {"start_utc": start, "end_utc": end}
        with pytest.raises(ValidationError):
            AnalyticsRequestInput.model_validate(payload)


def test_local_midnight_boundary_rules_for_normal_ambiguous_gap_and_skipped_date():
    assert local_midnight_utc(date(2026, 11, 23), ZoneInfo("Asia/Riyadh")) == datetime(
        2026, 11, 22, 21, tzinfo=UTC
    )
    assert local_midnight_utc(date(2020, 11, 1), ZoneInfo("America/Havana")) == datetime(
        2020, 11, 1, 4, tzinfo=UTC
    )
    assert local_midnight_utc(date(2018, 11, 4), ZoneInfo("America/Sao_Paulo")) == datetime(
        2018, 11, 4, 3, tzinfo=UTC
    )
    apia = ZoneInfo("Pacific/Apia")
    skipped = local_midnight_utc(date(2011, 12, 30), apia)
    next_day = local_midnight_utc(date(2011, 12, 31), apia)
    assert skipped == next_day == datetime(2011, 12, 30, 10, tzinfo=UTC)


def test_analysis_span_limit_includes_comparison_window():
    payload = valid_request(comparison=True)
    payload["analysis_period"].update(period="custom", start_date="2026-05-25", end_date="2026-11-23")
    payload["analysis_period"]["current_window"] = {
        "start_utc": "2026-05-24T21:00:00Z",
        "end_utc": AS_OF,
    }
    payload["analysis_period"]["comparison_window"] = {
        "start_utc": "2025-11-23T09:00:00Z",
        "end_utc": "2026-05-24T21:00:00Z",
    }
    with pytest.raises(ValidationError) as error:
        AnalyticsRequestInput.model_validate(payload)
    assert "analysis span exceeds the supported local date limit" in str(error.value)


def test_custom_window_at_supported_365_local_day_limit_is_valid():
    payload = valid_request()
    payload["analysis_period"].update(
        period="custom", start_date="2025-11-24", end_date="2026-11-23"
    )
    payload["analysis_period"]["current_window"] = {
        "start_utc": "2025-11-23T21:00:00Z",
        "end_utc": AS_OF,
    }

    request = AnalyticsRequestInput.model_validate(payload)

    assert request.analysis_period.period == "custom"


def test_response_schema_validates_full_contract_and_nullable_fields():
    response = AnalyticsResponseOutput.model_validate_json(json.dumps(valid_response()))

    assert response.contract_version == "1"
    assert response.algorithm_version == "1.0.0"
    assert response.metrics.blood_pressure.pulse.mean is None
    assert response.trends.pulse.status == "insufficient_data"
    assert response.trends.pulse.delta is None


def test_integer_statistic_accepts_explicit_null_minimum_and_maximum():
    result = IntegerStatisticOutput.model_validate_json(
        '{"reading_count":0,"mean":null,"minimum":null,"maximum":null}'
    )

    assert result.minimum is None
    assert result.maximum is None


@pytest.mark.parametrize("omitted_field", ["minimum", "maximum"])
def test_integer_statistic_requires_minimum_and_maximum(omitted_field):
    statistic = {"reading_count": 0, "mean": None, "minimum": None, "maximum": None}
    del statistic[omitted_field]

    with pytest.raises(ValidationError):
        IntegerStatisticOutput.model_validate(statistic)


@pytest.mark.parametrize("value", ["5.2", "5.200", 5.2])
def test_response_decimal_strings_require_exactly_two_fractional_digits(value):
    payload = valid_response()
    payload["metrics"]["blood_glucose"]["mean"] = value
    with pytest.raises(ValidationError):
        AnalyticsResponseOutput.model_validate_json(json.dumps(payload))


def test_response_glucose_statistics_and_windows_enforce_contract_values():
    payload = valid_response()
    payload["metrics"]["blood_glucose"]["mean"] = "-5.20"
    with pytest.raises(ValidationError):
        AnalyticsResponseOutput.model_validate_json(json.dumps(payload))

    payload = valid_response()
    payload["analysis"]["current_window"]["start_utc"] = "2026-11-17T00:00:00+03:00"
    with pytest.raises(ValidationError):
        AnalyticsResponseOutput.model_validate_json(json.dumps(payload))


def test_response_status_and_extra_field_are_validated():
    payload = valid_response()
    payload["status"] = "unknown"
    with pytest.raises(ValidationError):
        AnalyticsResponseOutput.model_validate_json(json.dumps(payload))

    payload = valid_response()
    payload["internal_debug"] = "not-in-contract"
    with pytest.raises(ValidationError):
        AnalyticsResponseOutput.model_validate_json(json.dumps(payload))


def test_trend_status_fields_and_independent_version_values():
    assert TrendOutput.model_validate(
        {"status": "not_requested", "delta": None, "percent_delta": None, "direction": None}
    )
    payload = valid_response()
    payload["algorithm_version"] = "9.7.3"
    response = AnalyticsResponseOutput.model_validate_json(json.dumps(payload))
    assert response.contract_version == "1"
    assert response.algorithm_version == "9.7.3"

    with pytest.raises(ValidationError):
        TrendOutput.model_validate(
            {"status": "insufficient_data", "delta": "1.00", "percent_delta": None, "direction": "higher"}
        )
