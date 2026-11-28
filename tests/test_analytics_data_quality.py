from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_DOWN, localcontext
from zoneinfo import ZoneInfo

import pytest

from app.analytics.data_quality import calculate_data_quality
from app.schemas.analytics_request import (
    AnalyticsRequestInput,
    BloodGlucoseReadingInput,
    BloodPressureReadingInput,
    local_midnight_utc,
)

UTC = timezone.utc


def utc_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def pressure(measured_at: str, pulse: int | None = None) -> BloodPressureReadingInput:
    return BloodPressureReadingInput.model_validate(
        {
            "measured_at": measured_at,
            "systolic": 120,
            "diastolic": 80,
            "pulse": pulse,
            "unit": "mmHg",
        }
    )


def glucose(measured_at: str, value: str = "5.000") -> BloodGlucoseReadingInput:
    return BloodGlucoseReadingInput.model_validate(
        {
            "measured_at": measured_at,
            "value": value,
            "unit": "mmol/L",
            "context": "fasting",
        }
    )


def make_request(
    *,
    timezone_name: str = "Asia/Riyadh",
    start_date: date = date(2026, 11, 22),
    end_date: date = date(2026, 11, 22),
    as_of: datetime = datetime(2026, 11, 24, tzinfo=UTC),
    pressure_readings: list[BloodPressureReadingInput] | None = None,
    glucose_readings: list[BloodGlucoseReadingInput] | None = None,
    comparison: dict | None = None,
) -> AnalyticsRequestInput:
    zone = ZoneInfo(timezone_name)
    start_utc = local_midnight_utc(start_date, zone)
    end_utc = min(
        local_midnight_utc(end_date + timedelta(days=1), zone),
        as_of.astimezone(UTC),
    )
    payload = {
        "contract_version": "1",
        "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
        "as_of": utc_text(as_of),
        "analysis_period": {
            "period": "custom",
            "timezone": timezone_name,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "current_window": {
                "start_utc": utc_text(start_utc),
                "end_utc": utc_text(end_utc),
            },
        },
        "current_readings": {
            "blood_pressure_readings": pressure_readings or [],
            "blood_glucose_readings": glucose_readings or [],
        },
    }
    if comparison is not None:
        payload["analysis_period"]["comparison_window"] = comparison["window"]
        payload["comparison_readings"] = comparison["readings"]
    return AnalyticsRequestInput.model_validate(payload)


def test_empty_input_arrays_are_received_zero_and_fully_missing_days():
    request = make_request(
        start_date=date(2026, 11, 20),
        end_date=date(2026, 11, 22),
    )

    result = calculate_data_quality(request)

    assert result.received.current.model_dump() == {"blood_pressure": 0, "blood_glucose": 0}
    assert result.included.current.model_dump() == {"blood_pressure": 0, "blood_glucose": 0}
    expected_dates = [date(2026, 11, 20), date(2026, 11, 21), date(2026, 11, 22)]
    assert result.day_coverage.current.blood_pressure.fully_missing_days == expected_dates
    assert result.day_coverage.current.blood_glucose.fully_missing_days == expected_dates
    assert result.day_coverage.comparison.blood_pressure.fully_missing_days == []
    assert result.received.comparison.model_dump() == {"blood_pressure": 0, "blood_glucose": 0}
    assert result.warnings == [
        "Pulse values were absent; pulse sub-statistics are unavailable."
    ]


def test_all_in_window_readings_are_included_with_independent_counts():
    request = make_request(
        pressure_readings=[pressure("2026-11-22T01:00:00+03:00", pulse=65)],
        glucose_readings=[glucose("2026-11-22T01:00:00+03:00")],
    )

    result = calculate_data_quality(request)

    assert result.received.current.model_dump() == {"blood_pressure": 1, "blood_glucose": 1}
    assert result.included.current.model_dump() == {"blood_pressure": 1, "blood_glucose": 1}
    assert result.excluded.current.blood_pressure.model_dump() == {
        "after_as_of": 0, "outside_window": 0
    }
    assert result.excluded.current.blood_glucose.model_dump() == {
        "after_as_of": 0, "outside_window": 0
    }
    assert result.null_pulse_count.current == 0
    assert result.warnings == []


def test_start_included_end_excluded_and_after_as_of_precedence():
    request = make_request(
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 23),
        as_of=datetime(2026, 11, 23, 0, tzinfo=UTC),
        glucose_readings=[
            glucose("2026-11-21T20:59:59Z"),  # before start
            glucose("2026-11-21T21:00:00Z"),  # at start
            glucose("2026-11-23T00:00:00Z"),  # at exclusive end
            glucose("2026-11-23T00:00:01Z"),  # after as_of and outside
        ],
        pressure_readings=[
            pressure("2026-11-21T21:00:00Z"),
            pressure("2026-11-23T00:00:01Z"),
        ],
    )

    result = calculate_data_quality(request)

    assert result.received.current.blood_glucose == 4
    assert result.included.current.blood_glucose == 1
    assert result.excluded.current.blood_glucose.after_as_of == 1
    assert result.excluded.current.blood_glucose.outside_window == 2
    assert result.null_pulse_count.current == 1


def test_duplicate_groups_use_normalized_instants_and_retain_readings():
    request = make_request(
        pressure_readings=[
            pressure("2026-11-22T01:00:00+03:00"),
            pressure("2026-11-21T22:00:00Z"),
            pressure("2026-11-21T22:00:00+00:00"),
            pressure("2026-11-22T02:00:00+03:00"),
        ],
        glucose_readings=[
            glucose("2026-11-22T01:00:00+03:00"),
            glucose("2026-11-21T22:00:00Z"),
        ],
    )

    result = calculate_data_quality(request)

    assert result.included.current.blood_pressure == 4
    assert result.included.current.blood_glucose == 2
    assert result.duplicate_timestamp_groups.current.model_dump() == {
        "blood_pressure": 1, "blood_glucose": 1
    }
    assert result.duplicate_excess_readings.current.model_dump() == {
        "blood_pressure": 2, "blood_glucose": 1
    }


def test_duplicate_timestamps_outside_window_do_not_contribute():
    request = make_request(
        pressure_readings=[
            pressure("2026-11-21T21:00:00Z"),
            pressure("2026-11-23T21:00:00Z"),
            pressure("2026-11-23T21:00:00+00:00"),
        ]
    )

    result = calculate_data_quality(request)

    assert result.included.current.blood_pressure == 1
    assert result.excluded.current.blood_pressure.outside_window == 2
    assert result.duplicate_timestamp_groups.current.blood_pressure == 0
    assert result.duplicate_excess_readings.current.blood_pressure == 0


def test_comparison_counts_null_pulses_and_partial_boundary_coverage():
    comparison = {
        "window": {
            "start_utc": "2026-11-10T09:00:00Z",
            "end_utc": "2026-11-16T21:00:00Z",
        },
        "readings": {
            "blood_pressure_readings": [
                pressure("2026-11-10T10:00:00Z"),
                pressure("2026-11-10T11:00:00Z", pulse=70),
                pressure("2026-11-16T21:00:00Z"),  # exclusive comparison end
            ],
            "blood_glucose_readings": [glucose("2026-11-10T10:00:00Z")],
        },
    }
    request = AnalyticsRequestInput.model_validate(
        {
            "contract_version": "1",
            "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
            "as_of": "2026-11-23T09:00:00Z",
            "analysis_period": {
                "period": "7d",
                "timezone": "Asia/Riyadh",
                "start_date": None,
                "end_date": None,
                "current_window": {
                    "start_utc": "2026-11-16T21:00:00Z",
                    "end_utc": "2026-11-23T09:00:00Z",
                },
                "comparison_window": comparison["window"],
            },
            "current_readings": {
                "blood_pressure_readings": [pressure("2026-11-22T08:00:00Z")],
                "blood_glucose_readings": [],
            },
            "comparison_readings": comparison["readings"],
        }
    )

    result = calculate_data_quality(request)

    assert result.received.comparison.model_dump() == {
        "blood_pressure": 3, "blood_glucose": 1
    }
    assert result.included.comparison.model_dump() == {
        "blood_pressure": 2, "blood_glucose": 1
    }
    assert result.null_pulse_count.current == 1
    assert result.null_pulse_count.comparison == 1
    assert result.excluded.comparison.blood_pressure.outside_window == 1
    assert result.day_coverage.comparison.blood_pressure.partial_coverage_days == [
        date(2026, 11, 10)
    ]
    assert date(2026, 11, 10) not in result.day_coverage.comparison.blood_pressure.fully_missing_days


def test_incomplete_current_day_counts_included_readings_by_type():
    request = make_request(
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 23),
        as_of=datetime(2026, 11, 23, 9, tzinfo=UTC),
        pressure_readings=[pressure("2026-11-22T10:00:00Z", pulse=60)],
        glucose_readings=[glucose("2026-11-23T08:00:00Z")],
    )

    result = calculate_data_quality(request)

    assert result.incomplete_current_day is not None
    assert result.incomplete_current_day.date == date(2026, 11, 23)
    assert result.incomplete_current_day.cutoff_utc == datetime(2026, 11, 23, 9, tzinfo=UTC)
    assert result.incomplete_current_day.blood_pressure_readings == 0
    assert result.incomplete_current_day.blood_glucose_readings == 1
    assert result.day_coverage.current.blood_pressure.partial_coverage_days == [
        date(2026, 11, 23)
    ]
    assert date(2026, 11, 23) not in result.day_coverage.current.blood_pressure.fully_missing_days


@pytest.mark.parametrize(
    ("local_day", "expected_missing"),
    [
        (
            date(2024, 3, 10),
            [date(2024, 3, 10)],
        ),
        (
            date(2024, 11, 3),
            [date(2024, 11, 3)],
        ),
        (
            date(2011, 12, 29),
            [date(2011, 12, 29), date(2011, 12, 31)],
        ),
    ],
)
def test_dst_and_wholly_skipped_dates_are_handled(local_day, expected_missing):
    zone_name = "America/New_York" if local_day.year == 2024 else "Pacific/Apia"
    end_day = date(2011, 12, 31) if local_day.year == 2011 else local_day
    as_of = (
        datetime(2012, 1, 2, 10, tzinfo=UTC)
        if local_day.year == 2011
        else datetime(2024, 11, 5, 0, tzinfo=UTC)
        if local_day.month == 11
        else datetime(2024, 3, 12, 0, tzinfo=UTC)
    )
    request = make_request(
        timezone_name=zone_name,
        start_date=local_day,
        end_date=end_day,
        as_of=as_of,
    )

    result = calculate_data_quality(request)

    assert result.day_coverage.current.blood_pressure.fully_missing_days == expected_missing
    assert result.day_coverage.current.blood_pressure.partial_coverage_days == []
    assert result.day_coverage.current.blood_glucose.fully_missing_days == expected_missing
    if local_day.year == 2011:
        assert date(2011, 12, 30) not in result.day_coverage.current.blood_pressure.fully_missing_days


def test_future_custom_dates_are_not_reported_missing_after_as_of_cutoff():
    request = make_request(
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 25),
        as_of=datetime(2026, 11, 23, 9, tzinfo=UTC),
    )

    result = calculate_data_quality(request)

    assert result.day_coverage.current.blood_pressure.fully_missing_days == [
        date(2026, 11, 22)
    ]
    assert result.day_coverage.current.blood_pressure.partial_coverage_days == [
        date(2026, 11, 23)
    ]
    assert date(2026, 11, 24) not in result.day_coverage.current.blood_pressure.fully_missing_days
    assert date(2026, 11, 25) not in result.day_coverage.current.blood_pressure.fully_missing_days


def test_data_quality_is_deterministic_non_mutating_and_context_independent():
    bp = [pressure("2026-11-22T08:00:00Z"), pressure("2026-11-22T09:00:00Z", pulse=65)]
    bg = [glucose("2026-11-22T08:00:00Z"), glucose("2026-11-22T09:00:00Z")]
    bp_before = [reading.model_dump() for reading in bp]
    bg_before = [reading.model_dump() for reading in bg]
    request = make_request(pressure_readings=bp, glucose_readings=bg)
    expected = calculate_data_quality(request).model_dump(mode="json")

    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_DOWN
        assert calculate_data_quality(request).model_dump(mode="json") == expected

    assert calculate_data_quality(request).model_dump(mode="json") == expected
    assert [reading.model_dump() for reading in bp] == bp_before
    assert [reading.model_dump() for reading in bg] == bg_before
