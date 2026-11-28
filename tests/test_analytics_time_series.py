from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_DOWN, localcontext
from zoneinfo import ZoneInfo

import pytest

from app.analytics.time_series import calculate_time_series
from app.schemas.analytics_request import (
    AnalyticsRequestInput,
    BloodGlucoseReadingInput,
    BloodPressureReadingInput,
    local_midnight_utc,
)

UTC = timezone.utc


def _utc_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def pressure(
    measured_at: str,
    systolic: int = 120,
    diastolic: int = 80,
    pulse: int | None = None,
) -> BloodPressureReadingInput:
    return BloodPressureReadingInput.model_validate(
        {
            "measured_at": measured_at,
            "systolic": systolic,
            "diastolic": diastolic,
            "pulse": pulse,
            "unit": "mmHg",
        }
    )


def glucose(
    measured_at: str,
    value: str,
    unit: str = "mmol/L",
    context: str = "unspecified",
) -> BloodGlucoseReadingInput:
    return BloodGlucoseReadingInput.model_validate(
        {
            "measured_at": measured_at,
            "value": value,
            "unit": unit,
            "context": context,
        }
    )


def make_request(
    *,
    timezone_name: str,
    start_date: date,
    end_date: date,
    as_of: datetime,
    pressure_readings: list[BloodPressureReadingInput] | None = None,
    glucose_readings: list[BloodGlucoseReadingInput] | None = None,
) -> AnalyticsRequestInput:
    zone = ZoneInfo(timezone_name)
    start_utc = local_midnight_utc(start_date, zone)
    nominal_end = local_midnight_utc(end_date + timedelta(days=1), zone)
    end_utc = min(nominal_end, as_of.astimezone(UTC))
    return AnalyticsRequestInput.model_validate(
        {
            "contract_version": "1",
            "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
            "as_of": _utc_text(as_of),
            "analysis_period": {
                "period": "custom",
                "timezone": timezone_name,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "current_window": {
                    "start_utc": _utc_text(start_utc),
                    "end_utc": _utc_text(end_utc),
                },
            },
            "current_readings": {
                "blood_pressure_readings": pressure_readings or [],
                "blood_glucose_readings": glucose_readings or [],
            },
        }
    )


def test_multiple_readings_same_local_date_have_independent_pressure_means():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 22),
        as_of=datetime(2026, 11, 24, tzinfo=UTC),
        pressure_readings=[
            pressure("2026-11-22T01:00:00+03:00", 120, 60),
            pressure("2026-11-22T04:00:00+03:00", 125, 90),
            pressure("2026-11-22T08:00:00+03:00", 128, 75),
        ],
    )

    result = calculate_time_series(request)

    assert [day.date for day in result.blood_pressure] == [date(2026, 11, 22)]
    day = result.blood_pressure[0]
    assert day.reading_count == 3
    assert day.systolic_mean == "124.33"
    assert day.diastolic_mean == "75.00"
    assert day.coverage == "complete_day"


def test_reading_utc_date_can_differ_from_its_local_calendar_date():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 23),
        as_of=datetime(2026, 11, 23, 0, tzinfo=UTC),
        pressure_readings=[pressure("2026-11-21T22:00:00Z", 130, 85)],
    )

    result = calculate_time_series(request)

    assert result.blood_pressure[0].date == date(2026, 11, 22)
    assert result.blood_pressure[0].reading_count == 1
    assert result.blood_pressure[0].systolic_mean == "130.00"


def test_glucose_daily_mean_for_mmol_l_inputs():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 22),
        as_of=datetime(2026, 11, 24, tzinfo=UTC),
        glucose_readings=[
            glucose("2026-11-22T01:00:00+03:00", "5.275"),
            glucose("2026-11-22T02:00:00+03:00", "6.125"),
        ],
    )

    day = calculate_time_series(request).blood_glucose[0]

    assert day.reading_count == 2
    assert day.mean == "5.70"


def test_glucose_daily_mean_for_mg_dl_inputs_uses_canonical_conversion():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 22),
        as_of=datetime(2026, 11, 24, tzinfo=UTC),
        glucose_readings=[
            glucose("2026-11-22T01:00:00+03:00", "100.000", "mg/dL"),
            glucose("2026-11-22T02:00:00+03:00", "120.000", "mg/dL"),
        ],
    )

    day = calculate_time_series(request).blood_glucose[0]

    assert day.reading_count == 2
    assert day.mean == "6.10"


def test_mixed_units_aggregate_without_intermediate_rounding():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 22),
        as_of=datetime(2026, 11, 24, tzinfo=UTC),
        glucose_readings=[
            glucose("2026-11-22T01:00:00+03:00", "1.000", "mg/dL"),
            glucose("2026-11-22T02:00:00+03:00", "1.954", "mmol/L"),
        ],
    )

    day = calculate_time_series(request).blood_glucose[0]

    assert day.reading_count == 2
    assert day.mean == "1.00"


def test_empty_dates_are_emitted_with_zero_count_and_null_means():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 20),
        end_date=date(2026, 11, 22),
        as_of=datetime(2026, 11, 24, tzinfo=UTC),
        pressure_readings=[pressure("2026-11-21T12:00:00Z", 122, 81)],
        glucose_readings=[glucose("2026-11-21T13:00:00Z", "5.000")],
    )

    result = calculate_time_series(request)

    assert [day.date for day in result.blood_pressure] == [
        date(2026, 11, 20), date(2026, 11, 21), date(2026, 11, 22)
    ]
    for series in (result.blood_pressure, result.blood_glucose):
        assert series[0].reading_count == 0
        assert series[0].coverage == "complete_day"
    assert result.blood_pressure[0].systolic_mean is None
    assert result.blood_pressure[0].diastolic_mean is None
    assert result.blood_glucose[0].mean is None


def test_as_of_truncated_current_date_is_marked_partial_current_day():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 23),
        as_of=datetime(2026, 11, 23, 9, tzinfo=UTC),
        pressure_readings=[pressure("2026-11-23T08:00:00Z", 121, 79)],
    )

    result = calculate_time_series(request)

    assert [day.coverage for day in result.blood_pressure] == [
        "complete_day", "partial_current_day"
    ]
    assert result.blood_pressure[-1].date == date(2026, 11, 23)
    assert result.blood_pressure[-1].reading_count == 1
    assert result.blood_glucose[-1].coverage == "partial_current_day"


def test_current_window_is_half_open_and_excludes_other_readings():
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 23),
        as_of=datetime(2026, 11, 23, 0, tzinfo=UTC),
        glucose_readings=[
            glucose("2026-11-21T21:00:00Z", "5.000"),  # included at start
            glucose("2026-11-20T21:00:00Z", "7.000"),  # before start
            glucose("2026-11-23T00:00:00Z", "9.000"),  # excluded at end
        ],
    )

    result = calculate_time_series(request)

    assert sum(day.reading_count for day in result.blood_glucose) == 1
    assert result.blood_glucose[0].reading_count == 1
    assert result.blood_glucose[0].mean == "5.00"


@pytest.mark.parametrize(
    ("local_day", "timestamps", "expected_duration"),
    [
        (date(2024, 3, 10), ["2024-03-10T06:30:00Z", "2024-03-10T07:30:00Z"], timedelta(hours=23)),
        (date(2024, 11, 3), ["2024-11-03T05:30:00Z", "2024-11-03T06:30:00Z"], timedelta(hours=25)),
    ],
)
def test_dst_transition_dates_group_and_cover_by_local_calendar_day(
    local_day, timestamps, expected_duration
):
    zone = ZoneInfo("America/New_York")
    day_start = local_midnight_utc(local_day, zone)
    day_end = local_midnight_utc(local_day + timedelta(days=1), zone)
    assert day_end - day_start == expected_duration
    request = make_request(
        timezone_name="America/New_York",
        start_date=local_day,
        end_date=local_day,
        as_of=day_end + timedelta(days=1),
        glucose_readings=[glucose(timestamp, "5.000") for timestamp in timestamps],
    )

    result = calculate_time_series(request)

    assert len(result.blood_glucose) == 1
    assert result.blood_glucose[0].date == local_day
    assert result.blood_glucose[0].reading_count == 2
    assert result.blood_glucose[0].coverage == "complete_day"


def test_wholly_skipped_local_date_is_not_fabricated():
    request = make_request(
        timezone_name="Pacific/Apia",
        start_date=date(2011, 12, 29),
        end_date=date(2011, 12, 31),
        as_of=datetime(2012, 1, 2, 10, tzinfo=UTC),
    )

    result = calculate_time_series(request)

    dates = [day.date for day in result.blood_pressure]
    assert dates == [date(2011, 12, 29), date(2011, 12, 31)]
    assert date(2011, 12, 30) not in dates
    assert [day.date for day in result.blood_glucose] == dates


def test_series_is_deterministic_does_not_mutate_inputs_or_depend_on_global_decimal_context():
    pressure_readings = [pressure("2026-11-22T10:00:00Z", 120, 80)]
    glucose_readings = [
        glucose("2026-11-22T10:00:00Z", "5.275", context="fasting"),
        glucose("2026-11-22T11:00:00Z", "100.000", "mg/dL"),
    ]
    before_pressure = [reading.model_dump() for reading in pressure_readings]
    before_glucose = [reading.model_dump() for reading in glucose_readings]
    request = make_request(
        timezone_name="Asia/Riyadh",
        start_date=date(2026, 11, 22),
        end_date=date(2026, 11, 22),
        as_of=datetime(2026, 11, 24, tzinfo=UTC),
        pressure_readings=pressure_readings,
        glucose_readings=glucose_readings,
    )
    expected = calculate_time_series(request).model_dump(mode="json")

    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_DOWN
        assert calculate_time_series(request).model_dump(mode="json") == expected

    assert calculate_time_series(request).model_dump(mode="json") == expected
    assert [reading.model_dump() for reading in pressure_readings] == before_pressure
    assert [reading.model_dump() for reading in glucose_readings] == before_glucose
