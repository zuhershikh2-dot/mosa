from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN, localcontext
from fractions import Fraction

import pytest

from app.analytics.trends import (
    _make_trend,
    _round_fraction_to_fixed_two,
    calculate_trends,
)
from app.schemas.analytics_request import AnalyticsRequestInput, local_midnight_utc
from app.schemas.analytics_response import TrendsOutput

UTC = timezone.utc


def _pressure(at: str, systolic=120, diastolic=80, pulse=None):
    return {
        "measured_at": at, "systolic": systolic, "diastolic": diastolic,
        "pulse": pulse, "unit": "mmHg",
    }


def _glucose(at: str, value: str, unit="mmol/L"):
    return {
        "measured_at": at, "value": value, "unit": unit,
        "context": "unspecified",
    }


def make_request(*, comparison=True, current_bp=None, previous_bp=None,
                 current_bg=None, previous_bg=None):
    period = {
        "period": "custom", "timezone": "UTC",
        "start_date": "2026-11-10", "end_date": "2026-11-13",
        "current_window": {
            "start_utc": "2026-11-10T00:00:00Z",
            "end_utc": "2026-11-14T00:00:00Z",
        },
    }
    payload = {
        "contract_version": "1",
        "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
        "as_of": "2026-11-14T00:00:00Z",
        "analysis_period": period,
        "current_readings": {
            "blood_pressure_readings": current_bp or [],
            "blood_glucose_readings": current_bg or [],
        },
    }
    if comparison:
        period["comparison_window"] = {
            "start_utc": "2026-11-06T00:00:00Z",
            "end_utc": "2026-11-10T00:00:00Z",
        }
        payload["comparison_readings"] = {
            "blood_pressure_readings": previous_bp or [],
            "blood_glucose_readings": previous_bg or [],
        }
    return AnalyticsRequestInput.model_validate(payload)


def _two_dates(metric, values=(120, 122), *, first="10", second="11"):
    return [
        _pressure(f"2026-11-{first}T12:00:00Z", **{metric: values[0]}),
        _pressure(f"2026-11-{second}T12:00:00Z", **{metric: values[1]}),
    ]


def test_without_comparison_all_trends_are_not_requested_and_typed():
    result = calculate_trends(make_request(comparison=False))
    assert isinstance(result, TrendsOutput)
    for trend in (result.systolic, result.diastolic, result.pulse, result.blood_glucose):
        assert trend.status == "not_requested"
        assert trend.delta is trend.percent_delta is trend.direction is None


@pytest.mark.parametrize("metric", ["systolic", "diastolic", "pulse"])
def test_pressure_trends_are_independent(metric):
    result = calculate_trends(make_request(
        current_bp=_two_dates(metric, (130, 132)),
        previous_bp=_two_dates(metric, (120, 122), first="06", second="07"),
    ))
    trend = getattr(result, metric)
    assert trend.model_dump() == {
        "status": "complete", "delta": "10.00", "percent_delta": "8.26",
        "direction": "higher",
    }


def test_null_pulse_does_not_affect_pressure_and_pulse_uses_non_null_dates():
    current = [
        _pressure("2026-11-10T12:00:00Z", 130, 90, 70),
        _pressure("2026-11-11T12:00:00Z", 132, 92, None),
    ]
    previous = [
        _pressure("2026-11-06T12:00:00Z", 120, 80, 60),
        _pressure("2026-11-07T12:00:00Z", 122, 82, None),
    ]
    result = calculate_trends(make_request(current_bp=current, previous_bp=previous))
    assert result.systolic.status == result.diastolic.status == "complete"
    assert result.pulse.status == "insufficient_data"


def test_two_readings_same_date_are_insufficient_but_two_dates_are_eligible():
    same_date = [_pressure("2026-11-10T10:00:00Z"), _pressure("2026-11-10T11:00:00Z")]
    previous = _two_dates("systolic", first="06", second="07")
    assert calculate_trends(make_request(current_bp=same_date, previous_bp=previous)).systolic.status == "insufficient_data"
    split = _two_dates("systolic")
    assert calculate_trends(make_request(current_bp=split, previous_bp=previous)).systolic.status == "complete"


def test_one_reading_in_either_period_is_insufficient():
    current = _two_dates("systolic")
    previous = _two_dates("systolic", first="06", second="07")
    request = make_request(current_bp=current, previous_bp=previous[:1])
    result = calculate_trends(request)
    assert result.systolic.status == "insufficient_data"
    assert result.systolic.delta is result.systolic.percent_delta is result.systolic.direction is None


def test_glucose_mixed_units_and_all_readings_not_daily_means():
    current = [
        _glucose("2026-11-10T12:00:00Z", "100", "mg/dL"),
        _glucose("2026-11-10T13:00:00Z", "10", "mmol/L"),
        _glucose("2026-11-11T12:00:00Z", "5", "mmol/L"),
    ]
    previous = [
        _glucose("2026-11-06T12:00:00Z", "5", "mmol/L"),
        _glucose("2026-11-07T12:00:00Z", "5", "mmol/L"),
    ]
    trend = calculate_trends(make_request(current_bg=current, previous_bg=previous)).blood_glucose
    assert trend.status == "complete"
    # (5.55 + 10 + 5) / 3, compared with 5, not a mean of daily means.
    assert trend.delta == "1.85"
    assert trend.percent_delta == "37.00"


def test_glucose_percentage_uses_unrounded_means():
    current = [_glucose("2026-11-10T12:00:00Z", "1.001"),
               _glucose("2026-11-11T12:00:00Z", "1.009")]
    previous = [_glucose("2026-11-06T12:00:00Z", "1.000"),
                _glucose("2026-11-07T12:00:00Z", "1.000")]
    trend = calculate_trends(make_request(current_bg=current, previous_bg=previous)).blood_glucose
    assert trend.delta == "0.00"
    assert trend.percent_delta == "0.50"
    assert trend.direction == "unchanged"


def test_arrays_are_isolated_and_boundaries_and_as_of_are_respected():
    current = [
        _pressure("2026-11-10T00:00:00Z", 130),  # included at start
        _pressure("2026-11-11T12:00:00Z", 132),
        _pressure("2026-11-14T00:00:00Z", 999),  # excluded at end
    ]
    previous = [
        _pressure("2026-11-06T12:00:00Z", 120),
        _pressure("2026-11-07T12:00:00Z", 122),
    ]
    result = calculate_trends(make_request(current_bp=current, previous_bp=previous))
    assert result.systolic.delta == "10.00"
    assert result.systolic.status == "complete"


def test_as_of_cutoff_excludes_readings_inside_current_window_after_cutoff():
    current = [
        _pressure("2026-11-10T12:00:00Z", 130),
        _pressure("2026-11-11T12:00:00Z", 132),
        _pressure("2026-11-12T12:00:00Z", 999),  # inside window, after as_of
    ]
    previous = [
        _pressure("2026-11-06T12:00:00Z", 120),
        _pressure("2026-11-07T12:00:00Z", 122),
    ]
    request = make_request(current_bp=current, previous_bp=previous)
    # Intentionally exercise the as_of guard independently of the usual schema
    # rule that clips current_window.end_utc to as_of.
    request.as_of = datetime(2026, 11, 12, 0, tzinfo=UTC)

    result = calculate_trends(request).systolic

    assert request.analysis_period.current_window.end_utc > request.as_of
    assert result.status == "complete"
    assert result.delta == "10.00"
    assert result.direction == "higher"


def test_lower_trend_emits_negative_rounded_delta_percentage_and_direction():
    current = _two_dates("systolic", (110, 112))
    previous = _two_dates("systolic", (120, 122), first="06", second="07")

    result = calculate_trends(make_request(current_bp=current, previous_bp=previous)).systolic

    assert result.status == "complete"
    assert result.delta == "-10.00"
    assert result.percent_delta == "-8.26"
    assert result.direction == "lower"


def test_zero_comparison_mean_keeps_delta_and_direction_but_null_percent():
    # Strictly-positive schema readings cannot yield a zero mean, but retain
    # the specified zero-denominator behavior at the exact calculation layer.
    result = _make_trend([Fraction(1), Fraction(1)],
                         {datetime(2026, 11, 10).date(), datetime(2026, 11, 11).date()},
                         [Fraction(0), Fraction(0)],
                         {datetime(2026, 11, 6).date(), datetime(2026, 11, 7).date()})
    assert result.status == "complete"
    assert result.delta == "1.00"
    assert result.percent_delta is None
    assert result.direction == "higher"


@pytest.mark.parametrize(("value", "expected"), [
    (Fraction(1005, 1000), "1.00"),
    (Fraction(1015, 1000), "1.02"),
    (Fraction(-1005, 1000), "-1.00"),
    (Fraction(-1015, 1000), "-1.02"),
    (Fraction(1, 1000), "0.00"),
    (Fraction(-1, 1000), "0.00"),
])
def test_exact_half_even_rational_rounding(value, expected):
    assert _round_fraction_to_fixed_two(value) == expected


@pytest.mark.parametrize(("current", "previous", "expected"), [
    (Fraction(20001, 100), Fraction(200), "0.00"),  # percent is exactly 0.005
    (Fraction(20003, 100), Fraction(200), "0.02"),  # percent is exactly 0.015
    (Fraction(19999, 100), Fraction(200), "0.00"),  # negative half-cent
])
def test_percentage_half_cent_rounding_uses_exact_unrounded_means(current, previous, expected):
    trend = _make_trend(
        [current, current], {date(2026, 11, 10), date(2026, 11, 11)},
        [previous, previous], {date(2026, 11, 6), date(2026, 11, 7)},
    )
    assert trend.percent_delta == expected


def test_direction_uses_emitted_delta_even_when_raw_delta_is_nonzero():
    current = [
        *[_pressure(f"2026-11-{10 + (i % 2):02d}T12:00:00Z", 120) for i in range(199)],
        _pressure("2026-11-11T12:00:00Z", 121),
    ]
    previous = [
        *[_pressure(f"2026-11-{6 + (i % 2):02d}T12:00:00Z", 120) for i in range(200)],
    ]
    trend = calculate_trends(make_request(current_bp=current, previous_bp=previous)).systolic
    assert trend.delta == "0.00"
    assert trend.direction == "unchanged"


def test_results_ignore_global_decimal_context_and_are_repeatable():
    request = make_request(
        current_bg=[_glucose("2026-11-10T12:00:00Z", "5.275"), _glucose("2026-11-11T12:00:00Z", "100", "mg/dL")],
        previous_bg=[_glucose("2026-11-06T12:00:00Z", "5.000"), _glucose("2026-11-07T12:00:00Z", "5.000")],
    )
    expected = calculate_trends(request).model_dump(mode="json")
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = ROUND_DOWN
        assert calculate_trends(request).model_dump(mode="json") == expected
    assert calculate_trends(request).model_dump(mode="json") == expected


def test_timezone_local_dates_and_dst_do_not_change_eligibility():
    from zoneinfo import ZoneInfo

    timezone_name = "America/New_York"
    zone = ZoneInfo(timezone_name)
    current_start = local_midnight_utc(date(2026, 3, 8), zone)
    current_end = local_midnight_utc(date(2026, 3, 10), zone)
    comparison_start = local_midnight_utc(date(2026, 3, 6), zone)
    as_of = datetime(2026, 3, 10, 12, tzinfo=UTC)

    def stamp(day, hour=12):
        return datetime(2026, 3, day, hour, tzinfo=zone).isoformat()

    payload = {
        "contract_version": "1",
        "request_id": "b645fbe5-093d-4aab-ae4b-d680035f12ac",
        "as_of": as_of.isoformat(),
        "analysis_period": {
            "period": "custom", "timezone": timezone_name,
            "start_date": "2026-03-08", "end_date": "2026-03-09",
            "current_window": {"start_utc": current_start.isoformat(), "end_utc": current_end.isoformat()},
            "comparison_window": {"start_utc": comparison_start.isoformat(), "end_utc": current_start.isoformat()},
        },
        "current_readings": {"blood_pressure_readings": [
            _pressure(stamp(8), 130), _pressure(stamp(9), 132),
        ], "blood_glucose_readings": []},
        "comparison_readings": {"blood_pressure_readings": [
            _pressure(stamp(6), 120), _pressure(stamp(7), 122),
        ], "blood_glucose_readings": []},
    }
    result = calculate_trends(AnalyticsRequestInput.model_validate(payload))
    assert result.systolic.status == "complete"
    assert result.systolic.delta == "10.00"


def test_input_models_are_not_mutated():
    request = make_request(
        current_bp=_two_dates("systolic", (130, 132)),
        previous_bp=_two_dates("systolic", (120, 122), first="06", second="07"),
    )
    before = request.model_dump(mode="json")
    calculate_trends(request)
    assert request.model_dump(mode="json") == before
