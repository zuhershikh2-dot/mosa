"""Exact, independent period-to-period trend calculations."""

from collections.abc import Sequence
from datetime import date, datetime, timezone
from decimal import Decimal
from fractions import Fraction
from zoneinfo import ZoneInfo

from app.analytics.blood_glucose import _normalize_to_mmol_l
from app.analytics._decimal import calculation_context
from app.schemas.analytics_request import (
    AnalyticsRequestInput,
    BloodGlucoseReadingInput,
    BloodPressureReadingInput,
)
from app.schemas.analytics_response import TrendOutput, TrendsOutput

UTC = timezone.utc


def _round_fraction_to_fixed_two(value: Fraction) -> str:
    """Round an exact rational to cents using ties-to-even, including negatives."""
    negative = value < 0
    scaled_numerator = abs(value.numerator) * 100
    quotient, remainder = divmod(scaled_numerator, value.denominator)
    twice_remainder = remainder * 2
    if twice_remainder > value.denominator or (
        twice_remainder == value.denominator and quotient % 2
    ):
        quotient += 1
    sign = "-" if negative and quotient else ""
    return f"{sign}{quotient // 100}.{quotient % 100:02d}"


def _fraction_mean(values: Sequence[int] | Sequence[Decimal]) -> Fraction:
    if not values:
        raise ValueError("a mean requires at least one value")
    total = sum((Fraction(value) for value in values), Fraction())
    return total / len(values)


def _eligible(readings, window, timezone_name: str, as_of: datetime):
    start = window.start_utc.astimezone(UTC)
    end = window.end_utc.astimezone(UTC)
    zone = ZoneInfo(timezone_name)
    values = [
        reading
        for reading in readings
        if start <= reading.measured_at.astimezone(UTC) < end
        and reading.measured_at.astimezone(UTC) <= as_of
    ]
    dates = {reading.measured_at.astimezone(UTC).astimezone(zone).date() for reading in values}
    return values, dates


def _make_trend(current_values, current_dates, comparison_values, comparison_dates):
    if len(current_values) < 2 or len(current_dates) < 2 or len(comparison_values) < 2 or len(comparison_dates) < 2:
        return TrendOutput(
            status="insufficient_data", delta=None, percent_delta=None, direction=None
        )

    current_mean = _fraction_mean(current_values)
    comparison_mean = _fraction_mean(comparison_values)
    delta = current_mean - comparison_mean
    emitted_delta = _round_fraction_to_fixed_two(delta)
    if comparison_mean == 0:
        percent_delta = None
    else:
        percent_delta = _round_fraction_to_fixed_two(
            Fraction(100) * delta / comparison_mean
        )
    direction = (
        "higher" if Decimal(emitted_delta) > 0
        else "lower" if Decimal(emitted_delta) < 0
        else "unchanged"
    )
    return TrendOutput(
        status="complete",
        delta=emitted_delta,
        percent_delta=percent_delta,
        direction=direction,
    )


def _pressure_metric(readings: Sequence[BloodPressureReadingInput], metric: str):
    if metric == "pulse":
        return [reading.pulse for reading in readings if reading.pulse is not None]
    return [getattr(reading, metric) for reading in readings]


def _trend_for_metric(request: AnalyticsRequestInput, metric: str) -> TrendOutput:
    comparison_window = request.analysis_period.comparison_window
    if comparison_window is None:
        return TrendOutput(
            status="not_requested", delta=None, percent_delta=None, direction=None
        )

    current_window = request.analysis_period.current_window
    timezone_name = request.analysis_period.timezone
    as_of = request.as_of.astimezone(UTC)
    if metric == "blood_glucose":
        current_input: Sequence[BloodGlucoseReadingInput] = request.current_readings.blood_glucose_readings
        comparison_input = request.comparison_readings.blood_glucose_readings
        current_readings, current_dates = _eligible(current_input, current_window, timezone_name, as_of)
        comparison_readings, comparison_dates = _eligible(comparison_input, comparison_window, timezone_name, as_of)
        with calculation_context():
            current_values = [_normalize_to_mmol_l(reading) for reading in current_readings]
            comparison_values = [_normalize_to_mmol_l(reading) for reading in comparison_readings]
            return _make_trend(current_values, current_dates, comparison_values, comparison_dates)

    current_input: Sequence[BloodPressureReadingInput] = request.current_readings.blood_pressure_readings
    comparison_input = request.comparison_readings.blood_pressure_readings
    current_readings, current_dates = _eligible(current_input, current_window, timezone_name, as_of)
    comparison_readings, comparison_dates = _eligible(comparison_input, comparison_window, timezone_name, as_of)
    current_values = _pressure_metric(current_readings, metric)
    comparison_values = _pressure_metric(comparison_readings, metric)
    if metric == "pulse":
        current_dates = {
            reading.measured_at.astimezone(UTC).astimezone(ZoneInfo(timezone_name)).date()
            for reading in current_readings if reading.pulse is not None
        }
        comparison_dates = {
            reading.measured_at.astimezone(UTC).astimezone(ZoneInfo(timezone_name)).date()
            for reading in comparison_readings if reading.pulse is not None
        }
    return _make_trend(current_values, current_dates, comparison_values, comparison_dates)


def calculate_trends(request: AnalyticsRequestInput) -> TrendsOutput:
    """Calculate each approved trend independently from its own readings."""
    return TrendsOutput(
        systolic=_trend_for_metric(request, "systolic"),
        diastolic=_trend_for_metric(request, "diastolic"),
        pulse=_trend_for_metric(request, "pulse"),
        blood_glucose=_trend_for_metric(request, "blood_glucose"),
    )
