"""Pure daily time-series calculations for the current analysis window."""

from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Literal, TypeVar
from zoneinfo import ZoneInfo

import pandas as pd

from app.analytics._decimal import calculation_context, fixed_two_decimal
from app.analytics.blood_glucose import _normalize_to_mmol_l
from app.schemas.analytics_request import (
    AnalyticsRequestInput,
    BloodGlucoseReadingInput,
    BloodPressureReadingInput,
    UtcWindowInput,
    local_midnight_utc,
)
from app.schemas.analytics_response import (
    BloodGlucoseDayOutput,
    BloodPressureDayOutput,
    TimeSeriesOutput,
)

UTC = timezone.utc
CoverageLabel = Literal["complete_day", "partial_current_day", "partial_coverage_day"]
ReadingInput = TypeVar("ReadingInput", BloodPressureReadingInput, BloodGlucoseReadingInput)


def _covered_days(
    start_utc: datetime,
    end_utc: datetime,
    as_of: datetime,
    zone: ZoneInfo,
) -> list[tuple[date, CoverageLabel]]:
    """Return extant local dates with positive overlap and their coverage labels."""
    first_date = start_utc.astimezone(zone).date()
    last_date = end_utc.astimezone(zone).date()
    current_local_date = as_of.astimezone(zone).date()
    covered: list[tuple[date, CoverageLabel]] = []
    day = first_date

    while day <= last_date:
        day_start = local_midnight_utc(day, zone)
        day_end = local_midnight_utc(day + timedelta(days=1), zone)
        overlap_start = max(start_utc, day_start)
        overlap_end = min(end_utc, day_end)

        # A skipped date maps to a zero-duration interval and is omitted.
        if overlap_start < overlap_end:
            if day_start >= start_utc and day_end <= end_utc:
                coverage = "complete_day"
            elif day == current_local_date and end_utc == as_of and end_utc < day_end:
                coverage = "partial_current_day"
            else:
                coverage = "partial_coverage_day"
            covered.append((day, coverage))

        if day == date.max:
            break
        day += timedelta(days=1)

    return covered


def _eligible_readings_and_dates(
    readings: Sequence[ReadingInput],
    window: UtcWindowInput,
    timezone_name: str,
) -> tuple[list[ReadingInput], list[date]]:
    """Use Pandas for UTC normalization, half-open filtering, and local dates."""
    utc_timestamps = pd.DatetimeIndex(
        pd.to_datetime([reading.measured_at for reading in readings], utc=True)
    )
    start_utc = pd.Timestamp(window.start_utc).tz_convert("UTC")
    end_utc = pd.Timestamp(window.end_utc).tz_convert("UTC")
    in_window = (utc_timestamps >= start_utc) & (utc_timestamps < end_utc)
    positions = [index for index, keep in enumerate(in_window) if bool(keep)]
    eligible = [readings[index] for index in positions]
    local_timestamps = utc_timestamps[in_window].tz_convert(timezone_name)
    local_dates = [timestamp.date() for timestamp in local_timestamps]
    return eligible, local_dates


def _group_positions(local_dates: list[date]) -> dict[date, list[int]]:
    """Group stable input positions by local date without statistical means."""
    if not local_dates:
        return {}
    frame = pd.DataFrame(
        {"local_date": local_dates, "position": range(len(local_dates))}
    )
    groups = frame.groupby("local_date", sort=True).indices
    return {
        day: [int(position) for position in positions]
        for day, positions in groups.items()
    }


def calculate_time_series(request: AnalyticsRequestInput) -> TimeSeriesOutput:
    """Calculate the current window's complete local-date series only.

    Each daily mean gives every included reading equal weight. The function
    filters solely on the request's current half-open UTC window; comparison
    data and all period-level or data-quality logic remain outside this module.
    """
    period = request.analysis_period
    zone = ZoneInfo(period.timezone)
    window = period.current_window
    start_utc = window.start_utc.astimezone(UTC)
    end_utc = window.end_utc.astimezone(UTC)
    as_of = request.as_of.astimezone(UTC)
    covered_days = _covered_days(start_utc, end_utc, as_of, zone)

    pressure_readings, pressure_dates = _eligible_readings_and_dates(
        request.current_readings.blood_pressure_readings, window, period.timezone
    )
    glucose_readings, glucose_dates = _eligible_readings_and_dates(
        request.current_readings.blood_glucose_readings, window, period.timezone
    )
    pressure_groups = _group_positions(pressure_dates)
    glucose_groups = _group_positions(glucose_dates)

    pressure_series: list[BloodPressureDayOutput] = []
    for day, coverage in covered_days:
        positions = pressure_groups.get(day, [])
        if positions:
            values = [pressure_readings[position] for position in positions]
            systolic_mean = fixed_two_decimal(
                sum(reading.systolic for reading in values), len(values)
            )
            diastolic_mean = fixed_two_decimal(
                sum(reading.diastolic for reading in values), len(values)
            )
        else:
            values = []
            systolic_mean = None
            diastolic_mean = None

        pressure_series.append(
            BloodPressureDayOutput(
                date=day,
                reading_count=len(values),
                systolic_mean=systolic_mean,
                diastolic_mean=diastolic_mean,
                coverage=coverage,
            )
        )

    with calculation_context():
        normalized_glucose = [
            _normalize_to_mmol_l(reading) for reading in glucose_readings
        ]
        glucose_series: list[BloodGlucoseDayOutput] = []
        for day, coverage in covered_days:
            positions = glucose_groups.get(day, [])
            if positions:
                values = [normalized_glucose[position] for position in positions]
                total = sum(values, Decimal("0"))
                mean = fixed_two_decimal(total, len(values))
            else:
                values = []
                mean = None

            glucose_series.append(
                BloodGlucoseDayOutput(
                    date=day,
                    reading_count=len(values),
                    mean=mean,
                    coverage=coverage,
                )
            )

    return TimeSeriesOutput(
        blood_pressure=pressure_series,
        blood_glucose=glucose_series,
    )
