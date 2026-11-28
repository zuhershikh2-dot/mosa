"""Pure data-quality metadata for validated current and comparison readings."""

from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime, timezone
from typing import TypeVar
from zoneinfo import ZoneInfo

from app.analytics.time_series import _covered_days
from app.schemas.analytics_request import (
    AnalyticsRequestInput,
    BloodGlucoseReadingInput,
    BloodPressureReadingInput,
    UtcWindowInput,
)
from app.schemas.analytics_response import (
    DataQualityOutput,
    DuplicateCountsOutput,
    ExcludedCountsOutput,
    ExcludedMeasurementOutput,
    IncompleteCurrentDayOutput,
    MeasurementCountsOutput,
    MeasurementDayCoverageOutput,
    NullPulseCountOutput,
    WindowCountsOutput,
    WindowDayCoverageOutput,
    WindowDuplicateCountsOutput,
    WindowExcludedOutput,
    DayCoverageOutput,
)

UTC = timezone.utc
ReadingInput = TypeVar("ReadingInput", BloodPressureReadingInput, BloodGlucoseReadingInput)


def _classify_readings(
    readings: Sequence[ReadingInput],
    window: UtcWindowInput | None,
    as_of: datetime,
) -> tuple[list[tuple[ReadingInput, datetime]], ExcludedMeasurementOutput]:
    """Normalize instants and classify each input once using approved precedence."""
    included: list[tuple[ReadingInput, datetime]] = []
    after_as_of = 0
    outside_window = 0

    if window is None:
        # This path is only used for an unrequested comparison period, whose
        # schema requires comparison_readings to be absent as well.
        return included, ExcludedMeasurementOutput(after_as_of=0, outside_window=0)

    start_utc = window.start_utc.astimezone(UTC)
    end_utc = window.end_utc.astimezone(UTC)
    for reading in readings:
        timestamp = reading.measured_at.astimezone(UTC)
        if timestamp > as_of:
            after_as_of += 1
        elif start_utc <= timestamp < end_utc:
            included.append((reading, timestamp))
        else:
            # This includes the exclusive end boundary and any earlier value.
            outside_window += 1

    return included, ExcludedMeasurementOutput(
        after_as_of=after_as_of,
        outside_window=outside_window,
    )


def _duplicate_counts(
    included: Sequence[tuple[ReadingInput, datetime]],
) -> tuple[int, int]:
    frequencies = Counter(timestamp for _, timestamp in included)
    groups = sum(frequency >= 2 for frequency in frequencies.values())
    excess = sum(frequency - 1 for frequency in frequencies.values() if frequency >= 2)
    return groups, excess


def _date_counts(
    included: Sequence[tuple[ReadingInput, datetime]],
    zone: ZoneInfo,
) -> Counter[date]:
    return Counter(timestamp.astimezone(zone).date() for _, timestamp in included)


def _day_coverage(
    window: UtcWindowInput | None,
    as_of: datetime,
    zone: ZoneInfo,
    date_counts: Counter[date],
) -> MeasurementDayCoverageOutput:
    if window is None:
        return MeasurementDayCoverageOutput(fully_missing_days=[], partial_coverage_days=[])

    days = _covered_days(
        window.start_utc.astimezone(UTC),
        window.end_utc.astimezone(UTC),
        as_of,
        zone,
    )
    fully_missing = [
        day
        for day, coverage in days
        if coverage == "complete_day" and date_counts[day] == 0
    ]
    partial_coverage = [
        day for day, coverage in days if coverage != "complete_day"
    ]
    return MeasurementDayCoverageOutput(
        fully_missing_days=fully_missing,
        partial_coverage_days=partial_coverage,
    )


def calculate_data_quality(request: AnalyticsRequestInput) -> DataQualityOutput:
    """Calculate approved received/included/excluded and date-quality metadata."""
    as_of = request.as_of.astimezone(UTC)
    timezone_name = request.analysis_period.timezone
    zone = ZoneInfo(timezone_name)
    current_window = request.analysis_period.current_window
    comparison_window = request.analysis_period.comparison_window

    current_pressure, current_pressure_excluded = _classify_readings(
        request.current_readings.blood_pressure_readings,
        current_window,
        as_of,
    )
    current_glucose, current_glucose_excluded = _classify_readings(
        request.current_readings.blood_glucose_readings,
        current_window,
        as_of,
    )

    comparison_set = request.comparison_readings
    comparison_pressure_input = (
        comparison_set.blood_pressure_readings if comparison_set is not None else ()
    )
    comparison_glucose_input = (
        comparison_set.blood_glucose_readings if comparison_set is not None else ()
    )
    comparison_pressure, comparison_pressure_excluded = _classify_readings(
        comparison_pressure_input,
        comparison_window,
        as_of,
    )
    comparison_glucose, comparison_glucose_excluded = _classify_readings(
        comparison_glucose_input,
        comparison_window,
        as_of,
    )

    current_pressure_duplicate_groups, current_pressure_duplicate_excess = _duplicate_counts(
        current_pressure
    )
    current_glucose_duplicate_groups, current_glucose_duplicate_excess = _duplicate_counts(
        current_glucose
    )
    comparison_pressure_duplicate_groups, comparison_pressure_duplicate_excess = _duplicate_counts(
        comparison_pressure
    )
    comparison_glucose_duplicate_groups, comparison_glucose_duplicate_excess = _duplicate_counts(
        comparison_glucose
    )

    current_pressure_dates = _date_counts(current_pressure, zone)
    current_glucose_dates = _date_counts(current_glucose, zone)
    comparison_pressure_dates = _date_counts(comparison_pressure, zone)
    comparison_glucose_dates = _date_counts(comparison_glucose, zone)

    current_pressure_days = _day_coverage(
        current_window, as_of, zone, current_pressure_dates
    )
    current_glucose_days = _day_coverage(
        current_window, as_of, zone, current_glucose_dates
    )
    comparison_pressure_days = _day_coverage(
        comparison_window, as_of, zone, comparison_pressure_dates
    )
    comparison_glucose_days = _day_coverage(
        comparison_window, as_of, zone, comparison_glucose_dates
    )

    current_incomplete_date = next(
        (
            day
            for day, coverage in _covered_days(
                current_window.start_utc.astimezone(UTC),
                current_window.end_utc.astimezone(UTC),
                as_of,
                zone,
            )
            if coverage == "partial_current_day"
        ),
        None,
    )
    if current_incomplete_date is None:
        incomplete_current_day = None
    else:
        incomplete_current_day = IncompleteCurrentDayOutput(
            date=current_incomplete_date,
            cutoff_utc=as_of,
            blood_pressure_readings=current_pressure_dates[current_incomplete_date],
            blood_glucose_readings=current_glucose_dates[current_incomplete_date],
        )

    current_counts = MeasurementCountsOutput(
        blood_pressure=len(request.current_readings.blood_pressure_readings),
        blood_glucose=len(request.current_readings.blood_glucose_readings),
    )
    comparison_counts = MeasurementCountsOutput(
        blood_pressure=len(comparison_pressure_input),
        blood_glucose=len(comparison_glucose_input),
    )
    included_counts = WindowCountsOutput(
        current=MeasurementCountsOutput(
            blood_pressure=len(current_pressure),
            blood_glucose=len(current_glucose),
        ),
        comparison=MeasurementCountsOutput(
            blood_pressure=len(comparison_pressure),
            blood_glucose=len(comparison_glucose),
        ),
    )

    warnings: list[str] = []
    if not any(reading.pulse is not None for reading, _ in current_pressure):
        warnings.append("Pulse values were absent; pulse sub-statistics are unavailable.")

    return DataQualityOutput(
        received=WindowCountsOutput(current=current_counts, comparison=comparison_counts),
        included=included_counts,
        excluded=WindowExcludedOutput(
            current=ExcludedCountsOutput(
                blood_pressure=current_pressure_excluded,
                blood_glucose=current_glucose_excluded,
            ),
            comparison=ExcludedCountsOutput(
                blood_pressure=comparison_pressure_excluded,
                blood_glucose=comparison_glucose_excluded,
            ),
        ),
        duplicate_timestamp_groups=WindowDuplicateCountsOutput(
            current=DuplicateCountsOutput(
                blood_pressure=current_pressure_duplicate_groups,
                blood_glucose=current_glucose_duplicate_groups,
            ),
            comparison=DuplicateCountsOutput(
                blood_pressure=comparison_pressure_duplicate_groups,
                blood_glucose=comparison_glucose_duplicate_groups,
            ),
        ),
        duplicate_excess_readings=WindowDuplicateCountsOutput(
            current=DuplicateCountsOutput(
                blood_pressure=current_pressure_duplicate_excess,
                blood_glucose=current_glucose_duplicate_excess,
            ),
            comparison=DuplicateCountsOutput(
                blood_pressure=comparison_pressure_duplicate_excess,
                blood_glucose=comparison_glucose_duplicate_excess,
            ),
        ),
        null_pulse_count=NullPulseCountOutput(
            current=sum(reading.pulse is None for reading, _ in current_pressure),
            comparison=sum(reading.pulse is None for reading, _ in comparison_pressure),
        ),
        incomplete_current_day=incomplete_current_day,
        day_coverage=DayCoverageOutput(
            current=WindowDayCoverageOutput(
                blood_pressure=current_pressure_days,
                blood_glucose=current_glucose_days,
            ),
            comparison=WindowDayCoverageOutput(
                blood_pressure=comparison_pressure_days,
                blood_glucose=comparison_glucose_days,
            ),
        ),
        warnings=warnings,
    )
