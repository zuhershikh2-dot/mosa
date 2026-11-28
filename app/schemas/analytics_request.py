"""Strict request schemas for the deterministic analytics contract."""

import re
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

UTC = timezone.utc
MAX_ANALYSIS_LOCAL_DAYS = 365
_DECIMAL_STRING = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z"
)


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _valid_local_instants(value: datetime, zone: ZoneInfo) -> list[datetime]:
    """Return UTC instants that round-trip to an existing local wall time."""
    instants: set[datetime] = set()
    for fold in (0, 1):
        candidate = value.replace(tzinfo=zone, fold=fold)
        instant = candidate.astimezone(UTC)
        if instant.astimezone(zone).replace(tzinfo=None) == value:
            instants.add(instant)
    return sorted(instants)


def _require_iso_timestamp(value: object) -> object:
    if not isinstance(value, str):
        raise ValueError("timestamp must be an ISO 8601 string")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("timestamp must be an ISO 8601 string") from exc
    return value


def local_midnight_utc(day: date, zone: ZoneInfo) -> datetime:
    """Resolve a local-date boundary explicitly, including folds, gaps and skips."""
    midnight = datetime.combine(day, time.min)
    valid = _valid_local_instants(midnight, zone)
    if valid:
        # A normal time produces one instant; an ambiguous time produces two.
        return valid[0]

    # For a forward gap, fold=0 uses the pre-transition offset. Search the
    # corresponding UTC gap for the first instant whose local date is this
    # date or later. If the whole date was skipped, that is the next date's
    # first instant and is shared with its boundary.
    before_offset = midnight.replace(tzinfo=zone, fold=0).utcoffset()
    after_offset = midnight.replace(tzinfo=zone, fold=1).utcoffset()
    if before_offset is None or after_offset is None or after_offset <= before_offset:
        raise ValueError("could not resolve local date boundary")
    upper = midnight.replace(tzinfo=zone, fold=0).astimezone(UTC)
    lower = upper - (after_offset - before_offset)

    def is_on_or_after_target(instant: datetime) -> bool:
        return instant.astimezone(zone).date() >= day

    if is_on_or_after_target(lower):
        return lower
    if not is_on_or_after_target(upper):
        raise ValueError("could not resolve local date boundary")

    # Binary-search the representable datetime timeline to microsecond
    # precision. No implicit fold/gap choice or fixed-offset fallback is used.
    span = upper - lower
    span_us = ((span.days * 24 * 60 * 60 + span.seconds) * 1_000_000) + span.microseconds
    low_us, high_us = 0, span_us
    while high_us - low_us > 1:
        mid_us = (low_us + high_us) // 2
        point = lower + timedelta(microseconds=mid_us)
        if is_on_or_after_target(point):
            high_us = mid_us
        else:
            low_us = mid_us
    return lower + timedelta(microseconds=high_us)


class MeasurementReadingInput(StrictInput):
    measured_at: AwareDatetime

    @field_validator("measured_at", mode="before")
    @classmethod
    def require_iso_timestamp(cls, value: object) -> object:
        return _require_iso_timestamp(value)

    @field_validator("measured_at")
    @classmethod
    def normalize_measured_at_to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


class BloodPressureReadingInput(MeasurementReadingInput):
    systolic: StrictInt = Field(ge=1, le=65_535)
    diastolic: StrictInt = Field(ge=1, le=65_535)
    pulse: StrictInt | None = Field(default=None, ge=1, le=65_535)
    unit: Literal["mmHg"]


class BloodGlucoseReadingInput(MeasurementReadingInput):
    value: Decimal = Field(strict=True, gt=Decimal("0"), max_digits=8, decimal_places=3)
    unit: Literal["mg/dL", "mmol/L"]
    context: Literal["fasting", "after_meal", "random", "unspecified"]

    @field_validator("value", mode="before")
    @classmethod
    def parse_decimal_string(cls, value: object) -> Decimal:
        if not isinstance(value, str) or _DECIMAL_STRING.fullmatch(value) is None:
            raise ValueError("value must be sent as a decimal string")
        try:
            parsed = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("value must be a valid decimal string") from exc
        if not parsed.is_finite():
            raise ValueError("value must be a finite decimal")
        return parsed


class MeasurementSetInput(StrictInput):
    blood_pressure_readings: list[BloodPressureReadingInput]
    blood_glucose_readings: list[BloodGlucoseReadingInput]


class UtcWindowInput(StrictInput):
    start_utc: AwareDatetime
    end_utc: AwareDatetime

    @field_validator("start_utc", "end_utc", mode="before")
    @classmethod
    def require_iso_boundaries(cls, value: object) -> object:
        return _require_iso_timestamp(value)

    @field_validator("start_utc", "end_utc")
    @classmethod
    def require_and_normalize_utc(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("window boundaries must be expressed in UTC")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_positive_duration(self):
        if self.end_utc <= self.start_utc:
            raise ValueError("window end must be after window start")
        return self


class AnalysisPeriodInput(StrictInput):
    period: Literal["7d", "30d", "90d", "custom"]
    timezone: str
    start_date: date | None = None
    end_date: date | None = None
    current_window: UtcWindowInput
    comparison_window: UtcWindowInput | None = None

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def require_calendar_date_string(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
            raise ValueError("custom dates must use YYYY-MM-DD format")
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("custom dates must be valid calendar dates") from exc

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be an available IANA zone") from exc
        return value

    @model_validator(mode="after")
    def validate_dates(self):
        both_dates = self.start_date is not None and self.end_date is not None
        if self.period == "custom":
            if not both_dates:
                raise ValueError("custom periods require start_date and end_date")
            if self.end_date < self.start_date:
                raise ValueError("end_date must be on or after start_date")
        elif self.start_date is not None or self.end_date is not None:
            raise ValueError("preset periods do not accept custom dates")
        return self


class AnalyticsRequestInput(StrictInput):
    contract_version: Literal["1"]
    request_id: UUID
    as_of: AwareDatetime
    analysis_period: AnalysisPeriodInput
    current_readings: MeasurementSetInput
    comparison_readings: MeasurementSetInput | None = None

    @field_validator("as_of", mode="before")
    @classmethod
    def require_iso_as_of(cls, value: object) -> object:
        return _require_iso_timestamp(value)

    @field_validator("as_of")
    @classmethod
    def require_utc_as_of(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("as_of must be expressed in UTC")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_period_windows_and_span(self):
        period = self.analysis_period
        zone = ZoneInfo(period.timezone)
        local_as_of = self.as_of.astimezone(zone)

        if period.period == "custom":
            start_date = period.start_date
            end_date = period.end_date
            if start_date is None or end_date is None:
                raise ValueError("custom periods require start_date and end_date")
            if start_date > local_as_of.date():
                raise ValueError("custom period cannot start after the local as_of date")
        else:
            days = int(period.period.removesuffix("d"))
            end_date = local_as_of.date()
            try:
                start_date = end_date - timedelta(days=days - 1)
            except OverflowError as exc:
                raise ValueError("period dates are outside the supported range") from exc

        try:
            current_start = local_midnight_utc(start_date, zone)
            nominal_end = local_midnight_utc(end_date + timedelta(days=1), zone)
        except (OverflowError, ValueError) as exc:
            raise ValueError("period boundary could not be resolved") from exc
        current_end = min(nominal_end, self.as_of.astimezone(UTC))
        if current_end <= current_start:
            raise ValueError("current period must have positive elapsed duration")
        if (period.current_window.start_utc, period.current_window.end_utc) != (current_start, current_end):
            raise ValueError("current UTC window does not match period, timezone, and as_of")

        if (period.comparison_window is None) != (self.comparison_readings is None):
            raise ValueError("comparison window and comparison readings must be supplied together")

        comparison = period.comparison_window
        windows = [period.current_window]
        if comparison is not None:
            if comparison.end_utc > current_start:
                raise ValueError("comparison window must precede current without overlap")
            if current_end < nominal_end:
                elapsed = current_end - current_start
                expected_comparison_end = current_start
                expected_comparison_start = expected_comparison_end - elapsed
            else:
                day_count = (end_date - start_date).days + 1
                try:
                    expected_comparison_start = local_midnight_utc(
                        start_date - timedelta(days=day_count), zone
                    )
                except (OverflowError, ValueError) as exc:
                    raise ValueError("comparison period boundary could not be resolved") from exc
                expected_comparison_end = current_start
            if (comparison.start_utc, comparison.end_utc) != (
                expected_comparison_start,
                expected_comparison_end,
            ):
                raise ValueError("comparison UTC window does not match the current period rules")
            windows.append(comparison)

        self._validate_supported_span(windows, zone)
        return self

    @staticmethod
    def _validate_supported_span(windows: list[UtcWindowInput], zone: ZoneInfo) -> None:
        start = min(window.start_utc for window in windows)
        end = max(window.end_utc for window in windows)
        first_day = start.astimezone(zone).date()
        last_day = end.astimezone(zone).date()
        covered_days = 0
        day = first_day
        while day <= last_day:
            try:
                day_start = local_midnight_utc(day, zone)
                day_end = local_midnight_utc(day + timedelta(days=1), zone)
            except (OverflowError, ValueError) as exc:
                raise ValueError("analysis span could not be resolved") from exc
            if max(start, day_start) < min(end, day_end):
                covered_days += 1
                if covered_days > MAX_ANALYSIS_LOCAL_DAYS:
                    raise ValueError("analysis span exceeds the supported local date limit")
            if day == date.max:
                break
            day += timedelta(days=1)
