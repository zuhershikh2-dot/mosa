"""Typed Pydantic response models for the analytics contract."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

DecimalString = Annotated[str, StringConstraints(pattern=r"^-?[0-9]+\.[0-9]{2}$")]
StatisticDecimalString = Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]{2}$")]
Status = Literal["complete", "partial", "insufficient_data"]
TrendStatus = Literal["not_requested", "complete", "insufficient_data"]
Coverage = Literal["complete_day", "partial_current_day", "partial_coverage_day"]


class StrictOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class WindowOutput(StrictOutput):
    start_utc: AwareDatetime
    end_utc: AwareDatetime

    @field_validator("start_utc", "end_utc")
    @classmethod
    def require_utc_boundary(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("response window boundaries must be UTC")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_positive_duration(self):
        if self.end_utc <= self.start_utc:
            raise ValueError("response window must have positive duration")
        return self


class AnalysisOutput(StrictOutput):
    period: Literal["7d", "30d", "90d", "custom"]
    timezone: str
    as_of: AwareDatetime
    current_window: WindowOutput
    comparison_window: WindowOutput | None

    @field_validator("as_of")
    @classmethod
    def require_utc_as_of(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("response as_of must be UTC")
        return value.astimezone(timezone.utc)


class IntegerStatisticOutput(StrictOutput):
    reading_count: int = Field(ge=0)
    mean: StatisticDecimalString | None
    minimum: int | None = Field(ge=1, le=65_535)
    maximum: int | None = Field(ge=1, le=65_535)


class BloodPressureMetricsOutput(StrictOutput):
    reading_count: int = Field(ge=0)
    unit: Literal["mmHg"]
    systolic: IntegerStatisticOutput
    diastolic: IntegerStatisticOutput
    pulse: IntegerStatisticOutput


class GlucoseStatisticOutput(StrictOutput):
    reading_count: int = Field(ge=0)
    mean: StatisticDecimalString | None
    minimum: StatisticDecimalString | None
    maximum: StatisticDecimalString | None


class GlucoseContextsOutput(StrictOutput):
    fasting: GlucoseStatisticOutput
    after_meal: GlucoseStatisticOutput
    random: GlucoseStatisticOutput
    unspecified: GlucoseStatisticOutput


class BloodGlucoseMetricsOutput(StrictOutput):
    reading_count: int = Field(ge=0)
    unit: Literal["mmol/L"]
    mean: StatisticDecimalString | None
    minimum: StatisticDecimalString | None
    maximum: StatisticDecimalString | None
    by_context: GlucoseContextsOutput


class MetricsOutput(StrictOutput):
    blood_pressure: BloodPressureMetricsOutput
    blood_glucose: BloodGlucoseMetricsOutput


class BloodPressureDayOutput(StrictOutput):
    date: date
    reading_count: int = Field(ge=0)
    systolic_mean: StatisticDecimalString | None
    diastolic_mean: StatisticDecimalString | None
    coverage: Coverage


class BloodGlucoseDayOutput(StrictOutput):
    date: date
    reading_count: int = Field(ge=0)
    mean: StatisticDecimalString | None
    coverage: Coverage


class TimeSeriesOutput(StrictOutput):
    blood_pressure: list[BloodPressureDayOutput]
    blood_glucose: list[BloodGlucoseDayOutput]


class TrendOutput(StrictOutput):
    status: TrendStatus
    delta: DecimalString | None
    percent_delta: DecimalString | None
    direction: Literal["higher", "lower", "unchanged"] | None

    @model_validator(mode="after")
    def validate_status_fields(self):
        if self.status != "complete" and any(
            value is not None for value in (self.delta, self.percent_delta, self.direction)
        ):
            raise ValueError("non-complete trends must have null result fields")
        if self.status == "complete" and (self.delta is None or self.direction is None):
            raise ValueError("complete trends require delta and direction")
        return self


class TrendsOutput(StrictOutput):
    systolic: TrendOutput
    diastolic: TrendOutput
    pulse: TrendOutput
    blood_glucose: TrendOutput


class MeasurementCountsOutput(StrictOutput):
    blood_pressure: int = Field(ge=0)
    blood_glucose: int = Field(ge=0)


class WindowCountsOutput(StrictOutput):
    current: MeasurementCountsOutput
    comparison: MeasurementCountsOutput


class NullPulseCountOutput(StrictOutput):
    current: int = Field(ge=0)
    comparison: int = Field(ge=0)


class ExcludedMeasurementOutput(StrictOutput):
    after_as_of: int = Field(ge=0)
    outside_window: int = Field(ge=0)


class ExcludedCountsOutput(StrictOutput):
    blood_pressure: ExcludedMeasurementOutput
    blood_glucose: ExcludedMeasurementOutput


class WindowExcludedOutput(StrictOutput):
    current: ExcludedCountsOutput
    comparison: ExcludedCountsOutput


class DuplicateCountsOutput(StrictOutput):
    blood_pressure: int = Field(ge=0)
    blood_glucose: int = Field(ge=0)


class WindowDuplicateCountsOutput(StrictOutput):
    current: DuplicateCountsOutput
    comparison: DuplicateCountsOutput


class IncompleteCurrentDayOutput(StrictOutput):
    date: date
    cutoff_utc: AwareDatetime
    blood_pressure_readings: int = Field(ge=0)
    blood_glucose_readings: int = Field(ge=0)

    @field_validator("cutoff_utc")
    @classmethod
    def require_utc_cutoff(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("incomplete-day cutoff must be UTC")
        return value.astimezone(timezone.utc)


class MeasurementDayCoverageOutput(StrictOutput):
    fully_missing_days: list[date]
    partial_coverage_days: list[date]


class WindowDayCoverageOutput(StrictOutput):
    blood_pressure: MeasurementDayCoverageOutput
    blood_glucose: MeasurementDayCoverageOutput


class DayCoverageOutput(StrictOutput):
    current: WindowDayCoverageOutput
    comparison: WindowDayCoverageOutput


class DataQualityOutput(StrictOutput):
    received: WindowCountsOutput
    included: WindowCountsOutput
    excluded: WindowExcludedOutput
    duplicate_timestamp_groups: WindowDuplicateCountsOutput
    duplicate_excess_readings: WindowDuplicateCountsOutput
    null_pulse_count: NullPulseCountOutput
    incomplete_current_day: IncompleteCurrentDayOutput | None
    day_coverage: DayCoverageOutput
    warnings: list[str]


class AnalyticsResponseOutput(StrictOutput):
    contract_version: Literal["1"]
    algorithm_version: str = Field(min_length=1)
    request_id: UUID
    status: Status
    analysis: AnalysisOutput
    summary: StrictOutputStatus
    metrics: MetricsOutput
    time_series: TimeSeriesOutput
    trends: TrendsOutput
    data_quality: DataQualityOutput
    limitations: list[str]


class StrictOutputStatus(StrictOutput):
    blood_pressure: Status
    blood_glucose: Status
