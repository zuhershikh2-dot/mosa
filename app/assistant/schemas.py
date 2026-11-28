"""Strict, minimized request-scoped assistant contracts."""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, TypeAlias
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, model_validator

MAX_ASSISTANT_FACTS = 10
_REQUEST_ID = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-"
    r"[89aAbB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"
)
_FACT_ID = r"^f_[0-9a-f]{8}$"
_DECIMAL = r"^-?(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,6})?$"
FactId = Annotated[str, StringConstraints(pattern=_FACT_ID, max_length=32)]
DecimalText = Annotated[str, StringConstraints(pattern=_DECIMAL, max_length=20)]
FactUnit = Literal["mmHg", "mg/dL", "mmol/L", "bpm", "%", "days"]
CountMetric = Literal["bp_reading_count", "glucose_reading_count"]
MeasurementMetric = Literal["systolic", "diastolic", "pulse", "blood_glucose"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ConversationIntent(StrEnum):
    """Product intents; direct_query is routed by Laravel, never provider generation."""

    DIRECT_QUERY = "direct_query"
    ANALYTICS_EXPLANATION = "analytics_explanation"
    PERIOD_COMPARISON = "period_comparison"
    DATA_QUALITY = "data_quality"


class ExplanationScope(StrEnum):
    OVERALL = "overall"
    BLOOD_PRESSURE = "blood_pressure"
    BLOOD_GLUCOSE = "blood_glucose"
    TRENDS = "trends"
    DATA_QUALITY = "data_quality"
    MEDICATION_SCHEDULE = "medication_schedule"
    DOSE_ADHERENCE = "dose_adherence"
    MEDICATION_REMINDERS = "medication_reminders"


class AssistantErrorCategory(StrEnum):
    DISABLED = "disabled"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"
    INSUFFICIENT_DATA = "insufficient_data"
    UNSUPPORTED_INPUT = "unsupported_input"


class AssistantStatus(StrEnum):
    COMPLETED = "completed"
    ERROR = "error"


class FactKind(StrEnum):
    COUNT = "reading_count"
    STATISTIC = "statistic"
    TREND = "trend"
    COMPARISON = "comparison"
    QUALITY = "quality"
    LATEST_READING = "latest_reading"
    FINDING = "finding"
    READING_SET = "reading_set"
    READING = "reading"
    MEDICATION_SCHEDULE = "medication_schedule"
    DOSE_OCCURRENCE = "dose_occurrence"
    MEDICATION_REMINDER = "medication_reminder"


GENERATION_FACT_TYPES = frozenset(
    {
        FactKind.COUNT,
        FactKind.STATISTIC,
        FactKind.TREND,
        FactKind.COMPARISON,
        FactKind.QUALITY,
        FactKind.FINDING,
    }
)

DIRECT_CONVERSATION_FACT_TYPES = frozenset(
    {
        FactKind.READING,
        FactKind.READING_SET,
        FactKind.MEDICATION_SCHEDULE,
        FactKind.DOSE_OCCURRENCE,
        FactKind.MEDICATION_REMINDER,
    }
)


class CountValue(StrictModel):
    kind: Literal["count"]
    metric: CountMetric
    value: StrictInt = Field(ge=0, le=1_000_000)


class StatisticValue(StrictModel):
    kind: Literal["statistic"]
    metric: MeasurementMetric
    status: Literal["complete", "partial", "insufficient_data"]
    reading_count: StrictInt = Field(ge=0, le=1_000_000)
    mean: DecimalText | None = None
    minimum: DecimalText | None = None
    maximum: DecimalText | None = None

    @model_validator(mode="after")
    def require_aggregate_sample(self) -> "StatisticValue":
        has_numeric_value = any(value is not None for value in (self.mean, self.minimum, self.maximum))
        if has_numeric_value and self.reading_count < 2:
            raise ValueError("individual observations are not assistant aggregate facts")
        return self


class TrendValue(StrictModel):
    kind: Literal["trend"]
    metric: MeasurementMetric
    status: Literal["complete", "insufficient_data", "not_requested"]
    direction: Literal["increasing", "decreasing", "stable"] | None = None
    delta: DecimalText | None = None
    percent_delta: DecimalText | None = None
    current_count: StrictInt | None = Field(default=None, ge=0, le=1_000_000)
    comparison_count: StrictInt | None = Field(default=None, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def require_aggregate_samples(self) -> "TrendValue":
        has_result = self.direction is not None or self.delta is not None or self.percent_delta is not None
        if has_result and (self.current_count is None or self.current_count < 2
                           or self.comparison_count is None or self.comparison_count < 2):
            raise ValueError("trends require aggregate samples from both periods")
        return self


class ComparisonValue(StrictModel):
    kind: Literal["comparison"]
    metric: MeasurementMetric
    status: Literal["complete", "partial", "insufficient_data"]
    current_value: DecimalText | None = None
    comparison_value: DecimalText | None = None
    delta: DecimalText | None = None
    direction: Literal["increasing", "decreasing", "stable"] | None = None
    current_count: StrictInt | None = Field(default=None, ge=0, le=1_000_000)
    comparison_count: StrictInt | None = Field(default=None, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def require_aggregate_samples(self) -> "ComparisonValue":
        if self.current_value is not None and (self.current_count is None or self.current_count < 2):
            raise ValueError("current comparison values require aggregate samples")
        if self.comparison_value is not None and (
            self.comparison_count is None or self.comparison_count < 2
        ):
            raise ValueError("comparison values require aggregate samples")
        if (self.delta is not None or self.direction is not None) and (
            self.current_count is None or self.current_count < 2
            or self.comparison_count is None or self.comparison_count < 2
        ):
            raise ValueError("comparison deltas require aggregate samples from both periods")
        return self


class QualityValue(StrictModel):
    kind: Literal["quality"]
    fully_missing_days: list[str] = Field(default_factory=list, max_length=90)
    partial_coverage_days: list[str] = Field(default_factory=list, max_length=90)
    warnings: list[Literal["incomplete_current_day", "duplicate_timestamps", "insufficient_data"]] = Field(
        default_factory=list, max_length=20
    )

    @model_validator(mode="after")
    def validate_days(self) -> "QualityValue":
        for days in (self.fully_missing_days, self.partial_coverage_days):
            if len(days) != len(set(days)):
                raise ValueError("quality dates must be unique")
            for day in days:
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) is None:
                    raise ValueError("quality dates must use YYYY-MM-DD")
                date.fromisoformat(day)
        return self


class LatestReadingValue(StrictModel):
    kind: Literal["latest_reading"]
    measurement: Literal["blood_pressure", "blood_glucose"]
    recorded_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", max_length=10)

    @model_validator(mode="after")
    def validate_recorded_date(self) -> "LatestReadingValue":
        date.fromisoformat(self.recorded_date)
        return self


class IndividualReadingValue(StrictModel):
    kind: Literal["reading"]
    measurement: Literal["blood_pressure", "blood_glucose"]
    systolic: StrictInt | None = Field(default=None, ge=1, le=500)
    diastolic: StrictInt | None = Field(default=None, ge=1, le=500)
    pulse: StrictInt | None = Field(default=None, ge=1, le=500)
    glucose_value: DecimalText | None = None
    unit: Literal["mmHg", "mg/dL", "mmol/L"]
    measured_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$", max_length=32)

    @model_validator(mode="after")
    def validate_reading(self) -> "IndividualReadingValue":
        if self.measurement == "blood_pressure":
            if self.systolic is None or self.diastolic is None or self.glucose_value is not None or self.unit != "mmHg":
                raise ValueError("invalid blood pressure reading")
        elif self.glucose_value is None or self.systolic is not None or self.diastolic is not None or self.pulse is not None or self.unit not in {"mg/dL", "mmol/L"}:
            raise ValueError("invalid glucose reading")
        from datetime import datetime
        datetime.fromisoformat(self.measured_at.replace("Z", "+00:00"))
        return self


class ReadingRecord(StrictModel):
    measurement: Literal["blood_pressure", "blood_glucose"]
    systolic: StrictInt | None = Field(default=None, ge=1, le=500)
    diastolic: StrictInt | None = Field(default=None, ge=1, le=500)
    pulse: StrictInt | None = Field(default=None, ge=1, le=500)
    glucose_value: DecimalText | None = None
    unit: Literal["mmHg", "mg/dL", "mmol/L"]
    measured_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$", max_length=32)

    @model_validator(mode="after")
    def validate_measurement(self) -> "ReadingRecord":
        if self.measurement == "blood_pressure":
            valid = self.systolic is not None and self.diastolic is not None and self.glucose_value is None and self.unit == "mmHg"
        else:
            valid = self.glucose_value is not None and self.systolic is None and self.diastolic is None and self.pulse is None and self.unit in {"mg/dL", "mmol/L"}
        if not valid:
            raise ValueError("reading fields do not match measurement")
        from datetime import datetime
        datetime.fromisoformat(self.measured_at.replace("Z", "+00:00"))
        return self


class ReadingSetValue(StrictModel):
    kind: Literal["reading_set"]
    measurement: Literal["blood_pressure", "blood_glucose"]
    readings: list[ReadingRecord] = Field(max_length=10)
    total_count: StrictInt = Field(ge=0, le=1_000_000)
    truncated: bool

    @model_validator(mode="after")
    def validate_count(self) -> "ReadingSetValue":
        if len(self.readings) > self.total_count or self.truncated != (self.total_count > len(self.readings)):
            raise ValueError("reading set count is inconsistent")
        if any(row.measurement != self.measurement for row in self.readings):
            raise ValueError("reading set measurement mismatch")
        return self


class FindingValue(StrictModel):
    kind: Literal["finding"]
    code: Literal[
        "no_readings",
        "data_insufficient",
        "period_complete",
        "comparison_unavailable",
        "latest_reading_unavailable",
        "no_medications", "no_schedules", "no_occurrences_in_period", "no_reminders_in_period", "unavailable",
    ]


class MedicationScheduleValue(StrictModel):
    kind: Literal["medication_schedule"]
    medication_name: str = Field(min_length=1, max_length=200)
    status: Literal["ACTIVE"]
    frequency_type: str = Field(min_length=1, max_length=40)
    frequency_interval: StrictInt | None = Field(default=None, ge=1, le=8760)
    scheduled_times: list[str] = Field(max_length=24)
    scheduled_days: list[str] = Field(max_length=7)
    timezone: str = Field(min_length=1, max_length=64)
    medication_start_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    medication_end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    effective_start_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    effective_end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class DoseOccurrenceValue(StrictModel):
    kind: Literal["dose_occurrence"]
    medication_name: str | None = Field(default=None, min_length=1, max_length=200)
    scheduled_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    timezone: str = Field(min_length=1, max_length=64)
    status: Literal["SCHEDULED", "DUE", "MISSED", "TAKEN", "TAKEN_LATE", "SKIPPED"]
    actual_intake_at: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    taken_recorded_at: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    skipped_at: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    missed_at: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class MedicationReminderValue(StrictModel):
    kind: Literal["medication_reminder"]
    reminder_type: Literal["BEFORE_DOSE", "DOSE_DUE", "DOSE_MISSED"]
    reminder_status: Literal["PENDING", "SENT", "FAILED", "EXHAUSTED", "SUPPRESSED"]
    scheduled_for: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    sent_at: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    related_occurrence_status: Literal["SCHEDULED", "DUE", "MISSED", "TAKEN", "TAKEN_LATE", "SKIPPED"] | None = None


FactValue: TypeAlias = Annotated[
    CountValue | StatisticValue | TrendValue | ComparisonValue | QualityValue | LatestReadingValue | IndividualReadingValue | ReadingSetValue | FindingValue | MedicationScheduleValue | DoseOccurrenceValue | MedicationReminderValue,
    Field(discriminator="kind"),
]


class AssistantFact(StrictModel):
    """Laravel builds facts from authorized AI-03 output; Python validates shape only.

    Fact IDs are request-scoped and do not prove origin or clinical correctness.
    """

    fact_id: FactId
    # FastAPI parses JSON into Python values before validation. Permit enum
    # values as strings for this wire field while keeping the model strict.
    fact_type: FactKind = Field(strict=False)
    value: FactValue
    unit: FactUnit | None = None

    @model_validator(mode="after")
    def type_matches_value(self) -> "AssistantFact":
        expected = {
            FactKind.COUNT: "count",
            FactKind.STATISTIC: "statistic",
            FactKind.TREND: "trend",
            FactKind.COMPARISON: "comparison",
            FactKind.QUALITY: "quality",
            FactKind.LATEST_READING: "latest_reading",
            FactKind.FINDING: "finding",
            FactKind.READING_SET: "reading_set",
            FactKind.READING: "reading",
            FactKind.MEDICATION_SCHEDULE: "medication_schedule",
            FactKind.DOSE_OCCURRENCE: "dose_occurrence",
            FactKind.MEDICATION_REMINDER: "medication_reminder",
        }[self.fact_type]
        if self.value.kind != expected:
            raise ValueError("fact_type must match the structured value")
        has_numeric_value = (
            isinstance(self.value, StatisticValue)
            and any(value is not None for value in (self.value.mean, self.value.minimum, self.value.maximum))
        ) or (
            isinstance(self.value, TrendValue)
            and (self.value.delta is not None or self.value.percent_delta is not None)
        ) or (
            isinstance(self.value, ComparisonValue)
            and any(
                value is not None
                for value in (self.value.current_value, self.value.comparison_value, self.value.delta)
            )
        )
        if has_numeric_value and self.unit is None:
            raise ValueError("numeric facts require a unit")
        return self


class AssistantContext(StrictModel):
    period: Literal["7d", "30d", "90d", "custom"] | None = None
    timezone: str | None = Field(default=None, min_length=1, max_length=64)
    as_of: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", max_length=10)
    start_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", max_length=10)
    end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", max_length=10)

    @model_validator(mode="after")
    def validate_calendar_context(self) -> "AssistantContext":
        if self.timezone is not None:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError("timezone must be an available IANA zone") from exc
        if self.as_of is not None:
            date.fromisoformat(self.as_of)
        if (self.start_date is None) != (self.end_date is None):
            raise ValueError("context dates must be supplied together")
        if self.start_date is not None:
            date.fromisoformat(self.start_date); date.fromisoformat(self.end_date)
            if self.end_date < self.start_date:
                raise ValueError("context date range is invalid")
        return self


class AssistantRequestBase(StrictModel):
    request_id: str = Field(pattern=_REQUEST_ID.pattern, max_length=36)
    language: Literal["ar"] = "ar"
    context: AssistantContext = Field(default_factory=AssistantContext)
    facts: list[AssistantFact] = Field(max_length=MAX_ASSISTANT_FACTS)

    @model_validator(mode="after")
    def unique_request_fact_ids(self) -> "AssistantRequestBase":
        identifiers = [fact.fact_id for fact in self.facts]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("fact IDs must be unique within a request")
        return self


class SummaryRequest(AssistantRequestBase):
    request_type: Literal["summary"]


class DetailedExplanationRequest(AssistantRequestBase):
    request_type: Literal["detailed_explanation"]
    # FastAPI validates JSON-decoded Python values; accept the enum's wire string
    # while retaining the closed enum allowlist.
    scope: ExplanationScope = Field(strict=False)


class ConversationRequest(AssistantRequestBase):
    request_type: Literal["conversation"]
    intent: ConversationIntent = Field(strict=False)
    scope: ExplanationScope = Field(strict=False)
    question: str | None = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def require_direct_question(self) -> "ConversationRequest":
        if self.intent is ConversationIntent.DIRECT_QUERY and self.question is None:
            raise ValueError("direct queries require the original question")
        if self.intent is not ConversationIntent.DIRECT_QUERY and self.question is not None:
            raise ValueError("questions are only accepted for direct queries")
        return self


class AssistantPlanRequest(StrictModel):
    request_id: str = Field(pattern=_REQUEST_ID.pattern, max_length=36)
    question: str = Field(min_length=1, max_length=1000)
    context: AssistantContext


class AssistantQueryPlan(StrictModel):
    status: Literal["planned", "ambiguous", "unsupported"]
    query_type: Literal["latest_reading", "period_readings", "statistics", "medication_list", "medication_schedule", "dose_occurrence_history", "upcoming_occurrences", "medication_reminder_status"] | None = None
    metric: Literal["blood_pressure", "blood_glucose"] | None = None
    start_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    end_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")

    @model_validator(mode="after")
    def validate_plan(self) -> "AssistantQueryPlan":
        if self.status == "planned":
            if self.query_type is None or ((self.start_date is None) != (self.end_date is None)):
                raise ValueError("planned query requires type and paired dates")
            health_query = self.query_type in {"latest_reading", "period_readings", "statistics"}
            if health_query != (self.metric is not None):
                raise ValueError("health queries require a metric and medication queries forbid it")
            if self.start_date and self.end_date:
                start, end = date.fromisoformat(self.start_date), date.fromisoformat(self.end_date)
                if end < start or (end - start).days > 89:
                    raise ValueError("invalid date range")
        elif any(value is not None for value in (self.query_type, self.metric, self.start_date, self.end_date)):
            raise ValueError("non-planned responses cannot contain retrieval details")
        return self


AssistantRequest: TypeAlias = Annotated[
    SummaryRequest | DetailedExplanationRequest | ConversationRequest,
    Field(discriminator="request_type"),
]


class GeneratedExplanation(StrictModel):
    explanation: str = Field(min_length=1, max_length=8_000)
    referenced_fact_ids: list[FactId] = Field(min_length=1, max_length=MAX_ASSISTANT_FACTS)

    @model_validator(mode="after")
    def unique_references(self) -> "GeneratedExplanation":
        if len(self.referenced_fact_ids) != len(set(self.referenced_fact_ids)):
            raise ValueError("fact references must be unique")
        if not self.explanation.strip():
            raise ValueError("explanation must not be blank")
        return self


class AssistantResponse(StrictModel):
    request_id: str = Field(pattern=_REQUEST_ID.pattern, max_length=36)
    status: AssistantStatus
    language: Literal["ar"] = "ar"
    facts: list[AssistantFact] = Field(default_factory=list, max_length=MAX_ASSISTANT_FACTS)
    explanation: str | None = Field(default=None, min_length=1, max_length=8_000)
    referenced_fact_ids: list[FactId] = Field(default_factory=list, max_length=MAX_ASSISTANT_FACTS)
    error_category: AssistantErrorCategory | None = None

    @model_validator(mode="after")
    def validate_response_state(self) -> "AssistantResponse":
        if self.status is AssistantStatus.COMPLETED:
            if self.explanation is None or not self.referenced_fact_ids or self.error_category is not None:
                raise ValueError("completed responses require an explanation and no error")
            if len(self.referenced_fact_ids) != len(set(self.referenced_fact_ids)):
                raise ValueError("fact references must be unique")
            allowed = {fact.fact_id for fact in self.facts}
            if len(allowed) != len(self.facts) or any(
                fact_id not in allowed for fact_id in self.referenced_fact_ids
            ):
                raise ValueError("response references a fact outside this request")
        elif self.facts or self.explanation is not None or self.referenced_fact_ids or self.error_category is None:
            raise ValueError("error responses require only a safe error category")
        return self
