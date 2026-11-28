"""Application-level orchestration for the deterministic analytics contract."""

from __future__ import annotations

import subprocess
import sys
from datetime import timezone
from pathlib import Path

from app.analytics.blood_glucose import calculate_blood_glucose
from app.analytics.blood_pressure import calculate_blood_pressure
from app.analytics.data_quality import calculate_data_quality
from app.analytics.time_series import calculate_time_series
from app.analytics.trends import calculate_trends
from app.schemas.analytics_request import AnalyticsRequestInput
from app.schemas.analytics_response import (
    AnalysisOutput,
    AnalyticsResponseOutput,
    MetricsOutput,
    Status,
    StrictOutputStatus,
    WindowOutput,
)

UTC = timezone.utc
COMPUTATION_TIMEOUT_SECONDS = 10.0
CONTRACT_VERSION = "1"
ALGORITHM_VERSION = "1.0.0"
SAFE_TIMEOUT_MESSAGE = "The request could not be processed."
LIMITATIONS = [
    "This response summarizes supplied measurements and does not diagnose or recommend treatment."
]


class AnalyticsComputationTimeout(Exception):
    """Raised when the isolated analytics calculation exceeds its deadline."""


def calculate_analytics(request: AnalyticsRequestInput) -> AnalyticsResponseOutput:
    """Orchestrate all existing calculators without HTTP or persistence concerns."""
    current_window = request.analysis_period.current_window
    current_start = current_window.start_utc.astimezone(UTC)
    current_end = current_window.end_utc.astimezone(UTC)
    as_of = request.as_of.astimezone(UTC)

    pressure_readings = [
        reading
        for reading in request.current_readings.blood_pressure_readings
        if current_start <= reading.measured_at.astimezone(UTC) < current_end
        and reading.measured_at.astimezone(UTC) <= as_of
    ]
    glucose_readings = [
        reading
        for reading in request.current_readings.blood_glucose_readings
        if current_start <= reading.measured_at.astimezone(UTC) < current_end
        and reading.measured_at.astimezone(UTC) <= as_of
    ]

    blood_pressure = calculate_blood_pressure(pressure_readings)
    blood_glucose = calculate_blood_glucose(glucose_readings)
    time_series = calculate_time_series(request)
    data_quality = calculate_data_quality(request)
    trends = calculate_trends(request)

    pressure_status = _category_status(
        has_current_readings=bool(pressure_readings),
        trends_requested=request.analysis_period.comparison_window is not None,
        required_trends_complete=(
            trends.systolic.status == "complete"
            and trends.diastolic.status == "complete"
        ),
    )
    glucose_status = _category_status(
        has_current_readings=bool(glucose_readings),
        trends_requested=request.analysis_period.comparison_window is not None,
        required_trends_complete=trends.blood_glucose.status == "complete",
    )
    overall_status = _overall_status(pressure_status, glucose_status)

    comparison = request.analysis_period.comparison_window
    return AnalyticsResponseOutput(
        contract_version=CONTRACT_VERSION,
        algorithm_version=ALGORITHM_VERSION,
        request_id=request.request_id,
        status=overall_status,
        analysis=AnalysisOutput(
            period=request.analysis_period.period,
            timezone=request.analysis_period.timezone,
            as_of=as_of,
            current_window=WindowOutput(
                start_utc=current_start,
                end_utc=current_end,
            ),
            comparison_window=(
                WindowOutput(
                    start_utc=comparison.start_utc.astimezone(UTC),
                    end_utc=comparison.end_utc.astimezone(UTC),
                )
                if comparison is not None
                else None
            ),
        ),
        summary=StrictOutputStatus(
            blood_pressure=pressure_status,
            blood_glucose=glucose_status,
        ),
        metrics=MetricsOutput(
            blood_pressure=blood_pressure,
            blood_glucose=blood_glucose,
        ),
        time_series=time_series,
        trends=trends,
        data_quality=data_quality,
        limitations=LIMITATIONS.copy(),
    )


def _category_status(
    *, has_current_readings: bool, trends_requested: bool, required_trends_complete: bool
) -> Status:
    if not has_current_readings:
        return "insufficient_data"
    if trends_requested and not required_trends_complete:
        return "partial"
    return "complete"


def _overall_status(pressure: Status, glucose: Status) -> Status:
    if pressure == glucose == "complete":
        return "complete"
    if pressure == glucose == "insufficient_data":
        return "insufficient_data"
    return "partial"


def calculate_analytics_with_timeout(
    request: AnalyticsRequestInput,
    *,
    timeout_seconds: float = COMPUTATION_TIMEOUT_SECONDS,
) -> AnalyticsResponseOutput:
    """Run analytics in a killable subprocess with bounded timeout cleanup."""
    service_root = Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "app.analytics.worker"],
            input=request.model_dump_json().encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=service_root,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise AnalyticsComputationTimeout from None
    if completed.returncode != 0:
        raise RuntimeError("analytics worker failed")
    try:
        return AnalyticsResponseOutput.model_validate_json(completed.stdout)
    except Exception:
        raise RuntimeError("analytics worker failed") from None


