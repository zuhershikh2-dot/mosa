"""Pure integer-accumulation statistics for blood pressure and pulse."""

from collections.abc import Sequence

from app.schemas.analytics_request import BloodPressureReadingInput
from app.schemas.analytics_response import BloodPressureMetricsOutput, IntegerStatisticOutput
from app.analytics._decimal import calculation_context, fixed_two_decimal


def _integer_statistics(values: list[int]) -> IntegerStatisticOutput:
    if not values:
        return IntegerStatisticOutput(reading_count=0, mean=None, minimum=None, maximum=None)

    total = sum(values)
    return IntegerStatisticOutput(
        reading_count=len(values),
        mean=fixed_two_decimal(total, len(values)),
        minimum=min(values),
        maximum=max(values),
    )


def calculate_blood_pressure(
    readings: Sequence[BloodPressureReadingInput],
) -> BloodPressureMetricsOutput:
    """Calculate independent systolic, diastolic, and non-null pulse statistics."""
    with calculation_context():
        systolic = [reading.systolic for reading in readings]
        diastolic = [reading.diastolic for reading in readings]
        pulse = [reading.pulse for reading in readings if reading.pulse is not None]

        return BloodPressureMetricsOutput(
            reading_count=len(readings),
            unit="mmHg",
            systolic=_integer_statistics(systolic),
            diastolic=_integer_statistics(diastolic),
            pulse=_integer_statistics(pulse),
        )
