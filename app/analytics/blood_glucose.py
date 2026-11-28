"""Pure Decimal statistics for canonical mmol/L blood glucose output."""

from collections.abc import Sequence
from decimal import Decimal

from app.analytics._decimal import calculation_context, fixed_two_decimal
from app.schemas.analytics_request import BloodGlucoseReadingInput
from app.schemas.analytics_response import (
    BloodGlucoseMetricsOutput,
    GlucoseContextsOutput,
    GlucoseStatisticOutput,
)

GLUCOSE_CONVERSION = Decimal("0.0555")
CANONICAL_GLUCOSE_UNIT = "mmol/L"
_CONTEXTS = ("fasting", "after_meal", "random", "unspecified")


def _normalize_to_mmol_l(reading: BloodGlucoseReadingInput) -> Decimal:
    if reading.unit == "mg/dL":
        return reading.value * GLUCOSE_CONVERSION
    return reading.value


def _decimal_statistics(values: list[Decimal]) -> GlucoseStatisticOutput:
    if not values:
        return GlucoseStatisticOutput(reading_count=0, mean=None, minimum=None, maximum=None)

    total = sum(values, Decimal("0"))
    return GlucoseStatisticOutput(
        reading_count=len(values),
        mean=fixed_two_decimal(total, len(values)),
        minimum=fixed_two_decimal(min(values)),
        maximum=fixed_two_decimal(max(values)),
    )


def calculate_blood_glucose(
    readings: Sequence[BloodGlucoseReadingInput],
) -> BloodGlucoseMetricsOutput:
    """Normalize validated readings, then calculate overall and by-context stats."""
    # Converted inputs have at most 12 significant digits (8 input digits
    # times the 4-digit coefficient); summing 10,000 values adds at most four
    # digits, so 16 digits suffice for exact conversion and summation. The
    # 30-digit context also safely covers means: normalized means are < 10^5;
    # with a 10^-7 input scale and denominator <= 10,000, the closest non-tie
    # can be only 1/(2*100*10^7*10,000) = 5e-14 from a half-cent. A 30-digit
    # division has absolute error below 5e-26 over this range, and exact ties
    # are finite two-decimal values representable exactly at this precision.
    # Thus division cannot cross a half-cent boundary before final quantize.
    with calculation_context():
        overall_values: list[Decimal] = []
        context_values: dict[str, list[Decimal]] = {context: [] for context in _CONTEXTS}

        for reading in readings:
            normalized = _normalize_to_mmol_l(reading)
            overall_values.append(normalized)
            context_values[reading.context].append(normalized)

        by_context = GlucoseContextsOutput(
            **{
                context: _decimal_statistics(context_values[context])
                for context in _CONTEXTS
            }
        )
        overall = _decimal_statistics(overall_values)

        return BloodGlucoseMetricsOutput(
            reading_count=overall.reading_count,
            unit=CANONICAL_GLUCOSE_UNIT,
            mean=overall.mean,
            minimum=overall.minimum,
            maximum=overall.maximum,
            by_context=by_context,
        )
