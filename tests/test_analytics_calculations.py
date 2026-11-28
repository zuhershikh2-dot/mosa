import ast
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, localcontext
from pathlib import Path

import pytest

from app.analytics._decimal import fixed_two_decimal
from app.analytics.blood_glucose import (
    GLUCOSE_CONVERSION,
    _normalize_to_mmol_l,
    calculate_blood_glucose,
)
from app.analytics.blood_pressure import calculate_blood_pressure
from app.analytics._decimal import calculation_context
from app.schemas.analytics_request import BloodGlucoseReadingInput, BloodPressureReadingInput

UTC = timezone.utc
MEASURED_AT = "2026-11-22T08:00:00Z"


def pressure(systolic: int = 120, diastolic: int = 80, pulse: int | None = None):
    return BloodPressureReadingInput.model_validate(
        {
            "measured_at": MEASURED_AT,
            "systolic": systolic,
            "diastolic": diastolic,
            "pulse": pulse,
            "unit": "mmHg",
        }
    )


def glucose(value: str, unit: str = "mmol/L", context: str = "unspecified"):
    return BloodGlucoseReadingInput.model_validate(
        {
            "measured_at": MEASURED_AT,
            "value": value,
            "unit": unit,
            "context": context,
        }
    )


def exact_cents(numerator: int, denominator: int) -> str:
    """Independent integer/remainder oracle for a rational value in units."""
    quotient, remainder = divmod(numerator * 100, denominator)
    twice_remainder = remainder * 2
    if twice_remainder > denominator or (twice_remainder == denominator and quotient % 2):
        quotient += 1
    return f"{quotient // 100}.{quotient % 100:02d}"


def test_blood_pressure_empty_statistics():
    result = calculate_blood_pressure([])

    assert result.reading_count == 0
    for metric in (result.systolic, result.diastolic, result.pulse):
        assert metric.reading_count == 0
        assert metric.mean is None
        assert metric.minimum is None
        assert metric.maximum is None


def test_blood_pressure_single_reading():
    result = calculate_blood_pressure([pressure(121, 79, 64)])

    assert result.reading_count == 1
    assert result.systolic.model_dump() == {
        "reading_count": 1, "mean": "121.00", "minimum": 121, "maximum": 121
    }
    assert result.diastolic.mean == "79.00"
    assert result.pulse.mean == "64.00"


def test_blood_pressure_statistics_are_independent_and_ignore_null_pulse():
    readings = [pressure(120, 78, 60), pressure(124, 82), pressure(126, 80, 72)]

    result = calculate_blood_pressure(readings)

    assert result.reading_count == 3
    assert result.systolic.model_dump() == {
        "reading_count": 3, "mean": "123.33", "minimum": 120, "maximum": 126
    }
    assert result.diastolic.model_dump() == {
        "reading_count": 3, "mean": "80.00", "minimum": 78, "maximum": 82
    }
    assert result.pulse.model_dump() == {
        "reading_count": 2, "mean": "66.00", "minimum": 60, "maximum": 72
    }
    assert readings[1].pulse is None


def test_all_null_pulse_values_return_empty_pulse_statistics():
    result = calculate_blood_pressure([pressure(120, 80), pressure(122, 82)])

    assert result.systolic.reading_count == 2
    assert result.diastolic.reading_count == 2
    assert result.pulse.model_dump() == {
        "reading_count": 0, "mean": None, "minimum": None, "maximum": None
    }


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        ([1] * 199 + [2], "1.00"),  # 1.005: even lower cent
        ([1] * 197 + [2] * 3, "1.02"),  # 1.015: even upper cent
    ],
)
def test_blood_pressure_mean_uses_half_even(readings, expected):
    result = calculate_blood_pressure([pressure(value, value) for value in readings])

    assert result.systolic.mean == expected
    assert result.diastolic.mean == expected


def test_blood_pressure_exact_integer_accumulation_at_maximum_array_count():
    reading = pressure(65_535, 65_535)
    result = calculate_blood_pressure([reading] * 10_000)

    assert result.reading_count == 10_000
    assert result.systolic.mean == "65535.00"
    assert result.systolic.minimum == result.systolic.maximum == 65_535
    assert result.diastolic.mean == "65535.00"


def test_blood_glucose_empty_statistics_and_contexts():
    result = calculate_blood_glucose([])

    assert result.reading_count == 0
    assert result.unit == "mmol/L"
    assert result.mean is None
    assert result.minimum is None
    assert result.maximum is None
    for context in ("fasting", "after_meal", "random", "unspecified"):
        assert getattr(result.by_context, context).model_dump() == {
            "reading_count": 0, "mean": None, "minimum": None, "maximum": None
        }


def test_blood_glucose_single_and_multiple_mmol_readings():
    single = calculate_blood_glucose([glucose("5.275", context="fasting")])
    assert single.mean == "5.28"
    assert single.minimum == single.maximum == "5.28"

    multiple = calculate_blood_glucose([glucose("5.275"), glucose("6.125")])
    assert multiple.reading_count == 2
    assert multiple.mean == "5.70"
    assert multiple.minimum == "5.28"
    assert multiple.maximum == "6.12"


def test_mg_dl_conversion_uses_exact_approved_decimal_coefficient():
    assert GLUCOSE_CONVERSION == Decimal("0.0555")
    converted = calculate_blood_glucose([glucose("100.000", "mg/dL")])

    assert converted.unit == "mmol/L"
    assert converted.mean == "5.55"


def test_mixed_units_are_normalized_before_aggregation_without_intermediate_rounding():
    result = calculate_blood_glucose(
        [glucose("1.000", "mg/dL", "fasting"), glucose("1.954", "mmol/L", "random")]
    )

    # Exact mean is (0.0555000 + 1.9540000) / 2 = 1.00475 -> 1.00.
    # Rounding the converted mg/dL sample to 0.06 first would incorrectly yield 1.01.
    assert result.mean == "1.00"
    assert result.minimum == "0.06"
    assert result.maximum == "1.95"
    assert result.by_context.fasting.mean == "0.06"
    assert result.by_context.random.mean == "1.95"


def test_all_glucose_contexts_have_independent_statistics_and_empty_groups():
    readings = [
        glucose("5.000", context="fasting"),
        glucose("6.000", context="after_meal"),
        glucose("7.000", context="random"),
        glucose("8.000", context="unspecified"),
    ]

    result = calculate_blood_glucose(readings)

    assert result.mean == "6.50"
    assert result.reading_count == 4
    assert result.by_context.fasting.mean == "5.00"
    assert result.by_context.after_meal.mean == "6.00"
    assert result.by_context.random.mean == "7.00"
    assert result.by_context.unspecified.mean == "8.00"
    empty_contexts = calculate_blood_glucose([glucose("5.0", context="fasting")]).by_context
    assert empty_contexts.after_meal.reading_count == 0
    assert empty_contexts.random.minimum is None
    assert empty_contexts.unspecified.maximum is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1.005", "1.00"), ("1.015", "1.02")],
)
def test_glucose_final_rounding_uses_half_even(value, expected):
    result = calculate_blood_glucose([glucose(value)])

    assert result.mean == expected
    assert result.minimum == expected
    assert result.maximum == expected


def test_glucose_conversion_and_sum_at_maximum_array_count_are_exact():
    mg_reading = glucose("99999.999", "mg/dL")
    with calculation_context():
        normalized = _normalize_to_mmol_l(mg_reading)
    assert normalized == Decimal("5549.9999445")

    reading = glucose("99999.999", "mmol/L")
    with calculation_context():
        exact_total = sum((reading.value for _ in range(10_000)), Decimal("0"))
    assert exact_total == Decimal("999999990.000")

    result = calculate_blood_glucose([reading] * 10_000)

    assert result.reading_count == 10_000
    assert result.mean == "100000.00"
    assert result.minimum == result.maximum == "100000.00"


def test_means_round_correctly_for_every_permitted_denominator():
    # Compare Decimal division/quantize with exact rational integer rounding on
    # both sides of and at a half-cent boundary, for every n through 10,000.
    for count in range(1, 10_001):
        bp_base, _ = divmod(count * 120_005, 1_000)  # mean close to 120.005
        for total in (bp_base - 1, bp_base, bp_base + 1):
            assert fixed_two_decimal(total, count) == exact_cents(total, count)

        glucose_tie_scaled = count * 50_050_000  # count * 5.005 in 10^-7 units
        for scaled_sum in (glucose_tie_scaled - 1, glucose_tie_scaled, glucose_tie_scaled + 1):
            total = Decimal(f"{scaled_sum}e-7")
            expected = exact_cents(scaled_sum, count * 10_000_000)
            assert fixed_two_decimal(total, count) == expected


def test_calculations_are_repeatable_and_independent_of_default_decimal_context():
    glucose_readings = [glucose("5.275", context="fasting"), glucose("100.000", "mg/dL")]
    bp_readings = [pressure(120, 80, 60), pressure(125, 85, None)]
    glucose_before = [reading.model_dump() for reading in glucose_readings]
    pressure_before = [reading.model_dump() for reading in bp_readings]
    expected_glucose = calculate_blood_glucose(glucose_readings).model_dump(mode="json")
    expected_pressure = calculate_blood_pressure(bp_readings).model_dump(mode="json")

    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_DOWN
        assert calculate_blood_glucose(glucose_readings).model_dump(mode="json") == expected_glucose
        assert calculate_blood_pressure(bp_readings).model_dump(mode="json") == expected_pressure

    assert calculate_blood_glucose(glucose_readings).model_dump(mode="json") == expected_glucose
    assert calculate_blood_pressure(bp_readings).model_dump(mode="json") == expected_pressure
    assert calculate_blood_glucose(list(reversed(glucose_readings))).model_dump(mode="json") == expected_glucose
    assert calculate_blood_pressure(list(reversed(bp_readings))).model_dump(mode="json") == expected_pressure
    assert [reading.model_dump() for reading in glucose_readings] == glucose_before
    assert [reading.model_dump() for reading in bp_readings] == pressure_before


def test_calculation_modules_do_not_use_binary_float_or_numpy_pandas():
    root = Path(__file__).resolve().parents[1] / "app" / "analytics"
    for module_name in ("_decimal.py", "blood_pressure.py", "blood_glucose.py"):
        tree = ast.parse((root / module_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            assert not (isinstance(node, ast.Constant) and isinstance(node.value, float))
            if isinstance(node, ast.Call):
                assert not (isinstance(node.func, ast.Name) and node.func.id == "float")
            if isinstance(node, ast.Name):
                assert node.id not in {"float", "numpy", "np", "pandas", "pd"}
