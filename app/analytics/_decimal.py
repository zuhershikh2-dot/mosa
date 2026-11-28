"""Small Decimal policy helpers shared by the statistical calculators."""

from contextlib import contextmanager
from decimal import (
    Context,
    Decimal,
    DivisionByZero,
    FloatOperation,
    InvalidOperation,
    Overflow,
    ROUND_HALF_EVEN,
    localcontext,
)
from typing import Iterator

DECIMAL_PRECISION = 30
_TWO_DECIMAL_PLACES = Decimal("0.01")
_ANALYTICS_CONTEXT = Context(
    prec=DECIMAL_PRECISION,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[InvalidOperation, DivisionByZero, FloatOperation, Overflow],
)

# Precision bound for the two approved means (N <= 10,000):
# - Pressure sums are integers <= 655,350,000. A non-tie mean's distance to a
#   half-cent is >= 1/(200*N) >= 5e-7; 30-digit division error is < 5e-26.
# - Glucose sums are exact multiples of 1e-7 and each mean is < 10^5 (the
#   input precision permits mmol/L up to 99,999.999). The closest non-tie is
#   >= 1/(200*N*10^7) >= 5e-14; division error is < 5e-26.
# Exact half-cent ties terminate at two decimal places and fit exactly within
# this precision. Therefore division cannot cross a ROUND_HALF_EVEN boundary.


@contextmanager
def calculation_context() -> Iterator[None]:
    """Provide deterministic precision and rounding for analytics arithmetic."""
    with localcontext(_ANALYTICS_CONTEXT):
        yield


def fixed_two_decimal(value: Decimal | int, denominator: int = 1) -> str:
    """Divide exactly within the proven context, then round once for output."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    with calculation_context():
        mean = Decimal(value) / Decimal(denominator)
        emitted = mean.quantize(_TWO_DECIMAL_PLACES, rounding=ROUND_HALF_EVEN)
        return format(emitted, ".2f")
