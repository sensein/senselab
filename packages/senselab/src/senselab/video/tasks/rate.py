"""An exact frame-sampling rate as a task param: `ExactRate`, kept as the reduced fraction it names."""

import math
import numbers
import re
from fractions import Fraction
from typing import Annotated, Any

import numpy
from pydantic import BeforeValidator

RATE_TEXT = re.compile(r"[0-9]{1,18}(?:\.[0-9]{1,18})?(?:/[0-9]{1,18})?")
"""The text of a rate: ASCII digits, an optional fraction part and an optional denominator; no sign or exponent."""
MAX_RATE_TEXT = 64  # invariant: two 18-digit numbers, a point and a slash fit well within it
DESCRIPTION = (
    "Take the first frame at or after each instant of this rate, by the frames' own times and each frame once: a ratio "
    "such as `10000/1001`, or an int or float (`5`, `12.5`), kept as the reduced fraction. A rate that divides a "
    "constant frame rate takes every `d`th frame; one above the frame rate takes every frame."
)
"""What an `ExactRate` param takes; a field adds what its None means."""


def _ratio_of(value: object) -> Fraction:
    """Return the positive ratio `value` names exactly: text of `RATE_TEXT`, or a real number that is no boolean."""
    if isinstance(value, str):
        text = value.strip() if len(value) <= MAX_RATE_TEXT else ""
        if not RATE_TEXT.fullmatch(text):
            raise ValueError("write a ratio as digits, such as `10000/1001`")
        ratio = Fraction(text)
    elif isinstance(value, bool | numpy.bool_) or not isinstance(value, numbers.Real):
        raise ValueError(f"a {type(value).__name__} names no rate")
    elif isinstance(value, numbers.Rational):
        ratio = Fraction(int(value.numerator), int(value.denominator))
    elif math.isfinite(float(value)):
        ratio = Fraction(float(value))
    else:
        raise ValueError("not finite")
    if ratio <= 0:
        raise ValueError("not positive")
    return ratio


def reduced(value: Any) -> str | None:  # noqa: ANN401 - whatever the caller wrote
    """Return the reduced fraction `value` names as text, None for None.

    Raises:
        ValueError: if `value` names no positive ratio.
    """
    if value is None:
        return None
    try:
        return str(_ratio_of(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(
            f"fps is a positive ratio such as `10000/1001`, `5` or `12.5`, got {value!r}: {error}"
        ) from error


ExactRate = Annotated[int | float | str | None, BeforeValidator(reduced)]
"""A param holding an exact rate, validated to its reduced fraction's text."""
