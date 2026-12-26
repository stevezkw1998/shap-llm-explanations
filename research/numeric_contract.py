"""Lossless scalar checks at the experimental tree-query entry points."""

import math

import numpy as np

_FLOAT32_LIMIT = float(np.finfo(np.float32).max)


def binary64(value):
    """Accept real built-in and NumPy scalars only when conversion is exact."""
    if type(value) in (float, np.float64, np.float32, np.float16):
        number = float(value)
    elif type(value) is int or (
        isinstance(value, np.integer) and value.dtype.kind in "iu"
    ):
        # Compare Python float to Python int, never to a NumPy scalar.
        # Converting both sides to float would lose e.g. the +1 in 2**60+1.
        integer = int(value)
        try:
            number = float(integer)
        except OverflowError as exc:
            raise ValueError("Integer outside binary64 range") from exc
        if integer != number:
            raise ValueError("Integer changes on conversion to binary64")
    elif isinstance(value, np.floating) and np.isfinite(value):
        number = float(value)
        if (
            not math.isfinite(number)
            or value.as_integer_ratio() != number.as_integer_ratio()
        ):
            raise ValueError("Scalar changes on conversion to binary64")
    else:
        raise ValueError("Expected a finite real Python or NumPy scalar")
    if not math.isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def bounds(lo, hi):
    left, right = binary64(lo), binary64(hi)
    if not (
        -_FLOAT32_LIMIT <= left <= right <= _FLOAT32_LIMIT
        and float(np.float32(left)) == left
        and float(np.float32(right)) == right
    ):
        raise ValueError("Expected ordered finite binary32 bounds")
    return left, right


def probability(target):
    value = binary64(target)
    if not 0.0 <= value <= 1.0:
        raise ValueError("Expected a binary64 probability in [0, 1]")
    return value
