"""Numerical display diagnostics and observed CPU score intervals on a 0.01 grid."""

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from measure import require
from sklearn_slice import ticks
from xgb_model import check_context, check_target

LIMIT = 32768
LOW = -100 * LIMIT
STOP = 100 * LIMIT + 1
FORMATS = ("fixed2", "sig6", "sig9", "sig17", "numpy32")


@dataclass(frozen=True)
class Choice:
    index: int
    value: float
    probability: float


def token(k):
    require(type(k) is int and LOW <= k < STOP)
    return ("-" if k < 0 else "") + f"{abs(k) // 100}.{abs(k) % 100:02d}"


def parse(s):
    z = float(s)
    require(math.isfinite(z) and abs(z) <= LIMIT)
    return float(np.float32(z))


def nearest_decimal(s):
    """Direct decimal-rational comparison with the adjacent binary32 values."""
    exact = Fraction(s)
    center = np.float32(parse(s))
    with np.errstate(under="ignore"):
        choices = [
            center,
            np.nextafter(center, np.float32(-np.inf)),
            np.nextafter(center, np.float32(np.inf)),
        ]

    def key(v):
        return abs(Fraction.from_float(float(v)) - exact), int(v.view(np.uint32)) & 1

    return float(min(choices, key=key))


def first_at_least(x, strict=False):
    """Find first k where the actual terminal parse is >= x (or > x)."""
    low, high = LOW, STOP
    while low < high:
        mid = (low + high) // 2
        v = parse(token(mid))
        if v > x if strict else v >= x:
            high = mid
        else:
            low = mid + 1
    return low


def valid(p, target, up):
    return p >= target if up else p <= target


def project(snapshot, model, x, j, lo, hi, target, up):
    """Project each successful half-open profile cell using monotone bisection."""
    check_context(x, j, snapshot.width, lo, hi)
    check_target(target, up)
    require(max(abs(float(lo)), abs(float(hi)), abs(float(x[j]))) < LIMIT)
    starts, _, probs = snapshot.profile(x, j, lo, hi)
    good = np.flatnonzero(
        probs.astype(float) >= float(target)
        if up
        else probs.astype(float) <= float(target)
    )
    if not len(good):
        return None
    pivot = first_at_least(float(x[j]))
    origin = ticks(x[j])
    options = []
    for i in good:
        low = first_at_least(float(starts[i]))
        high = (
            first_at_least(float(starts[i + 1]))
            if i + 1 < len(starts)
            else first_at_least(float(hi), strict=True)
        ) - 1
        if low > high:
            continue
        for k in {max(low, min(high, pivot - 1)), max(low, min(high, pivot))}:
            v = parse(token(k))
            require(float(lo) <= v <= float(hi))
            options.append((abs(ticks(v) - origin), v, k, float(probs[i])))
    if not options:
        return None
    _, v, k, p = min(options)
    altered = x.copy()
    altered[j] = v
    actual = float(model.inplace_predict(altered[None, :])[0])
    require(
        actual == p and valid(actual, target, up),
        "Displayed choice differs from native model",
    )
    require(nearest_decimal(token(k)) == v)
    return Choice(k, v, p)


def renderings(value):
    v = float(value)
    require(v == float(np.float32(v)) and abs(v) < LIMIT)
    return {
        "fixed2": format(v, ".2f"),
        "sig6": format(v, ".6g"),
        "sig9": format(v, ".9g"),
        "sig17": format(v, ".17g"),
        "numpy32": str(np.float32(v)),
    }


def assess(model, x, j, lo, hi, target, up, value):
    """Check what is actually displayed and the two adjacent hundredths."""
    formats = renderings(value)
    rational = Fraction.from_float(float(value)) * 100
    integer = sorted({math.floor(rational), math.ceil(rational)})
    strings = list(formats.values()) + [token(k) for k in integer]
    coords = [parse(s) for s in strings]
    exact = [nearest_decimal(s) for s in strings]
    rows = np.tile(x, (len(strings), 1))
    rows[:, j] = coords
    ps = model.inplace_predict(rows)

    def check(i):
        v, p = coords[i], float(ps[i])
        domain = float(lo) <= v <= float(hi)
        success = valid(p, target, up)
        return {
            "chars": len(strings[i]),
            "coordinate_equal": v == value,
            "in_bounds": domain,
            "threshold_met": success,
            "valid": domain and success,
            "double_round_changed": exact[i] != v,
        }

    metrics = {name: check(i) for i, name in enumerate(formats)}
    options = []
    for i, k in enumerate(integer, len(formats)):
        if check(i)["valid"]:
            options.append(Choice(k, coords[i], float(ps[i])))
    adj = min(
        options,
        key=lambda e: (abs(ticks(e.value) - ticks(x[j])), e.value),
        default=None,
    )
    return metrics, adj
