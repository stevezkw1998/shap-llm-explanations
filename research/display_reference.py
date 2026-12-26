"""All integer hundredths, scored natively without querying the fitted profile."""

import math
from fractions import Fraction

import numpy as np
from display_values import Choice
from measure import require


def allowed(lo, hi):
    low, high = float(lo), float(hi)
    require(-32768 < low <= high < 32768)
    # Include exterior points. In this magnitude range the spacing between
    # distinct hundredths is greater than the local binary32 spacing.
    indexes = np.arange(
        math.floor(low * 100) - 2, math.ceil(high * 100) + 3, dtype=np.int64
    )
    v = (indexes.astype(np.float64) / 100).astype(np.float32)
    take = (v >= low) & (v <= high)
    require(v[0] < lo and v[-1] > hi and np.all(v[1:] > v[:-1]))
    if not take.any():
        return 0, np.empty(0, dtype=np.float32)
    first = int(np.argmax(take))
    end = len(v) - int(np.argmax(take[::-1]))
    require(v[first - 1] < lo and v[end] > hi and take[first:end].all())
    for i in (first - 1, first, end - 1, end):
        require(v[i] == np.float32(float(format(int(indexes[i]) / 100, ".2f"))))
    return int(indexes[first]), v[first:end].copy()


def sweep(model, x, j, ticks, target, up, batch=65536):
    """Bound memory with chunks. Reference computes all probabilities."""
    first, values = ticks
    src = Fraction.from_float(float(x[j]))
    best = None
    chosen = None
    feasible = 0
    for offset in range(0, len(values), batch):
        v = values[offset : offset + batch]
        rows = np.repeat(x[None, :], len(v), axis=0)
        rows[:, j] = v
        p = model.inplace_predict(rows).astype(np.float64)
        require(len(p) == len(v) and np.isfinite(p).all())
        good = p >= float(target) if up else p <= float(target)
        feasible += int(good.sum())
        # On either side of x the closest point is an endpoint of the
        # sorted successful set. Count ties exactly across chunk boundaries.
        left = np.flatnonzero(good & (v <= x[j]))
        right = np.flatnonzero(good & (v >= x[j]))
        for selected in (left[-1:], right[:1]):
            if len(selected):
                i = int(selected[0])
                value = float(v[i])
                key = (abs(Fraction.from_float(value) - src), value)
                if best is None or key < best:
                    best = key
                    chosen = Choice(first + offset + i, value, float(p[i]))
    return chosen, feasible
