"""Slow independent check with both neighbors at each global split.

No interval compilation, reachability filter, fast distance routine or
predictions from the method under test are used in this reference.
"""

from fractions import Fraction

import numpy as np


def points(thresholds, x, lo, hi):
    # Include the rounded split itself and both neighbors. This is sufficient
    # under < (XGBoost) and <= (sklearn), even for halfway double thresholds.
    bound = np.asarray(thresholds, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore"):
        v = np.concatenate(
            (
                bound,
                np.nextafter(bound, np.float32(-np.inf)),
                np.nextafter(bound, np.float32(np.inf)),
                np.asarray([lo, hi, x], np.float32),
            )
        )
    return np.unique(v[(v >= lo) & (v <= hi)])


def exact_choice(v, p, x, target, up):
    # Python comparisons use the exact reported binary64 threshold even for
    # binary32 probabilities. NumPy's weak scalar promotion could round it.
    values = [
        float(a)
        for a, b in zip(v, p, strict=True)
        if (float(b) >= float(target) if up else float(b) <= float(target))
    ]
    src = Fraction.from_float(float(x))
    return min(
        values, key=lambda a: (abs(Fraction.from_float(a) - src), a), default=None
    )


def native_points(m, x, j, lo, hi):
    thresholds = np.concatenate(
        [e.tree_.threshold[e.tree_.feature == j] for e in np.ravel(m.estimators_)]
    )
    v = points(thresholds, x[j], lo, hi)
    rows = np.tile(x, (len(v), 1))
    rows[:, j] = v
    return v, m.predict_proba(rows)[:, 1]
