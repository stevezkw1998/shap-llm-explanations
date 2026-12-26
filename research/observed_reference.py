"""Direct all-value reference, independent of either partition search."""

from fractions import Fraction

import numpy as np
from measure import require
from observed_support import Edit


def rational(v):
    return Fraction.from_float(float(v))


def direct_choice(j, src, values, probs, p, span):
    """Linear scan on both sides, followed by exact-rational arbitration."""
    if p < 0.5:
        ok = probs.astype(float) >= 0.6
    else:
        ok = probs.astype(float) <= 0.4
    left = np.flatnonzero(ok & (values <= src))
    right = np.flatnonzero(ok & (values >= src))
    options = []
    if left.size:
        options.append(left[-1])
    if right.size:
        options.append(right[0])
    if not options:
        return None
    origin = rational(src)
    i = min(
        options, key=lambda k: (abs(rational(values[k]) - origin), rational(values[k]))
    )
    return Edit(
        j, float(values[i]), float(probs[i]), abs(rational(values[i]) - origin) / span
    )


def best(results):
    choices = sorted(
        (a.distance, j, a.value) for j, a in results.items() if a is not None
    )
    return results[choices[0][1]] if choices else None


def reference(model, snapshot, train, columns, x, p):
    """Every supported edit is evaluated by the actual fitted model.

    Also check the profile on the entire support, with no reliance on the
    candidate's cut extraction or support cache when constructing truth.
    """
    require(float(model.inplace_predict(x.reshape(1, -1))[0]) == float(p))
    values = {
        j: np.sort(np.array(list(set(train[:, j].tolist())), dtype=np.float32))
        for j in columns
    }
    n = sum(map(len, values.values()))
    rows = np.repeat(x[None, :], n, axis=0)
    ranges = {}
    start = 0
    for j, v in values.items():
        ranges[j] = slice(start, start + len(v))
        rows[ranges[j], j] = v
        start += len(v)
    scores = model.inplace_predict(rows, predict_type="value")
    margins = model.inplace_predict(rows, predict_type="margin")
    exact = {}
    grid = {}
    flat = {}
    for j, v in values.items():
        region = ranges[j]
        probs = scores[region]
        cuts, raw, profile = snapshot.profile(x, j, v.min(), v.max())
        cells = np.searchsorted(cuts, v, side="right") - 1
        require(
            cells.min() >= 0
            and np.array_equal(raw[cells], margins[region])
            and np.array_equal(profile[cells], probs),
            "Profile differs from exhaustive native predictions",
        )
        span = rational(v[-1]) - rational(v[0])
        exact[j] = direct_choice(j, x[j], v, probs, p, span)
        count = min(len(v), 17)
        ix = [round(Fraction(i * (len(v) - 1), count - 1)) for i in range(count)]
        grid[j] = direct_choice(j, x[j], v[ix], probs[ix], p, span)
        flat[j] = bool(np.all(probs == p))
    return (exact, best(exact)), (grid, best(grid)), flat, n
