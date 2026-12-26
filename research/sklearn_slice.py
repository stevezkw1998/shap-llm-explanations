"""Single-coordinate partition and Python controls for the pinned sklearn replay.

Use fitted, trusted, unmodified estimators. Internal helpers assume validated
inputs. This module compares model outputs, without interpreting causality.
"""

import math
from collections import defaultdict

import numpy as np
from measure import require
from scipy.special import expit
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)


def check_model(m):
    require(
        type(m)
        in {RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier},
        "Unsupported estimator",
    )
    require(
        hasattr(m, "estimators_") and np.array_equal(m.classes_, [0, 1]),
        "Expected a fitted binary 0/1 estimator",
    )
    if type(m) is GradientBoostingClassifier:
        require(
            m.loss == "log_loss"
            and m.estimators_.shape[1] == 1
            and type(m.init_) is DummyClassifier
            and m.init_.strategy == "prior",
            "Expected binary log_loss and constant prior",
        )
        prior = float(m.init_.class_prior_[1])
        require(1e-6 <= prior <= 1 - 1e-6, "Clipped or extreme prior")
        require(
            np.isfinite(m.learning_rate) and 0 < m.learning_rate <= 1,
            "Unsupported learning rate",
        )
    require(len(m.estimators_) > 0, "No fitted trees")


def checked_context(x, j, width):
    require(
        isinstance(j, (int, np.integer))
        and not isinstance(j, (bool, np.bool_))
        and 0 <= j < width,
        "Invalid feature index",
    )
    require(
        isinstance(x, np.ndarray)
        and x.shape == (width,)
        and x.dtype == np.float32
        and np.isfinite(x).all(),
        "Expected one finite float32 row",
    )
    return np.require(x, dtype=np.float32, requirements=["C", "A"])


def checked_query(lo, hi, target, up):
    require(
        all(
            isinstance(a, (float, int, np.integer, np.floating))
            and not isinstance(a, (bool, np.bool_))
            and math.isfinite(a)
            for a in (lo, hi, target)
        ),
        "Finite numeric bounds and target required",
    )
    require(
        lo <= hi
        and float(np.float32(lo)) == float(lo)
        and float(np.float32(hi)) == float(hi),
        "Ordered float32-representable bounds required",
    )
    require(
        0 <= target <= 1 and isinstance(up, (bool, np.bool_)),
        "Invalid probability or comparison",
    )


def ticks(v):
    """Exact integer units of 2**-149 for a finite binary32 coordinate."""
    n, d = float(v).as_integer_ratio()
    return (n << 149) // d


def nearest(values, x):
    if len(values) == 0:
        return None
    # Usually binary64 resolves the closest value. Resolve rounding collisions
    # with exact integer arithmetic, including zero vs a subnormal at large x.
    diff = np.abs(values.astype(float) - float(x))
    tied = values[diff == diff.min()]
    if len(tied) == 1:
        return float(tied[0])
    src = ticks(x)
    return float(min(tied, key=lambda z: (abs(ticks(z) - src), float(z))))


def trees(m):
    if isinstance(m, GradientBoostingClassifier):
        assert (
            m.estimators_.shape[1] == 1
            and isinstance(m.init_, DummyClassifier)
            and m.init_.strategy == "prior"
        )
        return [e.tree_ for e in m.estimators_[:, 0]], "logit"
    return [e.tree_ for e in m.estimators_], "prob"


def first_right(t):
    a = np.float32(t)
    if float(a) <= float(t):
        a = np.nextafter(a, np.float32(np.inf))
    return a


def leaf_value(tr, i, mode):
    v = tr.value[i, 0]
    if mode == "logit":
        return float(v[0])
    return float(v[1]) / float(np.sum(v))


def paths(tr, x, j, mode):
    ans = []
    stack = [(0, -math.inf, math.inf)]
    while stack:
        i, lo, hi = stack.pop()
        if lo >= hi:
            continue
        if tr.children_left[i] == -1:
            ans.append((lo, hi, leaf_value(tr, i, mode)))
            continue
        f = int(tr.feature[i])
        t = float(tr.threshold[i])
        l = int(tr.children_left[i])
        r = int(tr.children_right[i])
        if f == j:
            cut = float(first_right(t))
            stack.append((r, max(lo, cut), hi))
            stack.append((l, lo, min(hi, cut)))
        else:
            stack.append((l if float(x[f]) <= t else r, lo, hi))
    ans.sort()
    assert ans and ans[0][0] == -math.inf and ans[-1][1] == math.inf
    assert all(a[1] == b[0] for a, b in zip(ans, ans[1:]))
    return ans


def compile_model(m, x, j):
    ts, mode = trees(m)
    starts = []
    events = defaultdict(list)
    for t in ts:
        r = paths(t, x, j, mode)
        starts.append(r[0][2])
        for a, b in zip(r, r[1:]):
            events[a[1]].append(b[2] - a[2])
    cuts = np.asarray(sorted(events), dtype=np.float32)
    vals = np.cumsum(
        np.asarray(
            [math.fsum(starts)] + [math.fsum(events[float(k)]) for k in cuts],
            dtype=float,
        )
    )
    if mode == "prob":
        vals /= len(ts)
    else:
        pr = float(m.init_.class_prior_[1])
        vals = expit(math.log(pr / (1 - pr)) + m.learning_rate * vals)
    return cuts, vals


def native(m, x, j, v):
    xx = np.repeat(x[None, :], len(v), axis=0)
    xx[:, j] = v
    return m.predict_proba(xx)[:, 1]


def low(m, x, j, v):
    xx = np.repeat(x[None, :], len(v), axis=0)
    xx[:, j] = v
    ts, mode = trees(m)
    if mode == "prob":
        a = np.stack([t.predict(xx) for t in ts])
        return np.mean(a[:, :, 1] / a.sum(axis=2), axis=0)
    pr = float(m.init_.class_prior_[1])
    return expit(
        math.log(pr / (1 - pr))
        + m.learning_rate * np.sum(np.stack([t.predict(xx)[:, 0] for t in ts]), axis=0)
    )


def global_cuts(m, j):
    ts, _ = trees(m)
    return np.unique(
        np.asarray(
            [first_right(t0) for t in ts for t0 in t.threshold[t.feature == j]],
            dtype=np.float32,
        )
    )


def reachable_cuts(m, x, j):
    # Separate recursive traversal: only collect cuts, no leaf values; determine narrowed feasible intervals.
    acc = set()

    def visit(t, i, lo, hi):
        if lo >= hi or t.children_left[i] == -1:
            return
        f = int(t.feature[i])
        v = float(t.threshold[i])
        if f == j:
            c = float(first_right(v))
            if lo < c < hi:
                acc.add(c)
            visit(t, int(t.children_left[i]), lo, min(hi, c))
            visit(t, int(t.children_right[i]), max(lo, c), hi)
        else:
            visit(
                t,
                int(t.children_left[i] if float(x[f]) <= v else t.children_right[i]),
                lo,
                hi,
            )

    for t in trees(m)[0]:
        visit(t, 0, -math.inf, math.inf)
    return np.asarray(sorted(acc), dtype=np.float32)


def segment_reps(cuts, x, lo, hi):
    inner = cuts[(cuts > lo) & (cuts <= hi)]
    left = np.concatenate(([lo], inner)).astype(np.float32)
    right = np.concatenate((np.nextafter(inner, np.float32(-np.inf)), [hi])).astype(
        np.float32
    )
    assert (right >= left).all()
    return np.maximum(left, np.minimum(np.float32(x), right)).astype(np.float32)


def choose(v, p, x, target, up):
    good = np.flatnonzero(p >= target if up else p <= target)
    if not len(good):
        return None
    return nearest(v[good], x)


def exact_baseline(m, x, j, cuts, lo, hi, target, up):
    v = segment_reps(cuts, x[j], lo, hi)
    p = low(m, x, j, v)
    near = np.abs(p - target) <= 1e-10
    if near.any():
        p[near] = native(m, x, j, v[near])
    return choose(v, p, x[j], target, up), v, p, int(near.sum())


def candidate(m, x, j, lo, hi, target, up):
    cuts, level = compile_model(m, x, j)
    v = segment_reps(cuts, x[j], lo, hi)
    p = level[np.searchsorted(cuts, v, side="right")].copy()
    near = np.abs(p - target) <= 1e-10
    if near.any():
        p[near] = native(m, x, j, v[near])
    return choose(v, p, x[j], target, up), v, p, int(near.sum())
