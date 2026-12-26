"""Exact single-feature edits on marginal training support, with native controls."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from measure import checksum, require
from sklearn_slice import nearest, ticks
from xgb_model import Snapshot, global_cuts


@dataclass(frozen=True)
class Edit:
    feature: int
    value: float
    probability: float
    distance: Fraction


def winner(answers):
    return min(
        (v for v in answers.values() if v is not None),
        key=lambda e: (e.distance, e.feature, e.value),
        default=None,
    )


def goal(p):
    require(type(p) in (float, np.float32, np.float64) and 0 <= p <= 1)
    return (0.6, True) if p < 0.5 else (0.4, False)


def accepted(scores, target, up):
    p = np.asarray(scores, dtype=np.float64)
    return p >= target if up else p <= target


class Support:
    def __init__(self, train, features):
        require(
            train.dtype == np.float32 and train.ndim == 2 and np.isfinite(train).all()
        )
        require(len(features) > 0 and len(set(features)) == len(features))
        self.width = train.shape[1]
        self.columns = {}
        self.spans = {}
        for j in features:
            require(type(j) is int and 0 <= j < self.width)
            a = np.unique(train[:, j])
            require(len(a) > 1, "Constant feature in edit set")
            a.flags.writeable = False
            self.columns[j] = a
            self.spans[j] = ticks(a[-1]) - ticks(a[0])

    def check(self, x):
        require(
            type(x) is np.ndarray
            and x.shape == (self.width,)
            and x.dtype == np.float32
            and x.flags.c_contiguous
            and x.flags.aligned
            and np.isfinite(x).all(),
            "Invalid row",
        )

    def digest(self):
        return checksum([[j, a.tolist()] for j, a in self.columns.items()])

    def edit(self, j, x, value, prob):
        return Edit(
            j,
            float(value),
            float(prob),
            Fraction(abs(ticks(value) - ticks(x[j])), self.spans[j]),
        )


def occupied(domain, starts):
    """For each half-open cell, give inclusive first/last support indices."""
    first = np.searchsorted(domain, starts, side="left")
    last = np.empty_like(first)
    last[:-1] = first[1:] - 1
    last[-1] = len(domain) - 1
    return first, last


def from_cells(support, x, j, first, last, probs, ok):
    # Project onto the two support neighbors on each feasible occupied cell.
    # This also works when the observed coordinate is absent from training.
    mask = ok & (first <= last)
    if not mask.any():
        return None
    a = support.columns[j]
    low = first[mask]
    high = last[mask]
    center = np.searchsorted(a, x[j])
    pair = np.stack([np.clip(center - 1, low, high), np.clip(center, low, high)])
    selected = a[pair]
    value = nearest(selected.ravel(), x[j])
    idx = np.flatnonzero((selected == value).any(axis=0))[0]
    return support.edit(j, x, value, probs[mask][idx])


def recheck(model, x, edits):
    """Direct native evaluation of every per-feature winner, including ties."""
    found = [v for v in edits.values() if v is not None]
    if not found:
        return
    rows = np.tile(x, (len(found), 1))
    rows[np.arange(len(found)), [e.feature for e in found]] = [e.value for e in found]
    require(
        np.array_equal(model.inplace_predict(rows), [e.probability for e in found]),
        "Selected supported score differs from native evaluation",
    )


class Profiles:
    def __init__(self, model, support):
        self.model = model
        self.support = support
        self.snapshot = Snapshot(model)
        require(self.snapshot.width == support.width)

    def query(self, x, p):
        self.support.check(x)
        target, up = goal(p)
        edits = {}
        for j, a in self.support.columns.items():
            starts, _, scores = self.snapshot.profile(x, j, a[0], a[-1])
            ok = accepted(scores, target, up)
            if not ok.any():
                edits[j] = None
            else:
                first, last = occupied(a, starts)
                edits[j] = from_cells(self.support, x, j, first, last, scores, ok)
        recheck(self.model, x, edits)
        return edits, winner(edits)


class NativeBatch:
    """One native batch for every occupied global cell, or the 17-point grid."""

    def __init__(self, model, support, grid=False):
        require(model.num_features() == support.width and type(grid) is bool)
        self.model = model
        self.support = support
        cuts = None if grid else global_cuts(model)
        self.groups = {}
        cols = []
        samples = []
        offset = 0
        for j, a in support.columns.items():
            if grid:
                first = np.unique(
                    np.rint(np.linspace(0, len(a) - 1, min(17, len(a)))).astype(int)
                )
                last = first
            else:
                starts = np.unique(
                    np.r_[a[0], cuts[j][(cuts[j] > a[0]) & (cuts[j] <= a[-1])]]
                )
                first, last = occupied(a, starts)
                live = first <= last
                first, last = first[live], last[live]
            n = len(first)
            self.groups[j] = (slice(offset, offset + n), first, last)
            offset += n
            cols.extend([j] * n)
            samples.append(a[first])
        self.columns = np.array(cols)
        self.values = np.concatenate(samples)
        self.indices = np.arange(offset)

    def query(self, x, p):
        self.support.check(x)
        target, up = goal(p)
        rows = np.tile(x, (len(self.indices), 1))
        rows[self.indices, self.columns] = self.values
        prob = self.model.inplace_predict(rows)
        ok = accepted(prob, target, up)
        edits = {
            j: from_cells(self.support, x, j, first, last, prob[s], ok[s])
            for j, (s, first, last) in self.groups.items()
        }
        return edits, winner(edits)
