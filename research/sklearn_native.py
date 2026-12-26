"""Validated ctypes entry points for trusted, fitted sklearn estimators.

The arrays below are shared across the three C++ methods. No saved native
library, untrusted model deserialization or model training is required here.
"""

import ctypes as c
import math
from pathlib import Path

import numpy as np
from measure import require
from scipy.special import expit
from sklearn_slice import (
    check_model,
    checked_context,
    checked_query,
    choose,
    low,
    native,
    segment_reps,
    trees,
)

P = Path(__file__).parent
lib = c.CDLL(str(P / "interval_native.so"))
I = c.POINTER(c.c_int32)
D = c.POINTER(c.c_double)
F = c.POINTER(c.c_float)
base = [I, I, I, D, D, I, c.c_int, F, c.c_int]
lib.compile_intervals.argtypes = base + [F, D, c.c_int]
lib.compile_intervals.restype = c.c_int
lib.reachable.argtypes = base + [F, c.c_int]
lib.reachable.restype = c.c_int
lib.predict_direct.argtypes = base + [F, c.c_int, D]
lib.predict_direct.restype = None


def ptr(a, T):
    return a.ctypes.data_as(T)


class Prepared:
    def __init__(self, m):
        check_model(m)
        self.width = m.n_features_in_
        self.model = m
        ts, self.mode = trees(m)
        left = []
        right = []
        features = []
        threshold = []
        val = []
        roots = []
        off = 0
        nt = len(ts)
        self.intercept = 0.0
        if self.mode == "logit":
            p = float(m.init_.class_prior_[1])
            self.intercept = math.log(p / (1 - p))
        for t in ts:
            require(
                t.max_depth <= 128
                and t.n_features == self.width
                and np.isfinite(t.value).all()
                and np.isfinite(t.threshold).all(),
                "Unsupported tree depth, shape or non-finite value",
            )
            require(
                off + t.node_count < 2**31 and t.node_count > 0,
                "Tree indices exceed int32",
            )
            roots.append(off)
            left.extend(np.where(t.children_left >= 0, t.children_left + off, -1))
            right.extend(np.where(t.children_right >= 0, t.children_right + off, -1))
            features.extend(t.feature)
            threshold.extend(t.threshold)
            z = t.value[:, 0, :]
            if self.mode == "prob":
                val.extend(z[:, 1] / z.sum(axis=1) / nt)
            else:
                val.extend(z[:, 0] * m.learning_rate)
            off += t.node_count
        self.l = np.asarray(left, np.int32)
        self.r = np.asarray(right, np.int32)
        self.f = np.asarray(features, np.int32)
        self.t = np.asarray(threshold, float)
        self.v = np.asarray(val, float)
        self.roots = np.asarray(roots, np.int32)
        require(np.isfinite(self.v).all(), "Invalid leaf values")
        for a in (self.l, self.r, self.f, self.t, self.v, self.roots):
            a.flags.writeable = False
        self.args = (
            ptr(self.l, I),
            ptr(self.r, I),
            ptr(self.f, I),
            ptr(self.t, D),
            ptr(self.v, D),
            ptr(self.roots, I),
            len(roots),
        )
        self.cap = off

    def trans(self, v):
        return expit(v + self.intercept) if self.mode == "logit" else v

    def predict(self, x, j, vs):
        x = checked_context(x, j, self.width)
        require(not np.ma.isMaskedArray(vs), "Masked edits are unsupported")
        vs = np.require(vs, dtype=np.float32, requirements=["C", "A", "E"])
        require(
            vs.ndim == 1 and 0 < len(vs) < 2**31 and np.isfinite(vs).all(),
            "Invalid edits",
        )
        return self._predict(x, j, vs)

    def _predict(self, x, j, vs):
        o = np.empty(len(vs), float)
        lib.predict_direct(*self.args, ptr(x, F), j, ptr(vs, F), len(vs), ptr(o, D))
        return self.trans(o)

    def cuts(self, x, j):
        x = checked_context(x, j, self.width)
        return self._cuts(x, j)

    def _cuts(self, x, j):
        out = np.empty(self.cap, np.float32)
        n = lib.reachable(*self.args, ptr(x, F), j, ptr(out, F), self.cap)
        require(0 <= n <= self.cap, "Invalid kernel output")
        return out[:n]

    def compile(self, x, j):
        x = checked_context(x, j, self.width)
        return self._compile(x, j)

    def _compile(self, x, j):
        out = np.empty(self.cap, np.float32)
        val = np.empty(self.cap + 1, float)
        n = lib.compile_intervals(
            *self.args, ptr(x, F), j, ptr(out, F), ptr(val, D), self.cap
        )
        require(0 <= n <= self.cap, "Invalid kernel output")
        return out[:n], self.trans(val[: n + 1])


def solve(pm, x, j, lo, hi, target, up, mode, gs):
    x = checked_context(x, j, pm.width)
    lo, hi, target = checked_query(lo, hi, target, up)
    require(
        mode in ("compiled", "reachable", "global", "sklearn_low"), "Unknown method"
    )
    # Validate once for every method. The internal arrays below are all
    # produced in this function or by the checked Python partitioner.
    if mode == "compiled":
        cuts, vals = pm._compile(x, j)
        vs = segment_reps(cuts, x[j], lo, hi)
        ps = vals[np.searchsorted(cuts, vs, side="right")].copy()
    elif mode == "reachable":
        cuts = pm._cuts(x, j)
        vs = segment_reps(cuts, x[j], lo, hi)
        ps = pm._predict(x, j, vs)
    else:
        vs = segment_reps(gs, x[j], lo, hi)
        ps = pm._predict(x, j, vs) if mode == "global" else low(pm.model, x, j, vs)
    near = np.abs(ps - target) <= 1e-10
    if near.any():
        ps[near] = native(pm.model, x, j, vs[near])
    return choose(vs, ps, x[j], target, up), vs, ps, int(near.sum())
