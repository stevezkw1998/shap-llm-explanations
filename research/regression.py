"""Regression sensitivity grids and stronger per-tree controls.

Each projection fixes the other feature values. Interval endpoints here are
sklearn double thresholds and belong to the left child.
"""

import math
import random
from collections import defaultdict

import numpy as np
from measure import environment, paired, require, save, timed
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sources import SOURCES, data


def per_tree(tr, x, j):
    # hi inclusive, lo exclusive, float32 native featurization
    left, right, feature, threshold, values = (
        tr.children_left,
        tr.children_right,
        tr.feature,
        tr.threshold,
        tr.value[:, 0, 0],
    )
    ans = []
    stack = [(0, -math.inf, math.inf)]
    while stack:
        i, lo, hi = stack.pop()
        if lo >= hi:
            continue
        if left[i] == -1:
            ans.append((lo, hi, float(values[i])))
            continue
        f = int(feature[i])
        t = float(threshold[i])
        if f == j:
            stack.append((int(right[i]), max(lo, t), hi))
            stack.append((int(left[i]), lo, min(hi, t)))
        else:
            stack.append((int(left[i] if float(x[f]) <= t else right[i]), lo, hi))
    ans.sort()
    assert ans and ans[0][0] == -math.inf and ans[-1][1] == math.inf
    assert all(a[1] == b[0] for a, b in zip(ans, ans[1:]))
    return ans


def compile_forest(model, x, j):
    starts = []
    changes = defaultdict(list)
    n = len(model.estimators_)
    for est in model.estimators_:
        leaves = per_tree(est.tree_, x, j)
        starts.append(leaves[0][2])
        for a, b in zip(leaves, leaves[1:]):
            changes[a[1]].append(b[2] - a[2])
    bounds = np.asarray(sorted(changes), dtype=np.float64)
    level = (
        np.asarray(
            [math.fsum(starts)] + [math.fsum(changes[k]) for k in bounds],
            dtype=np.float64,
        ).cumsum()
        / n
    )
    return bounds, level


def query(comp, vals):
    bounds, levels = comp
    v = np.asarray(vals, dtype=np.float32).astype(np.float64)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite")
    return levels[np.searchsorted(bounds, v, side="left")]


def native(model, x, j, vals):
    xx = np.repeat(x[None, :], len(vals), axis=0)
    xx[:, j] = vals
    return model.predict(xx)


def low(model, x, j, vals):
    xx = np.repeat(x[None, :], len(vals), axis=0)
    xx[:, j] = vals
    return np.mean(
        np.stack([t.tree_.predict(xx)[:, 0] for t in model.estimators_]), axis=0
    )


def check_grid(m, x, j, lo, hi, original, comp, n, transfer, rng):
    v = np.unique(np.linspace(float(lo), float(hi), n, dtype=np.float32))
    gold = native(m, x, j, v)

    def direct():
        return low(m, x, j, v)

    def cold():
        return query(compile_forest(m, x, j), v)

    if transfer:

        def adaptive():
            return cold() if len(v) >= 1024 else direct()

        methods = {"low": direct, "cold": cold, "adaptive": adaptive}
    else:
        methods = {"low": direct, "cold": cold, "warm": lambda: query(comp, v)}
    answers, ms = timed(methods, rng)

    def direction(a):
        return np.where(a - original > 1e-9, 1, np.where(a - original < -1e-9, -1, 0))

    errors = []
    for got in answers.values():
        errors.append(float(np.max(np.abs(gold - got))))
        require(
            errors[-1] <= 1e-9 and np.array_equal(direction(got), direction(gold)),
            "Grid or direction mismatch",
        )
    return dict(n=n, n_queries=len(v), ms=ms, max_abs_error=max(errors))


def run():
    report = {"environment": environment(), "settings": {}}
    all_rows = []
    pilot_rng = random.Random(711)
    transfer_rng = random.Random(496)
    for name in SOURCES:
        X, y, sha = data(name)
        transfer = name == "energy"
        if transfer:
            s = int(0.75 * len(X))
            train, test, yr = X[:s], X[s:], y[:s]
            features = (
                np.random.default_rng(995).choice(X.shape[1], 6, replace=False).tolist()
            )
            families = [RandomForestRegressor, ExtraTreesRegressor]
        else:
            train, test, yr, _ = train_test_split(
                X, y, test_size=0.25, random_state=422
            )
            features = list(range(X.shape[1]))
            families = [RandomForestRegressor]
        cases = np.random.default_rng(12876 if transfer else 2246).choice(
            len(test), 24, replace=False
        )
        for cls in families:
            m = cls(n_estimators=64, max_depth=6, n_jobs=1, random_state=20261226).fit(
                train, yr
            )
            rows = []
            edges = 0
            max_edge_error = 0.0
            for i in cases:
                x = test[i]
                original = m.predict(x[None, :])[0]
                for j in features:
                    comp = compile_forest(m, x, j)
                    val = comp[0].astype(np.float32)
                    v = np.unique(
                        np.concatenate(
                            (
                                val,
                                np.nextafter(val, np.float32(-np.inf)),
                                np.nextafter(val, np.float32(np.inf)),
                                [x[j]],
                            )
                        )
                    ).astype(np.float32)
                    err = float(np.max(np.abs(query(comp, v) - native(m, x, j, v))))
                    require(err <= 1e-9, "Threshold-edge mismatch")
                    edges += len(v)
                    max_edge_error = max(err, max_edge_error)
                    for n in (16, 128, 1024):
                        result = check_grid(
                            m,
                            x,
                            j,
                            train[:, j].min(),
                            train[:, j].max(),
                            original,
                            comp,
                            n,
                            transfer,
                            transfer_rng if transfer else pilot_rng,
                        )
                        rows.append(
                            dict(
                                dataset=name,
                                model=cls.__name__,
                                case=int(i),
                                feature=j,
                                **result,
                            )
                        )
            info = {
                "archive_sha256": sha,
                "base_rows": len(cases),
                "edge_queries": edges,
                "edge_max_error": max_edge_error,
                "grids": {},
            }
            for n in (16, 128, 1024):
                r = [x for x in rows if x["n"] == n]
                info["grids"][str(n)] = {
                    "queries": sum(x["n_queries"] for x in r),
                    "max_abs_error": max(x["max_abs_error"] for x in r),
                    "median_ms": {
                        key: float(np.median([x["ms"][key] for x in r]))
                        for key in r[0]["ms"]
                    },
                    "paired": {
                        k: paired(r, k, "low", 1148, 3000)
                        for k in r[0]["ms"]
                        if k != "low"
                    },
                }
            report["settings"][name + "_" + cls.__name__] = info
            all_rows.extend(rows)
            print(name, cls.__name__, edges, flush=True)
    report["queries"] = sum(x["n_queries"] for x in all_rows)
    require(report["queries"] == 868992)
    save("regression", report, all_rows)


if __name__ == "__main__":
    run()
