"""Run the negative Python trial or the native follow-up, with a separate oracle."""

from __future__ import annotations

import argparse
import hashlib
import random

import numpy as np
from measure import bench, checksum, environment, paired, require, save, timed
from oracle import exact_choice, native_points
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn_slice import (
    candidate,
    check_model,
    exact_baseline,
    global_cuts,
    native,
    reachable_cuts,
)
from sources import SOURCES, data

TRIALS = {
    "python": dict(
        trees=64,
        depth=6,
        model=20261226,
        split=92814,
        rows=6221,
        features=771,
        order=778,
    ),
    "native": dict(
        trees=128,
        depth=8,
        model=20261227,
        split=10462,
        rows=9091,
        features=10299,
        order=12876,
    ),
}
MODELS = (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier)


def split(name, cfg):
    x, y, sha = data(name)
    if name == "energy":
        i = int(0.75 * len(x))
        train, test, train_y = x[:i], x[i:], y[:i]
    else:
        train, test, train_y, _ = train_test_split(
            x, y, test_size=0.25, random_state=cfg["split"]
        )
    label = 6.0 if name == "wine-red" else float(np.median(train_y))
    return (
        train,
        test,
        (train_y >= label).astype(int),
        {
            "archive_sha256": sha,
            "label_threshold": label,
            "train": len(train),
            "test": len(test),
        },
    )


def fit(cls, cfg, train, y):
    m = cls(
        n_estimators=cfg["trees"],
        max_depth=cfg["depth"],
        random_state=cfg["model"],
        **({} if cls is GradientBoostingClassifier else {"n_jobs": 1}),
    ).fit(train, y)
    check_model(m)
    return m


def model_digest(model):
    """Identity of fitted tree arrays and any constant prior, in tree order."""
    h = hashlib.sha256(type(model).__name__.encode("ascii"))
    if isinstance(model, GradientBoostingClassifier):
        h.update(model.init_.class_prior_.tobytes())
        h.update(float(model.learning_rate).hex().encode("ascii"))
    for estimator in np.ravel(model.estimators_):
        tree = estimator.tree_
        h.update(tree.node_count.to_bytes(8, "little"))
        for array in (
            tree.feature,
            tree.children_left,
            tree.children_right,
            tree.threshold,
            tree.value,
        ):
            h.update(array.tobytes())
    return h.hexdigest()


def methods(m, prepared, x, j, lo, hi, t, up, gs):
    if prepared is not None:
        from sklearn_native import solve

        return {
            k: lambda k=k: solve(prepared, x, j, lo, hi, t, up, k, gs)
            for k in ("global", "reachable", "compiled", "sklearn_low")
        }
    return {
        "global": lambda: exact_baseline(m, x, j, gs, lo, hi, t, up),
        "reachable": lambda: exact_baseline(
            m, x, j, reachable_cuts(m, x, j), lo, hi, t, up
        ),
        "compiled": lambda: candidate(m, x, j, lo, hi, t, up),
    }


def verify(m, x, j, lo, hi, t, up, results):
    ov, op = native_points(m, x, j, lo, hi)
    gold = exact_choice(ov, op, x[j], t, up)
    errors = {}
    fallback = {}
    cells = {}
    for name, (value, v, p, count) in results.items():
        expected = native(m, x, j, v)
        errors[name] = float(np.max(np.abs(expected - p)))
        require(errors[name] <= 1e-9, f"{name} probability mismatch")
        require(
            exact_choice(v, expected, x[j], t, up) == value == gold,
            f"{name} nearest value mismatch",
        )
        cells[name] = len(v)
        fallback[name] = count
    require(
        cells["compiled"] == cells["reachable"] <= cells["global"],
        "Partition counts differ",
    )
    return {
        "selected": gold,
        "oracle_points": len(ov),
        "cells": cells,
        "fallback": fallback,
        "errors": errors,
    }


def summarize(rows):
    keys = tuple(rows[0]["ms"])
    return {
        "queries": len(rows),
        "feasible": sum(r["selected"] is not None for r in rows),
        "median_ms": {k: float(np.median([r["ms"][k] for r in rows])) for k in keys},
        "paired": {k: paired(rows, "compiled", k) for k in keys if k != "compiled"},
        "cells": {k: sum(r["cells"][k] for r in rows) for k in keys},
        "near_target_rechecks": {k: sum(r["fallback"][k] for r in rows) for k in keys},
        "max_abs_error": max(max(r["errors"].values()) for r in rows),
    }


def run(trial):
    cfg = TRIALS[trial]
    rng = random.Random(cfg["order"])
    records = []
    report = {
        "trial": trial,
        "environment": environment(),
        "seeds_and_sizes": cfg,
        "datasets": {},
    }
    if trial == "native":
        from sklearn_native import Prepared
    for name in SOURCES:
        train, test, y, meta = split(name, cfg)
        cases = np.random.default_rng(cfg["rows"]).choice(len(test), 16, replace=False)
        features = (
            np.random.default_rng(cfg["features"])
            .choice(train.shape[1], 4, replace=False)
            .tolist()
        )
        meta.update({"base_rows": len(cases), "features": features, "families": {}})
        report["datasets"][name] = meta
        bounds = {j: (train[:, j].min(), train[:, j].max()) for j in features}
        for cls in MODELS:
            rows = []
            m, fit_ms = bench(lambda: fit(cls, cfg, train, y))
            pm, setup = bench(lambda: Prepared(m)) if trial == "native" else (None, 0.0)
            global_by_j, global_setup = bench(
                lambda: {j: global_cuts(m, j) for j in features}
            )
            for case in cases:
                x = np.ascontiguousarray(test[case], dtype=np.float32)
                base, base_ms = bench(lambda: float(m.predict_proba(x[None, :])[0, 1]))
                up = base < 0.5
                target = 0.6 if up else 0.4
                for j in features:
                    lo, hi = bounds[j]
                    fns = methods(m, pm, x, j, lo, hi, target, up, global_by_j[j])
                    answers, ms = timed(fns, rng)
                    result = verify(m, x, j, lo, hi, target, up, answers)
                    rows.append(
                        {
                            "dataset": name,
                            "model": cls.__name__,
                            "case": int(case),
                            "feature": j,
                            "up": up,
                            "target": target,
                            "ms": ms,
                            "base_ms": base_ms,
                            **result,
                        }
                    )
            info = summarize(rows)
            info.update(
                tree_arrays_sha256=model_digest(m),
                fit_ms=fit_ms,
                flatten_ms=setup,
                global_setup_ms=global_setup,
                base_median_ms=float(np.median([r["base_ms"] for r in rows])),
            )
            meta["families"][cls.__name__] = info
            records.extend(rows)
            print(
                name,
                cls.__name__,
                info["feasible"],
                round(info["paired"]["reachable"]["median_saving"], 4),
                flush=True,
            )
    totals = {
        "queries": len(records),
        "base_rows": sum(m["base_rows"] for m in report["datasets"].values()),
        "feasible": sum(r["selected"] is not None for r in records),
        "oracle_points": sum(r["oracle_points"] for r in records),
        "max_abs_error": max(max(r["errors"].values()) for r in records),
        "global_cells": sum(r["cells"]["global"] for r in records),
        "reachable_cells": sum(r["cells"]["reachable"] for r in records),
        "choices_sha256": checksum(
            [
                [
                    r[k]
                    for k in (
                        "dataset",
                        "model",
                        "case",
                        "feature",
                        "up",
                        "target",
                        "selected",
                    )
                ]
                for r in records
            ]
        ),
    }
    require(totals["queries"] == 576 and totals["base_rows"] == 48)
    report["totals"] = totals
    print(totals)
    save("sklearn_" + trial, report, records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", choices=tuple(TRIALS))
    run(cli.parse_args().trial)
