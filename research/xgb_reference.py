"""Slow oracle using native predictors and splits read through get_dump."""

from __future__ import annotations

import json

import numpy as np
import xgboost as xgb
from measure import require
from oracle import exact_choice, points


def dump_splits(model):
    splits = [[] for _ in range(model.num_features())]
    for text in model.get_dump(dump_format="json"):
        stack = [json.loads(text)]
        while stack:
            node = stack.pop()
            if "leaf" in node:
                continue
            name = node["split"]
            require(
                name.startswith("f") and name[1:].isdigit(), "Non-positional feature"
            )
            splits[int(name[1:])].append(node["split_condition"])
            stack.extend(node["children"])
    return [np.unique(np.asarray(a, np.float32)) for a in splits]


def reference(model, splits, x, j, lo, hi, target, up):
    v = points(splits[j], x[j], lo, hi)
    edited = np.tile(x, (len(v), 1))
    edited[:, j] = v
    p = model.inplace_predict(edited, predict_type="value")
    margin = model.inplace_predict(edited, predict_type="margin")
    dm = xgb.DMatrix(edited, nthread=1, missing=np.nan)
    require(
        np.array_equal(p, model.predict(dm))
        and np.array_equal(margin, model.predict(dm, output_margin=True)),
        "Official dense and DMatrix paths disagree",
    )
    value = exact_choice(v, p, x[j], target, up)
    prob = None if value is None else float(p[v == value][0])
    return value, prob, v, p, margin


def verify(model, snapshot, splits, x, j, lo, hi, target, up, results):
    value, prob, v, p, margin = reference(model, splits, x, j, lo, hi, target, up)
    starts, scores, pred = snapshot.profile(x, j, lo, hi)
    require(
        starts[0] == lo and starts[-1] <= hi and np.all(starts[1:] > starts[:-1]),
        "Invalid partition",
    )
    require(
        np.isin(starts, v).all(),
        "An interval start is missing from the independent split set",
    )
    cells = np.searchsorted(starts, v, side="right") - 1
    require(np.array_equal(margin, scores[cells]), "Native margin mismatch")
    require(np.array_equal(p, pred[cells]), "Native probability mismatch")
    for name, r in results.items():
        require(
            r.value == value and r.probability == prob,
            f"{name} returned a different edit or score",
        )
        require(not r.pruned or value is None, f"{name} pruned a feasible query")
    return {
        "selected": value,
        "probability": prob,
        "oracle_points": len(v),
        "reachable_cells": len(starts),
        "min_probability": float(pred.min()),
        "max_probability": float(pred.max()),
    }
