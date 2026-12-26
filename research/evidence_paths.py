"""Independent finite path game for small binary XGBoost trees.

Enumerate coalitions on each path rather than use the model's TreeSHAP
implementation. The formulas use float64 and the text dump's covers.
"""

import json
import math
from functools import lru_cache

import numpy as np
from measure import require


@lru_cache(maxsize=9)
def game(width):
    """Coalition membership, consistency and the linear Shapley operator."""
    require(
        type(width) is int and 0 <= width <= 8, "Exponential path audit needs width <=8"
    )
    masks = np.arange(1 << width)
    contains = (masks[:, None] & (1 << np.arange(width))) != 0
    subset = (masks[:, None] & masks[None, :]) == masks[None, :]
    coef = np.zeros((len(masks), width), np.float64)
    for j in range(width):
        for mask in masks[~contains[:, j]]:
            size = int(mask).bit_count()
            weight = 1.0 / (width * math.comb(width - 1, size))
            coef[mask, j] = -weight
            coef[mask + (1 << j), j] = weight
    return contains, subset, coef


def path_values(q):
    """One row per agreement mask, one column per feature.

    At coalition S, unobserved paths use the product of branch weights
    outside S. A known, incompatible turn makes the leaf impossible.
    """
    contains, subset, coef = game(len(q))
    missing = np.prod(np.where(contains, 1.0, np.asarray(q, np.float64)), axis=1)
    return float(missing[0]), (subset * missing[None, :]) @ coef


def tree_attribution(root, rows):
    n, width = rows.shape
    baseline = 0.0
    contrib = np.zeros((n, width))
    end = np.zeros(n)
    leaves = 0
    repeated = 0

    def visit(node, path, probabilities):
        nonlocal baseline, leaves, repeated
        if "leaf" in node:
            value = float(node["leaf"])
            leaves += 1
            repeated += int(len(path) > len(probabilities))
            cols = list(probabilities)
            require(len(cols) <= 8)
            flags = np.zeros(n, dtype=np.int32)
            for k, j in enumerate(cols):
                matches = np.ones(n, dtype=bool)
                for f, cut, left in path:
                    if j == f:
                        matches &= (rows[:, j] < cut) == left
                flags += matches.astype(np.int32) << k
            weight, table = path_values(list(probabilities.values()))
            baseline += value * weight
            contrib[:, cols] += value * table[flags]
            end[flags == (1 << len(cols)) - 1] += value
            return
        key = node["split"]
        require(key.startswith("f") and key[1:].isdigit())
        j = int(key[1:])
        cut = np.float32(node["split_condition"])
        require(0 <= j < width and np.isfinite(cut) and node["cover"] > 0)
        children = {child["nodeid"]: child for child in node["children"]}
        for left, branch in ((True, "yes"), (False, "no")):
            child = children[node[branch]]
            p = dict(probabilities)
            p[j] = p.get(j, 1.0) * float(child["cover"]) / float(node["cover"])
            visit(child, path + [(j, cut, left)], p)

    visit(root, [], {})
    require(np.allclose(baseline + contrib.sum(1), end, atol=1e-10, rtol=0))
    return baseline, contrib, end, leaves, repeated


def path_oracle(model, rows):
    require(rows.dtype == np.float32 and rows.ndim == 2 and np.isfinite(rows).all())
    cfg = json.loads(model.save_config())["learner"]
    require(cfg["learner_train_param"]["objective"] == "binary:logistic")
    p = float(json.loads(cfg["learner_model_param"]["base_score"])[0])
    base = math.log(p / (1 - p))
    end = np.full(len(rows), base)
    values = np.zeros_like(rows, dtype=np.float64)
    paths = repeated = 0
    for raw in model.get_dump(dump_format="json", with_stats=True):
        b, c, e, n, r = tree_attribution(json.loads(raw), rows)
        base += b
        values += c
        end += e
        paths += n
        repeated += r
    require(np.allclose(base + values.sum(1), end, atol=1e-9, rtol=0))
    return base, values, end, paths, repeated
