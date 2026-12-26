"""Trusted in-memory, single-output CPU XGBoost 3.1.3 snapshots.

Train with a positional float32 matrix and NaN missing values. Keep the
Booster unchanged after preparation. No arbitrary checkpoint loading.
"""

from __future__ import annotations

import ctypes as c
import hashlib
import json
import math
import numbers
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xgboost as xgb
from measure import require
from sklearn_slice import nearest, segment_reps

VERSION = "3.1.3"
MODES = {"walk": 0, "reachable": 1, "bounded": 2, "ordered": 3}
NODE = np.dtype(
    [
        ("left", np.int32),
        ("right", np.int32),
        ("feature", np.int32),
        ("missing", np.int32),
        ("value", np.float32),
    ],
    align=True,
)


class NativeAnswer(c.Structure):
    _fields_ = [
        ("value", c.c_float),
        ("probability", c.c_float),
        ("margin", c.c_float),
        ("visits", c.c_int32),
        ("pruned", c.c_int32),
    ]


@dataclass(frozen=True, slots=True)
class Result:
    value: float | None
    probability: float | None
    visits: int
    pruned: bool = False
    rechecked: bool = False


lib = c.CDLL(str(Path(__file__).resolve().with_name("xgb_slice.so")))
P, I, F = c.c_void_p, c.c_int32, c.c_float
prefix = [P, P, I, I, F, P, I, F, F]
lib.xq_intercept.argtypes = [F]
lib.xq_intercept.restype = F
lib.xq_solve.argtypes = prefix + [c.c_double, I, I, c.POINTER(NativeAnswer)]
lib.xq_solve.restype = I
lib.xq_profile.argtypes = prefix + [P, P, P, I]
lib.xq_profile.restype = I
require(NODE.itemsize == c.sizeof(NativeAnswer) == 20, "Unsupported ABI")


def check_context(x, j, width, lo, hi):
    require(
        type(x) is np.ndarray
        and x.dtype == np.float32
        and x.shape == (width,)
        and x.flags.c_contiguous
        and x.flags.aligned,
        "Use a contiguous, aligned positional float32 row",
    )
    require(
        type(j) is int and 0 <= j < width,
        "Feature index must be a valid Python integer",
    )
    require(
        math.isfinite(x[j]) and not np.isinf(x).any(),
        "Missing editable value or infinite input",
    )
    for v in (lo, hi):
        require(
            isinstance(v, numbers.Real)
            and not isinstance(v, (bool, np.bool_))
            and math.isfinite(v)
            and float(np.float32(v)) == float(v),
            "Bounds must be finite float32 values",
        )
    require(float(lo) <= float(hi), "Bounds are reversed")


def check_target(target, up):
    require(
        isinstance(target, numbers.Real)
        and not isinstance(target, (bool, np.bool_))
        and 0.0 <= float(target) <= 1.0
        and type(up) is bool,
        "Invalid probability or comparison",
    )


def checked_model(booster):
    require(
        xgb.__version__ == VERSION and type(booster) is xgb.Booster,
        "This experiment requires a fitted xgboost.Booster version " + VERSION,
    )
    require(
        booster.feature_names is None and booster.feature_types is None,
        "Train with a positional matrix without column metadata",
    )
    require(
        booster.attr("best_iteration") is None,
        "Early-stopping iteration range is ambiguous",
    )
    cfg = json.loads(booster.save_config())["learner"]
    train = cfg["learner_train_param"]
    require(
        cfg["generic_param"]["device"] == "cpu"
        and train["objective"] == "binary:logistic"
        and train["booster"] == "gbtree"
        and train["multi_strategy"] == "one_output_per_tree",
        "Expected binary:logistic with scalar CPU gbtree",
    )
    raw = booster.save_raw(raw_format="json")
    model = json.loads(raw)
    require(model["version"] == [3, 1, 3])
    learner = model["learner"]
    p = learner["learner_model_param"]
    width = int(p["num_feature"])
    require(
        p["num_class"] == "0" and p["num_target"] == "1" and 0 < width < 2**31,
        "Expected a single binary output",
    )
    base = json.loads(p["base_score"])
    require(
        isinstance(base, list) and len(base) == 1 and 0 < float(base[0]) < 1,
        "Unsupported base score",
    )
    intercept = lib.xq_intercept(float(base[0]))
    require(math.isfinite(intercept), "Non-finite base logit")
    gb = learner["gradient_booster"]
    require(
        gb["name"] == "gbtree" and learner["objective"]["name"] == "binary:logistic"
    )
    info = gb["model"]
    trees = info["trees"]
    count = len(trees)
    param = info["gbtree_model_param"]
    require(
        param["num_parallel_tree"] == "1"
        and 0 < count < 2**30
        and count == int(param["num_trees"])
        and info["tree_info"] == [0] * count
        and info["iteration_indptr"] == list(range(count + 1)),
        "Parallel trees or unsupported iteration layout",
    )
    return trees, width, intercept, hashlib.sha256(raw).hexdigest()


def pack(trees, width):
    """Check the full tree topology before passing indices to the C++ ABI."""
    sizes = [int(t["tree_param"]["num_nodes"]) for t in trees]
    require(
        min(sizes) > 0 and sum(sizes) < 2**31, "Tree storage exceeds the index domain"
    )
    nodes = np.empty(sum(sizes), NODE)
    roots = np.empty(len(trees), np.int32)
    offset = 0
    for tree_id, (tree, n) in enumerate(zip(trees, sizes, strict=True)):
        p = tree["tree_param"]
        require(
            tree["id"] == tree_id
            and int(p["num_feature"]) == width
            and p["num_deleted"] == "0"
            and p["size_leaf_vector"] == "1"
            and tree["split_type"] == [0] * n
            and not tree["categories"],
            "Unsupported tree structure or categorical split",
        )
        roots[tree_id] = offset
        cols = (
            "left_children",
            "right_children",
            "split_indices",
            "default_left",
            "split_conditions",
        )
        require(all(len(tree[c]) == n for c in cols), "Invalid node array lengths")
        view = nodes[offset : offset + n]
        weights = np.asarray(tree["split_conditions"], np.float32)
        require(np.isfinite(weights).all(), "Non-finite split or weight")
        view["value"] = weights
        # Trees from the supported serializer are in parent-before-child order.
        depth = [-1] * n
        depth[0] = 0
        for i, (l, r, j, dl) in enumerate(
            zip(*(tree[key] for key in cols[:4]), strict=True)
        ):
            require(
                type(l) is int
                and type(r) is int
                and type(j) is int
                and dl in (0, 1)
                and 0 <= depth[i] <= 128,
                "Malformed or overly deep tree",
            )
            if l == -1:
                require(r == -1, "Malformed leaf")
                view[i] = (-1, -1, -1, -1, weights[i])
            else:
                require(
                    i < l < n
                    and i < r < n
                    and l != r
                    and 0 <= j < width
                    and depth[l] == depth[r] == -1,
                    "Invalid child or feature",
                )
                depth[l] = depth[r] = depth[i] + 1
                view[i] = (
                    offset + l,
                    offset + r,
                    j,
                    offset + (l if dl else r),
                    weights[i],
                )
        offset += n
    nodes.flags.writeable = False
    roots.flags.writeable = False
    return nodes, roots


def batch(booster, x, j, values):
    xx = np.repeat(x[None, :], len(values), axis=0)
    xx[:, j] = values
    return booster.inplace_predict(xx)


def official(booster, x, j, lo, hi, target, up, cuts):
    """Official predictor on all global cells, with cached cuts."""
    check_context(x, j, booster.num_features(), lo, hi)
    check_target(target, up)
    return _official(booster, x, j, lo, hi, target, up, cuts)


def _official(booster, x, j, lo, hi, target, up, cuts):
    v = segment_reps(cuts, x[j], lo, hi)
    p = batch(booster, x, j, v)
    # Promote explicitly so a binary64 target is never silently rounded down.
    p64 = p.astype(np.float64)
    good = p64 >= float(target) if up else p64 <= float(target)
    value = nearest(v[good], x[j])
    prob = None if value is None else float(p[np.searchsorted(v, value)])
    return Result(value, prob, len(p))


def global_cuts(booster):
    """Fast setup for the official control only. No native packing."""
    trees, width, _, _ = checked_model(booster)
    indices = np.concatenate(
        [np.asarray(t["split_indices"], dtype=np.int32) for t in trees]
    )
    val = np.concatenate(
        [np.asarray(t["split_conditions"], dtype=np.float32) for t in trees]
    )
    active = np.concatenate([np.asarray(t["left_children"]) >= 0 for t in trees])
    return [np.unique(val[active & (indices == j)]) for j in range(width)]


class Snapshot:
    """One immutable view of an unmodified, trusted, fitted CPU Booster."""

    def __init__(self, booster):
        trees, self.width, base, self.digest = checked_model(booster)
        self._nodes, self._roots = pack(trees, self.width)
        self._model = booster
        self._args = (
            self._nodes.ctypes.data,
            self._roots.ctypes.data,
            len(trees),
            self.width,
            base,
        )

    def profile(self, x, j, lo, hi):
        """Return cell starts, native-order margins and class-1 probabilities."""
        check_context(x, j, self.width, lo, hi)
        capacity = 1 + len(self._nodes)
        out = np.empty((3, capacity), np.float32)
        n = lib.xq_profile(
            *self._args,
            x.ctypes.data,
            j,
            lo,
            hi,
            *(a.ctypes.data for a in out),
            capacity,
        )
        require(0 < n <= capacity, "Profile kernel rejected the input")
        return tuple(a[:n].copy() for a in out)

    def solve(self, x, j, lo, hi, target, up, mode="ordered"):
        check_context(x, j, self.width, lo, hi)
        check_target(target, up)
        require(mode in MODES, "Unknown search method")
        out = NativeAnswer()
        status = lib.xq_solve(
            *self._args, x.ctypes.data, j, lo, hi, target, up, MODES[mode], c.byref(out)
        )
        require(status in (0, 1, 2), "Search kernel rejected the input")
        if status == 2:
            # Rare near-threshold path. Recompute every global cell with
            # the official predictor. Include cut discovery in query time.
            active = self._nodes["feature"] == j
            cuts = np.unique(self._nodes["value"][active])
            result = _official(self._model, x, j, lo, hi, target, up, cuts)
            return Result(
                result.value,
                result.probability,
                out.visits + result.visits,
                False,
                True,
            )
        return Result(
            out.value if status else None,
            out.probability if status else None,
            out.visits,
            bool(out.pruned),
        )
