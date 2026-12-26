"""Offline CPU replay of deliberately partial SHAP grouping and a cancellation control."""
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import shap
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.validate_grouped_shap import validate_grouped_sum
from shap_adapter import from_shap_explanation

NATIVE_TOL = 2e-5
GROUP_TOL = 1e-12


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(ex, native, names, row, target, unit, model_hash, reference_hash):
    return from_shap_explanation(
        ex, native_prediction=float(native), feature_ids=names,
        model_sha256=model_hash, reference_sha256=reference_hash,
        explainer="recorded source explainer",
        reference_semantics="recorded scalar source reference",
        row_id=row, target_id=target, unit=unit,
        include_inputs=False, abs_tol=NATIVE_TOL, rel_tol=NATIVE_TOL,
    ).to_local_v2_snapshot()


def check(grouped, original, native, mapping, target, unit, row, model_hash, reference_hash):
    original_names = list(original.feature_names)
    intended_names = list(dict.fromkeys(mapping.get(name, name) for name in original_names))
    source = snapshot(original, native, original_names, row, target, unit, model_hash, reference_hash)

    # Baselines independently consume source coordinates and explicit map, not
    # the grouping implementation. The per-group oracle is ordinary arithmetic.
    actual_names = list(grouped.feature_names)
    actual = dict(zip(actual_names, grouped.values[0]))
    expected = {
        name: math.fsum(float(original.values[0, i]) for i, feature in enumerate(original_names)
                        if mapping.get(feature, feature) == name)
        for name in intended_names
    }
    exact_groups = (len(actual_names) == len(actual) and set(actual) == set(expected))
    additivity = (actual_names == intended_names and math.isclose(
        native, float(grouped.base_values[0]) + math.fsum(grouped.values[0]),
        abs_tol=NATIVE_TOL, rel_tol=NATIVE_TOL,
    ))
    direct_group = exact_groups and all(
        math.isclose(float(actual[name]), expected[name], abs_tol=GROUP_TOL, rel_tol=GROUP_TOL)
        for name in intended_names
    )
    residual = abs(native-float(grouped.base_values[0])-math.fsum(grouped.values[0]))
    max_group_error = max(abs(float(actual[name])-expected[name]) for name in expected) if exact_groups else None
    adapter = group_guard = False
    try:
        candidate = snapshot(grouped, native, intended_names, row, target, unit, model_hash, reference_hash)
        adapter = True
        validate_grouped_sum(source, candidate, mapping)
        group_guard = True
    except ValueError:
        pass
    return {
        "additivity_accepts": bool(adapter), "group_guard_accepts": bool(group_guard),
        "simple_total_accepts": bool(additivity), "simple_group_arithmetic_matches": bool(direct_group),
        "native_abs_residual": residual, "max_group_error": max_group_error,
    }


def main():
    x, y = load_wine(return_X_y=True, as_frame=True)
    train, test = train_test_split(np.arange(len(x)), test_size=.25, random_state=816, stratify=y)
    ids = np.random.default_rng(911).choice(test, 24, replace=False)
    model = RandomForestClassifier(
        n_estimators=32, max_depth=4, random_state=2026, n_jobs=1,
    ).fit(x.iloc[train], y.iloc[train])
    native = model.predict_proba(x.iloc[ids])[:, 0]
    # In-run model/reference digests only, no pickle loading or distribution.
    model_hash = digest(pickle.dumps(model, protocol=5))
    reference_hash = digest(bytes.fromhex(model_hash) + b"".join(
        t.tree_.weighted_n_node_samples.tobytes() for t in model.estimators_
    ))
    explanation = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")(x.iloc[ids])
    names = list(x.columns)
    original = shap.Explanation(
        explanation.values[:, :, 0], base_values=explanation.base_values[:, 0],
        data=x.iloc[ids].values, feature_names=names,
    )
    mapping = {names[0]: names[1]}
    full = {**mapping, names[1]: names[1]}
    cases = {}
    for label, grouped, expected_map in (
        ("original", original, {}),
        ("partial", original.sum(axis=1, grouping=mapping), mapping),
        ("explicit", original.sum(axis=1, grouping=full), mapping),
    ):
        cases[label] = [check(
            grouped[i:i+1], original[i:i+1], native[i], expected_map,
            "class0", "probability", str(ids[i]), model_hash, reference_hash,
        ) for i in range(len(ids))]

    # Separate analytic control, not an additional Wine observation.
    features = ["x", "y", "z", "w"]
    weights = np.array([1., 2., 1., -2.])
    point = np.array([[3., 1., 1., 1.]])
    background = np.zeros((1, 4))

    def linear(rows):
        return np.asarray(rows) @ weights

    exact = shap.ExactExplainer(linear, background, feature_names=features)(point)
    if not np.allclose(exact.values[0], point[0]*weights, atol=GROUP_TOL, rtol=0):
        raise ValueError("analytic source disagrees with independently known contributions")
    prediction = float(linear(point)[0])
    partial = {"x": "y", "z": "w"}
    complete = {**partial, "y": "y", "w": "w"}
    analytical = {}
    for name, plan in (("partial", partial), ("explicit", complete)):
        result = exact.sum(axis=1, grouping=plan)
        analytical[name] = check(
            result, exact, prediction, partial, "linear", "raw", "analytic",
            digest(weights.tobytes()), digest(background.tobytes()),
        )
        analytical[name]["attributions"] = dict(zip(result.feature_names, map(float, result.values[0])))

    flags = ("additivity_accepts", "group_guard_accepts", "simple_total_accepts",
             "simple_group_arithmetic_matches")
    counts = {label: {key: sum(r[key] for r in rows) for key in flags}
              for label, rows in cases.items()}
    summary = {
        "shap": shap.__version__, "n_distinct_holdout": len(ids),
        "counts": counts,
        "max_native_residual_by_condition": {key: max(r["native_abs_residual"] for r in rows)
                                            for key, rows in cases.items()},
        "max_group_error_by_condition": {key: max(r["max_group_error"] for r in rows)
                                         for key, rows in cases.items()},
        "analytic": analytical,
    }
    # These expected statuses intentionally pin affected versions. A future
    # upstream fix can change the partial-map outcomes; it is not a failure
    # of the guard. Run the prescribed version for this specific replay.
    passed = (all(counts[label][key] == 24 for label in ("original", "explicit") for key in flags)
              and all(counts["partial"][key] == 0 for key in flags)
              and analytical["partial"]["additivity_accepts"]
              and analytical["partial"]["simple_total_accepts"]
              and not analytical["partial"]["group_guard_accepts"]
              and not analytical["partial"]["simple_group_arithmetic_matches"]
              and all(analytical["explicit"][key] for key in flags))
    summary["expected_affected_version_checks_passed"] = bool(passed)
    print(json.dumps(summary, allow_nan=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
