"""Optional, offline-at-runtime native SHAP adapter check on packaged UCI Wine.

Install requirements-native-wine.txt into a separate Python 3.12 environment.
This is an engineering replay of 24 distinct held-out rows under four model
output configurations (96 records), not an independent research performance
benchmark. No external dataset, private input, network or paid API at runtime.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
import pickle
import platform
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import shap
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import DMatrix, XGBClassifier

from shap_adapter import from_shap_explanation
from shap_local_v2 import describe_v2, load_v2_snapshot
from shap_narrative import load_record


PINS = {
    "numpy": "2.3.5", "pandas": "2.2.3", "scipy": "1.17.0",
    "scikit-learn": "1.8.0", "xgboost": "3.1.3", "shap": "0.52.0",
    "numba": "0.63.1", "llvmlite": "0.46.0", "slicer": "0.0.8",
    "cloudpickle": "3.1.2", "tqdm": "4.67.1", "packaging": "26.4",
    "joblib": "1.5.3", "threadpoolctl": "3.6.0",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def matrix_hash(frame):
    names = json.dumps(list(frame.columns), separators=(",", ":")).encode()
    return digest(names + np.ascontiguousarray(frame.to_numpy(), dtype="<f8").tobytes())


def model_hash(model):
    if isinstance(model, XGBClassifier):
        return digest(bytes(model.get_booster().save_raw(raw_format="json")))
    # Local in-run fingerprint only. No model is saved or downloaded.
    return digest(pickle.dumps(model, protocol=5))


def manual_record(explanation, output_index, unit):
    """Unsafe control: prediction reconstructed from supplied values, not model."""
    values = np.asarray(explanation.values)[0]
    bases = np.asarray(explanation.base_values)
    attrs = values if output_index is None else values[:, output_index]
    base = float(bases.reshape(-1)[0] if output_index is None else bases[0, output_index])
    return {
        "base": base, "prediction": base + math.fsum(map(float, attrs)), "unit": unit,
        "features": [{"name": name, "shap": float(value)}
                     for name, value in zip(explanation.feature_names, attrs)],
    }


def evaluate(explanation, native, options, index=None, outputs=None):
    """Score manual schema acceptance, original v1 export, and opt-in v2."""
    opts = dict(options, native_prediction=float(native))
    if index is not None:
        opts.update(output_index=index, output_ids=outputs)
    manual = manual_record(explanation, index, opts["unit"])
    row = {"native_residual": abs(float(native) - manual["prediction"])}
    try:
        load_record(manual)
        row["manual_accept"] = True
    except ValueError:
        row["manual_accept"] = False
    try:
        strict = from_shap_explanation(explanation, **opts)
        row["v1_export"] = strict.v1_compatible
    except ValueError:
        row["v1_export"] = False
    try:
        bounded = from_shap_explanation(explanation, **opts, abs_tol=2e-5, rel_tol=2e-5)
    except ValueError as exc:
        row.update(v2_export=False, reason=str(exc))
    else:
        snapshot = json.loads(json.dumps(bounded.to_local_v2_snapshot(), allow_nan=False))
        load_v2_snapshot(snapshot)
        assert snapshot["record"]["prediction"] == float(native)
        assert describe_v2(snapshot)["native_prediction"] == float(native)
        assert bounded.v1_compatible == row["v1_export"]
        row["v2_export"] = True
    return row


def options(model, ref, explainer, names, target, unit, row_id):
    return {
        "model_sha256": model_hash(model), "reference_sha256": ref,
        "explainer": f"SHAP={shap.__version__};TreeExplainer;{explainer.feature_perturbation};model_output={explainer.model.model_output}",
        "reference_semantics": explainer.feature_perturbation,
        "feature_ids": names, "target_id": target, "unit": unit, "row_id": row_id,
    }


def run_wine():
    X, y = load_wine(return_X_y=True, as_frame=True)
    train, heldout = train_test_split(np.arange(len(X)), test_size=.25, stratify=y, random_state=814)
    picks = np.random.default_rng(117).choice(heldout, 24, replace=False)
    assert len(set(picks)) == 24 and not set(picks) & set(train)
    Xt, bg = X.iloc[train], X.iloc[train[:32]]
    names = list(X.columns)
    yb = (y == 1).astype(int)
    xb = XGBClassifier(n_estimators=24, max_depth=3, n_jobs=1, random_state=19,
                       objective="binary:logistic").fit(Xt, yb.iloc[train])
    xm = XGBClassifier(n_estimators=24, max_depth=3, n_jobs=1, random_state=19,
                       objective="multi:softprob", num_class=3).fit(Xt, y.iloc[train])
    rf = RandomForestClassifier(n_estimators=24, max_depth=3, n_jobs=1,
                                random_state=19).fit(Xt, y.iloc[train])
    specs = [
        ("xgb_binary_raw", xb,
         shap.TreeExplainer(xb, feature_perturbation="tree_path_dependent", model_output="raw"),
         "log_odds", digest(("implicit_tree_cover:" + model_hash(xb)).encode()), None),
        ("xgb_binary_probability", xb,
         shap.TreeExplainer(xb, data=bg, feature_perturbation="interventional", model_output="probability"),
         "probability", matrix_hash(bg), None),
        ("xgb_multiclass_raw", xm,
         shap.TreeExplainer(xm, feature_perturbation="tree_path_dependent", model_output="raw"),
         "raw", digest(("implicit_tree_cover:" + model_hash(xm)).encode()), ["class:0", "class:1", "class:2"]),
        ("rf_multiclass_probability", rf,
         shap.TreeExplainer(rf, data=bg, feature_perturbation="interventional", model_output="raw"),
         "probability", matrix_hash(bg), ["class:0", "class:1", "class:2"]),
    ]
    summary = {}
    for name, model, explainer, unit, ref, ids in specs:
        rows = []
        for i in picks:
            xx = X.iloc[[i]]
            # Deliberately disable backend additivity checking for this diagnostic
            # comparison ONLY. The adapter checks native output independently.
            explanation = explainer(xx, check_additivity=False)
            if name == "xgb_binary_raw":
                native = model.get_booster().predict(DMatrix(xx), output_margin=True)[0]
                index, target = None, "class:1"
            elif name == "xgb_binary_probability":
                native = model.predict_proba(xx)[0, 1]
                index, target = None, "class:1"
            else:
                index = int(np.argmax(model.predict_proba(xx)[0]))
                target = ids[index]
                native = (model.get_booster().predict(DMatrix(xx), output_margin=True)[0, index]
                          if name == "xgb_multiclass_raw" else model.predict_proba(xx)[0, index])
            row = evaluate(explanation, native,
                           options(model, ref, explainer, names, target, unit, f"wine:{i}"), index, ids)
            rows.append(row)
        summary[name] = {
            "records": len(rows), "manual_accept": sum(r["manual_accept"] for r in rows),
            "strict_v1_export": sum(r["v1_export"] for r in rows),
            "native_v2_export": sum(r["v2_export"] for r in rows),
            "max_native_residual": max(r["native_residual"] for r in rows),
            "native_v2_rejection_reasons": [r["reason"] for r in rows if not r["v2_export"]],
        }
    return {
        "data": "UCI Wine, sklearn packaged data (doi:10.24432/C5PC7J)",
        "dataset_sha256": matrix_hash(X), "train_rows": len(train), "heldout_pool": len(heldout),
        "heldout_rows": picks.tolist(), "independent_heldout_rows": len(picks), "configuration_records": 96,
        "train_only_background_rows": 32, "background_sha256": matrix_hash(bg), "configurations": summary,
        "totals": {k: sum(v[k] for v in summary.values()) for k in
                   ("records", "manual_accept", "strict_v1_export", "native_v2_export")},
    }


def synthetic_threshold_control():
    """A separate synthetic diagnostic; not included in the 96 Wine records."""
    low = np.nextafter(np.float32(10.), np.float32(np.inf))
    high = np.nextafter(low, np.float32(np.inf))
    X = pd.DataFrame({"feature": [low, low, high, high]}, dtype=np.float32)
    model = DecisionTreeClassifier(max_depth=1, random_state=4).fit(X, [0, 0, 1, 1])
    bg = pd.DataFrame({"feature": [low]}, dtype=np.float32)
    row = pd.DataFrame({"feature": [high]}, dtype=np.float32)
    explainer = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional", model_output="raw")
    explanation = explainer(row, check_additivity=False)
    return evaluate(explanation, model.predict_proba(row)[0, 1],
                    options(model, matrix_hash(bg), explainer, ["feature"], "class:1", "probability", "synthetic-threshold"),
                    1, ["class:0", "class:1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-environment-variation", action="store_true",
                        help="explicitly run another version; results are not the pinned-release reproduction")
    args = parser.parse_args()
    pins = dict(PINS)
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        pins["nvidia-nccl-cu12"] = "2.28.9"
    versions = {}
    for name in pins:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    mismatches = {name: {"expected": pins[name], "actual": got}
                  for name, got in versions.items() if got != pins[name]}
    if sys.version_info[:2] != (3, 12):
        mismatches["python"] = {"expected": "3.12", "actual": platform.python_version()}
    if mismatches and not args.allow_environment_variation:
        parser.error("pin mismatch; install requirements-native-wine.txt or explicitly use --allow-environment-variation")
    print(json.dumps({
        "scope": "native-output engineering replay, not a new attribution method or statistical performance benchmark",
        "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
        "versions": versions, "pinned_version_match": not mismatches, "version_mismatches": mismatches,
        "wine": run_wine(), "separate_synthetic_threshold_control": synthetic_threshold_control(),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
