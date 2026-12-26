"""Offline-at-runtime integration replay with CLE-SH 1.0.0 and UCI Concrete."""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import pickle
import platform
import sys
import warnings
import zipfile
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import shap
from clesh import CLEConfig, Explainer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shap_adapter import from_shap_explanation

ARCHIVE_SHA256 = "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
NAMES = ["cement", "slag", "fly_ash", "water", "superplasticizer",
         "coarse_aggregate", "fine_aggregate", "age"]
TOL = 2e-5


def digest(data):
    return hashlib.sha256(data).hexdigest()


def direct_check(explanation, prediction):
    """Simple matched baseline: feature identity/order and independent additivity."""
    attrs = np.asarray(explanation.values)[0]
    reconstruction = float(explanation.base_values[0]) + math.fsum(attrs)
    return (list(explanation.feature_names) == NAMES
            and math.isclose(prediction, reconstruction, abs_tol=TOL, rel_tol=TOL))


def analyze(frame, values):
    """Unmodified documented CLE-SH workflow."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        analysis = Explainer(
            X=frame, shap_values=values,
            config=CLEConfig(candidate_num_min=2, candidate_num_max=8, manual_num=0),
        ).analyze()
    return {
        "ranking": list(zip(analysis.feature_importance.feature,
                             analysis.feature_importance.importance.astype(float))),
        "selected": analysis.selected_features,
        "univariate_count": len(analysis.univariate_results),
        "interaction_count": len(analysis.interaction_results),
        "warning_types": sorted({type(w.message).__name__ for w in ws}),
    }


def run(archive):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("UCI archive SHA256 does not match the pinned public dataset")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        frame = pd.read_excel(io.BytesIO(z.read("Concrete_Data.xls")), engine="xlrd")
    frame.columns = NAMES + ["strength"]
    train, holdout = train_test_split(frame, test_size=.25, random_state=818)
    holdout = holdout.sample(n=80, random_state=417)
    x = train[NAMES]
    xt = holdout[NAMES]
    model = RandomForestRegressor(
        n_estimators=64, max_depth=6, random_state=2026, n_jobs=1,
    ).fit(x, train["strength"])
    native = model.predict(xt)
    explanation = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")(xt)
    values = np.asarray(explanation.values)
    if values.shape != (80, 8):
        raise ValueError("unexpected native explanation shape")

    # Local run fingerprints only: we never load or distribute pickle files.
    model_digest = digest(pickle.dumps(model, protocol=5))
    cover_digest = digest(b"".join(
        tree.tree_.weighted_n_node_samples.astype("<f8").tobytes()
        for tree in model.estimators_
    ))
    reference_digest = digest(bytes.fromhex(model_digest) + bytes.fromhex(cover_digest))

    def adapt(row, source, prediction, order="reject", strict=False):
        tolerance = {} if strict else {"abs_tol": TOL, "rel_tol": TOL}
        try:
            return from_shap_explanation(
                source, native_prediction=float(prediction), feature_ids=NAMES,
                model_sha256=model_digest, reference_sha256=reference_digest,
                explainer="shap.TreeExplainer",
                reference_semantics="tree_path_dependent_training_cover",
                row_id=str(xt.index[row]), target_id="compressive_strength_MPa",
                unit="raw", batched=True, order_policy=order,
                include_inputs=True, **tolerance,
            )
        except ValueError:
            return None

    good, corrected, direct_corrected, rows = [], [], [], []
    for i in range(len(xt)):
        other = len(xt)-1-i
        original = explanation[i:i+1]
        deliberately_reversed = shap.Explanation(
            values=values[i:i+1, ::-1], base_values=explanation.base_values[i:i+1],
            data=xt.to_numpy()[i:i+1, ::-1], feature_names=NAMES[::-1],
        )
        clean = adapt(i, original, native[i])
        strict = adapt(i, original, native[i], strict=True)
        default_reverse = adapt(i, deliberately_reversed, native[i])
        aligned = adapt(i, deliberately_reversed, native[i], order="align")
        wrong_row = explanation[other:other+1]
        wrong_scale = native[i]*145.0377377
        if clean is not None:
            good.append(clean.attributions)
        if aligned is not None:
            corrected.append(aligned.attributions)
        positions = [list(deliberately_reversed.feature_names).index(name) for name in NAMES]
        direct_corrected.append(deliberately_reversed.values[0, positions])
        rows.append({
            "correct": clean is not None,
            "strict": strict is not None,
            "strict_v1": bool(strict and strict.v1_compatible),
            "reordered_refused": default_reverse is None,
            "aligned": aligned is not None,
            "row_refused": adapt(i, wrong_row, native[i]) is None,
            "scale_refused": adapt(i, original, wrong_scale) is None,
            "row_exact_pred_collision": bool(native[i] == native[other]),
            "baseline_clean_ok": direct_check(original, float(native[i])),
            "baseline_row_refused": not direct_check(wrong_row, float(native[i])),
            "baseline_scale_refused": not direct_check(original, float(wrong_scale)),
            "plain_reordered_refused": not direct_check(deliberately_reversed, float(native[i])),
            "clean_residual": float(native[i]) - (
                float(original.base_values[0]) + math.fsum(values[i])
            ),
        })

    counts = {key: sum(row[key] for row in rows) for key in rows[0]
              if isinstance(rows[0][key], bool)}
    matrix_exact = bool(np.array_equal(values, good) and np.array_equal(good, corrected))
    baseline_exact = bool(np.array_equal(values, direct_corrected))
    analyses = {}
    if len(corrected) == len(xt):
        for key, matrix in (
            ("correct", values), ("wrong_columns", values[:, ::-1]),
            ("adapter_aligned", np.asarray(corrected)), ("wrong_rows", values[::-1]),
        ):
            analyses[key] = analyze(xt, matrix)

    passed = (
        all(counts[key] == 80 for key in counts if key != "row_exact_pred_collision")
        and counts["row_exact_pred_collision"] == 0
        and matrix_exact and baseline_exact and len(analyses) == 4
        and analyses["correct"]["ranking"] == analyses["adapter_aligned"]["ranking"]
        and analyses["correct"]["ranking"] != analyses["wrong_columns"]["ranking"]
        and all(r["univariate_count"] == r["interaction_count"] == 8 for r in analyses.values())
    )
    return {
        "paper": "https://doi.org/10.1109/ACCESS.2026.3654890",
        "source": "https://doi.org/10.24432/C5PK67",
        "source_sha256": digest(archive),
        "n_train": len(train), "n_holdout": len(holdout),
        "test_rmse": float(np.sqrt(np.mean((native-holdout.strength.to_numpy())**2))),
        "versions": {p: version(p) for p in (
            "numpy", "pandas", "scikit-learn", "shap", "cle-sh", "xlrd"
        )},
        "python": platform.python_version(),
        "counts": counts,
        "max_clean_residual": max(abs(row["clean_residual"]) for row in rows),
        "matrix_exact": matrix_exact,
        "name_aligned_baseline_exact": baseline_exact,
        "results": analyses,
        "checks_passed": bool(passed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_zip", type=Path, help="Official UCI Concrete archive")
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON (no raw rows)")
    args = parser.parse_args()
    try:
        result = run(args.dataset_zip.read_bytes())
        output = json.dumps(result, allow_nan=False, indent=2)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(output + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(output)
    return 0 if result["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
