"""Audit SHAP feature selection against direct binary XGBoost score queries."""

import argparse
import hashlib
import json
import random
from time import perf_counter_ns

import numpy as np
import xgboost
from evidence_bridge import Companion, check_values
from evidence_data import CONFIG, COUNT, ROUNDS, SOURCES, load
from evidence_stats import case_result, decisions, summarize
from measure import ROOT, bench, checksum, environment, require, save, timed
from observed_reference import reference
from observed_support import NativeBatch, Profiles, Support


def factories():
    return {
        "profiles": Profiles,
        "compressed": NativeBatch,
        "grid": lambda model, support: NativeBatch(model, support, True),
    }


def from_fitted(model, data, make):
    """Fresh method and support. Include the first query within the total."""
    start = perf_counter_ns()
    support = Support(data.x, data.eligible)
    index = make(model, support)
    built = perf_counter_ns()
    results = []
    for i, row in enumerate(data.test[:100]):
        p = float(model.inplace_predict(row[None, :])[0])
        results.append(index.query(row, p))
        if i == 0:
            first = perf_counter_ns()
    end = perf_counter_ns()
    return {
        "setup_ms": (built - start) / 1e6,
        "through_first_ms": (first - start) / 1e6,
        "total_100_ms": (end - start) / 1e6,
    }, results


def run_dataset(name):
    data = load(name)
    print(f"{name} split verified, training {len(data.x)} rows", flush=True)
    model, fit_ms = bench(data.fit)
    c = Companion(model, data.names, data.target)
    phi, margin, prob, info = check_values(c, data.test, data.eligible)
    print(
        f"{name} checked {len(phi)} v2 records and {info['all_feature_terms']} contributions",
        flush=True,
    )
    gains = model.get_score(importance_type="total_gain")
    gain = [gains.get(f"f{j}", 0.0) for j in range(len(data.names))]
    rng = random.Random(82015)
    makers = factories()
    ordered = list(makers)
    rng.shuffle(ordered)
    cost = {}
    cold = {}
    for method in ordered:
        cost[method], cold[method] = from_fitted(model, data, makers[method])
    support, support_ms = bench(lambda: Support(data.x, data.eligible))
    indexes = {}
    setup = {}
    for method, make in makers.items():
        indexes[method], setup[method] = bench(lambda: make(model, support))
    rows = []
    all_ms = 0.0
    for i, (x, p) in enumerate(zip(data.test, prob, strict=True)):
        calls = {k: (lambda index=v: index.query(x, p)) for k, v in indexes.items()}
        result, ms = timed(calls, rng, repeats=5)
        verified, elapsed = bench(
            lambda: reference(
                model, indexes["profiles"].snapshot, data.x, data.eligible, x, p
            )
        )
        truth, grid, flat, count = verified
        all_ms += elapsed
        for method, answer in result.items():
            expected = grid if method == "grid" else truth
            require(
                answer == expected,
                f"{name} {method} case {i} disagrees with the full native sweep",
            )
            require(
                i >= 100 or cold[method][i] == expected,
                f"{name} {method} cold mismatch",
            )
        rows.append(
            case_result(
                i, x, phi[i], float(p), gain, support, truth, grid, flat, count, ms
            )
        )
        if (i + 1) % 64 == 0:
            print(f"{name}: {i + 1}/{COUNT} complete", flush=True)
    scores, warm = summarize(rows)
    timings = {k: info.pop(k) for k in ("predict_ms", "path_oracle_ms", "v2_ms")}
    timings.update(
        fit_ms=fit_ms,
        support_ms=support_ms,
        method_setup_ms=setup,
        warm=warm,
        from_fitted=cost,
        validation_sweep_ms=all_ms,
    )
    report = {
        "archive_sha256": SOURCES[name][2],
        "features_sha256": checksum(data.names),
        "splits": data.splits,
        "editable": len(support.columns),
        "support_sha256": support.digest(),
        "support_total": sum(len(v) for v in support.columns.values()),
        "occupied_global_cells": len(indexes["compressed"].values),
        "grid_points": len(indexes["grid"].values),
        "sample_accuracy": float(np.mean((prob >= 0.5) == data.labels)),
        "companion": info,
        "scores": scores,
        "timing": timings,
    }
    require(scores["counts"]["observed_checks"] == COUNT * report["support_total"])
    save("evidence_" + name, report, rows)
    return report


def protocol_digest():
    return hashlib.sha256((ROOT / "EVIDENCE_PROTOCOL.md").read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--dataset",
        choices=tuple(SOURCES),
        help="Restrict replay to one component. No joint decision.",
    )
    args = cli.parse_args()
    env = environment()
    if args.dataset:
        run_dataset(args.dataset)
        return
    results = {name: run_dataset(name) for name in SOURCES}
    out = {
        "environment": {**env, "xgboost_cpu": xgboost.__version__},
        "rounds": ROUNDS,
        "config": CONFIG,
        "protocol_sha256": protocol_digest(),
        "datasets": results,
        "decision": decisions(results),
    }
    save("evidence", out)
    print(json.dumps(out["decision"], indent=2))


if __name__ == "__main__":
    main()
