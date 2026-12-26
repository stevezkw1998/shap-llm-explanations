"""CPU benchmark for XGB_PROTOCOL.md. Read that file before comparing numbers."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from statistics import median

import numpy as np
import xgboost as xgb
from measure import bench, checksum, environment, paired, require, save, timed
from sklearn.model_selection import train_test_split
from xgb_data import SOURCES, load
from xgb_model import MODES, Snapshot, global_cuts, official
from xgb_reference import dump_splits, verify

PARAMS = dict(
    seed=51024,
    objective="binary:logistic",
    tree_method="hist",
    booster="gbtree",
    device="cpu",
    nthread=1,
    max_depth=6,
    eta=0.1,
)
PROTOCOL = "c6254c984051fd38463882436e3e1196e3f453cddef5fed9ab20d970374d09f4"
CONTROLS = ("walk", "reachable", "bounded", "official")
METHODS = tuple(MODES) + ("official",)
N = 96


def make_split(name):
    x, y, digest = load(name)
    train, test, yt, _ = train_test_split(
        x, y, stratify=y, test_size=0.25, random_state=51021
    )
    cases = np.random.default_rng(51022).choice(len(test), N, replace=False)
    fs = np.random.default_rng(51023).choice(train.shape[1], 4, replace=False).tolist()
    train_rows = {r.tobytes() for r in train}
    info = {
        "source_sha256": digest,
        "train": len(train),
        "test": len(test),
        "base_rows": len(cases),
        "distinct_base_vectors": len(np.unique(test[cases], axis=0)),
        "base_vectors_found_in_train": sum(
            r.tobytes() in train_rows for r in test[cases]
        ),
        "features": fs,
        "base_indices_sha256": checksum(cases.tolist()),
    }
    return train, test, yt, cases, fs, info


def fit(train, labels, stress):
    x = train.copy()
    if stress:
        x[np.random.default_rng(51025).random(x.shape) < 0.10] = np.nan
    dm = xgb.DMatrix(x, label=labels, nthread=1)
    return xgb.train(PARAMS, dm, num_boost_round=128)


def questions(train, test, cases, fs, stress):
    limits = {j: (train[:, j].min(), train[:, j].max()) for j in fs}
    out = []
    for i in cases:
        for j in fs:
            x = np.ascontiguousarray(test[i]).copy()
            if stress:
                x[(j + 1) % len(x)] = np.nan
            out.append((int(i), x, j, *limits[j]))
    return out


def decide(model, x):
    p = float(model.inplace_predict(x[None, :])[0])
    return (0.6, True) if p < 0.5 else (0.4, False)


def query(model, snap, gs, x, j, lo, hi, target, up, method):
    if method == "official":
        return official(model, x, j, lo, hi, target, up, gs[j])
    return snap.solve(x, j, lo, hi, target, up, method)


def end_to_end(model, questions, method):
    # No pre-built data structures here. Every query also computes the
    # original score to set its target, even when base rows repeat.
    if method == "official":
        gs = global_cuts(model)
        snap = None
    else:
        snap = Snapshot(model)
        gs = None
    out = []
    for _, x, j, lo, hi in questions:
        target, up = decide(model, x)
        answer = query(model, snap, gs, x, j, lo, hi, target, up, method)
        out.append((answer.value, answer.probability))
    return out


def e2e(model, items, records):
    costs = {}
    rng = random.Random(51028)
    for n in (1, 100, len(items)):
        group = items[:n]
        expected = [(r["selected"], r["probability"]) for r in records[:n]]

        def run(method):
            return end_to_end(model, group, method)

        answers, elapsed = timed({k: lambda k=k: run(k) for k in METHODS}, rng, 3)
        require(
            all(a == expected for a in answers.values()), "End-to-end answer mismatch"
        )
        costs[str(n)] = {
            "total_ms": elapsed,
            "ms_per_query": {k: v / n for k, v in elapsed.items()},
        }
    return costs


def timing_stats(rows):
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "median_ms": {k: median(r["ms"][k] for r in rows) for k in METHODS},
        "paired_median_saving": {
            k: median(1 - r["ms"]["ordered"] / r["ms"][k] for r in rows)
            for k in CONTROLS
        },
    }


def summarize(records):
    result = {
        "all": timing_stats(records),
        "feasible": timing_stats([r for r in records if r["selected"] is not None]),
        "empty": timing_stats([r for r in records if r["selected"] is None]),
        "paired": {k: paired(records, "ordered", k, 51027, 2500) for k in CONTROLS},
        "oracle_points": sum(r["oracle_points"] for r in records),
        "reachable_cells": sum(r["reachable_cells"] for r in records),
        "global_cells": sum(r["visits"]["official"] for r in records),
        "visits": {k: sum(r["visits"][k] for r in records) for k in METHODS},
        "bound_rejections": {
            k: sum(r["pruned"][k] for r in records) for k in ("bounded", "ordered")
        },
        "native_rechecks": {k: sum(r["rechecks"][k] for r in records) for k in MODES},
        "answers_sha256": checksum(
            [
                [r[k] for k in ("case", "feature", "target", "selected", "probability")]
                for r in records
            ]
        ),
    }
    result["warm_gate"] = all(
        p["median_saving"] >= 0.30 for p in result["paired"].values()
    )
    return result


def evaluate(model, items, rng, name, arm):
    snap, snapshot_ms = bench(lambda: Snapshot(model))
    gs, cut_ms = bench(lambda: global_cuts(model))
    splits = dump_splits(model)
    require(
        all(np.array_equal(a, b) for a, b in zip(splits, gs, strict=True)),
        "Different split sources",
    )
    records = []
    for case, x, j, lo, hi in items:
        (target, up), base_ms = bench(lambda: decide(model, x))
        fns = {
            k: lambda k=k: query(model, snap, gs, x, j, lo, hi, target, up, k)
            for k in METHODS
        }
        results, ms = timed(fns, rng, 7)
        try:
            check = verify(model, snap, splits, x, j, lo, hi, target, up, results)
        except (ValueError, AssertionError) as exc:
            raise ValueError(
                f"Validation stopped on {name} {arm} row {case}, feature {j}"
            ) from exc
        records.append(
            {
                "case": case,
                "feature": j,
                "dataset": name,
                "arm": arm,
                "target": target,
                "base_ms": base_ms,
                "ms": ms,
                "visits": {k: r.visits for k, r in results.items()},
                "pruned": {k: r.pruned for k, r in results.items()},
                "rechecks": {k: r.rechecked for k, r in results.items()},
                **check,
            }
        )
    info = summarize(records)
    info.update(
        model_json_sha256=snap.digest,
        snapshot_ms=snapshot_ms,
        official_cuts_ms=cut_ms,
        median_base_ms=median(r["base_ms"] for r in records),
        e2e=e2e(model, items, records),
    )
    totals = info["e2e"]["100"]["total_ms"]
    info["cost_gate_100"] = totals["ordered"] < totals["official"]
    return info, records


def run():
    protocol = Path(__file__).with_name("XGB_PROTOCOL.md")
    require(
        hashlib.sha256(protocol.read_bytes()).hexdigest() == PROTOCOL,
        "Protocol changed",
    )
    report = {
        "environment": environment(),
        "xgboost": xgb.__version__,
        "parameters": PARAMS,
        "rounds": 128,
        "protocol_sha256": PROTOCOL,
        "datasets": {},
    }
    records = []
    rng = random.Random(51026)
    for name in SOURCES:
        train, test, yt, cases, fs, info = make_split(name)
        for stress in (False, True):
            arm = "masked" if stress else "observed"
            model, ms = bench(lambda: fit(train, yt, stress))
            items = questions(train, test, cases, fs, stress)
            result, rows = evaluate(model, items, rng, name, arm)
            result["fit_ms"] = ms
            records.extend(rows)
            info[arm] = result
            print(
                name,
                arm,
                "feasible",
                result["feasible"]["n"],
                "of",
                len(rows),
                "paired savings",
                {k: round(v["median_saving"], 3) for k, v in result["paired"].items()},
                "100-query total ms",
                {k: round(v, 2) for k, v in result["e2e"]["100"]["total_ms"].items()},
                flush=True,
            )
        report["datasets"][name] = info
    require(len(records) == 2304)
    main = [d["observed"] for d in report["datasets"].values()]
    report["main_warm_gate"] = all(q["warm_gate"] for q in main)
    report["main_cost_gate_100"] = all(q["cost_gate_100"] for q in main)
    report["totals"] = {
        "queries": len(records),
        "base_rows": len({(r["dataset"], r["case"]) for r in records}),
        "independent_oracle_points": sum(r["oracle_points"] for r in records),
        "feasible": sum(r["selected"] is not None for r in records),
    }
    print(report["totals"])
    save("xgb", report, records)


if __name__ == "__main__":
    run()
