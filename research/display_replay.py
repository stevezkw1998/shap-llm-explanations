"""End-to-end precision trial. No downloads, credentials or service calls."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import xgboost as xgb
from display_reference import allowed, sweep
from display_stats import decision, summarize
from display_values import assess, project
from measure import OUT, ROOT, bench, checksum, environment, require, save
from xgb_model import Snapshot
from xgb_reference import dump_splits, verify
from xgb_replay import SOURCES, decide, fit, make_split

N = 192


def clean_indices(train, test, old):
    seen = {tuple(row) for row in np.vstack((train, test[old])).tolist()}
    keep = []
    for i, row in enumerate(test.tolist()):
        value = tuple(row)
        if value not in seen:
            keep.append(i)
            seen.add(value)
    return np.array(keep)


def setup(name):
    train, test, y, old, _, metadata = make_split(name)
    pool = clean_indices(train, test, old)
    idx = np.random.default_rng(93001).choice(pool, N, replace=False)
    model, fit_ms = bench(lambda: fit(train, y, False))
    snapshot, setup_ms = bench(lambda: Snapshot(model))
    prior = json.loads((ROOT / "results/xgb.json").read_text())["datasets"][name]
    require(
        snapshot.digest == prior["observed"]["model_json_sha256"]
        and prior["base_indices_sha256"] == metadata["base_indices_sha256"]
        and prior["source_sha256"] == metadata["source_sha256"]
    )
    require(
        np.isfinite(train).all()
        and np.isfinite(test).all()
        and max(np.max(abs(train)), np.max(abs(test))) < 32768
    )
    info = {
        "model_sha256": snapshot.digest,
        "archive_sha256": metadata["source_sha256"],
        "previous_test_indices_sha256": metadata["base_indices_sha256"],
        "new_indices_sha256": checksum(idx.tolist()),
        "unused_distinct_pool": len(pool),
        "width": train.shape[1],
    }
    return (
        train,
        test[idx],
        model,
        snapshot,
        info,
        {"fit": fit_ms, "snapshot": setup_ms},
    )


def evaluate(name):
    start = perf_counter()
    train, rows, model, snap, source, ms = setup(name)
    cuts, ms["dump"] = bench(lambda: dump_splits(model))
    lo, hi = train.min(0), train.max(0)
    grids, ms["grid_bounds"] = bench(
        lambda: [allowed(a, b) for a, b in zip(lo, hi, strict=True)]
    )
    print(
        name,
        "native hundredths scheduled",
        N * sum(len(v) for _, v in grids),
        flush=True,
    )
    records = []
    for key in ("base", "ordered", "boundary_oracle", "project", "format", "sweep"):
        ms[key] = 0.0
    for i, x in enumerate(rows):
        (target, up), dt = bench(lambda: decide(model, x))
        ms["base"] += dt
        for j, grid in enumerate(grids):
            a, b = lo[j], hi[j]
            args = (x, j, a, b, target, up)
            continuous, dt = bench(lambda: snap.solve(*args))
            ms["ordered"] += dt
            cert, dt = bench(
                lambda: verify(model, snap, cuts, *args, {"ordered": continuous})
            )
            ms["boundary_oracle"] += dt
            constrained, dt = bench(lambda: project(snap, model, *args))
            ms["project"] += dt
            metrics = {}
            adj = None
            if continuous.value is not None:
                (metrics, adj), dt = bench(
                    lambda: assess(model, *args, continuous.value)
                )
                ms["format"] += dt
            (exact, feasible_ticks), dt = bench(
                lambda: sweep(model, x, j, grid, target, up)
            )
            ms["sweep"] += dt
            require(exact == constrained, f"{name} {i} {j} decimal solver disagreement")
            require((exact is not None) == (feasible_ticks > 0))
            if exact is None:
                require(adj is None and (not metrics or not metrics["fixed2"]["valid"]))
            else:
                require(continuous.value is not None)
            if adj is not None:
                require(exact is not None)

            def signature(z):
                return None if z is None else [z.index, z.value, z.probability]

            records.append(
                {
                    "row": i,
                    "column": j,
                    "continuous": continuous.value is not None,
                    "outside": bool(x[j] < a or x[j] > b),
                    "cent": constrained is not None,
                    "adjacent": adj is not None,
                    "adjacent_exact": bool(adj is not None and adj == constrained),
                    "oracle_points": cert["oracle_points"],
                    "cent_checks": len(grid[1]),
                    "answers": checksum(
                        [
                            continuous.value,
                            continuous.probability,
                            signature(constrained),
                            signature(adj),
                        ]
                    ),
                    "formats": metrics,
                }
            )
        if (i + 1) % 16 == 0:
            print(
                name,
                i + 1,
                "rows complete",
                round(perf_counter() - start, 1),
                "s",
                flush=True,
            )
    scores = summarize(records)
    ms["elapsed_including_load_and_analysis"] = (perf_counter() - start) * 1000
    result = {"source": source, "scores": scores, "timings_ms": ms}
    save("display_" + name, result, records)
    return result


def plan():
    return hashlib.sha256((ROOT / "DISPLAY_PROTOCOL.md").read_bytes()).hexdigest()


def check():
    r = json.loads((OUT / "display.json").read_text())
    expected = json.loads((ROOT / "results/display.json").read_text())
    require(r["protocol_sha256"] == expected["protocol_sha256"] == plan())
    require(r["decision"] == expected["decision"] == decision(r["domains"]))
    for name in SOURCES:
        result = r["domains"][name]
        records = json.loads((OUT / f"display_{name}_queries.json").read_text())
        score = result["scores"]
        require(result == json.loads((OUT / f"display_{name}.json").read_text()))
        require(score == summarize(records) == expected["domains"][name]["scores"])
        require(result["source"] == expected["domains"][name]["source"])
        require(
            len({(q["row"], q["column"]) for q in records})
            == len(records)
            == N * result["source"]["width"]
        )
        require(sum(q["cent"] for q in records) == score["two_place"])
        require(
            sum(q["adjacent_exact"] for q in records)
            == score["two_place"] - score["two_probe_wrong_nearest"]["n"]
        )
        require(
            sum(q["formats"].get("fixed2", {}).get("valid", False) for q in records)
            == score["two_place"] - score["fixed_two_restored"]["n"]
        )
        print(name, "all deterministic fields and ledger checks passed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check",
        action="store_true",
        help="Read completed results and compare with the reference",
    )
    args = cli.parse_args()
    if args.check:
        check()
        return
    env = environment()
    started = perf_counter()
    domains = {name: evaluate(name) for name in SOURCES}
    outcome = decision(domains)
    save(
        "display",
        {
            "domains": domains,
            "decision": outcome,
            "protocol_sha256": plan(),
            "environment": {**env, "xgboost_cpu": xgb.__version__},
            "elapsed_s": perf_counter() - started,
        },
    )
    print(outcome)


if __name__ == "__main__":
    main()
