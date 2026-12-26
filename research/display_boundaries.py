"""Quick native-only verification of the printed-value mechanism.

Requires the three small study archives. The expensive full hundredth
sweep is needed only if checking against every original case ledger.
"""

import argparse
import hashlib
import json
from fractions import Fraction

import numpy as np
import xgboost as xgb
from measure import OUT, ROOT, checksum, environment, require, save
from xgb_reference import dump_splits, reference
from xgb_replay import SOURCES, fit, make_split

FORMATS = {
    "sig6": ".6g",
    "fixed2": ".2f",
    "sig9": ".9g",
    "sig17": ".17g",
    "numpy32": None,
}


def subset(train, test, prior):
    used = set(map(tuple, train.tolist())) | set(map(tuple, test[prior].tolist()))
    by_value = {}
    for i, x in enumerate(test.tolist()):
        if tuple(x) not in used:
            by_value.setdefault(tuple(x), i)
    return np.random.default_rng(93001).choice(
        list(by_value.values()), size=192, replace=False
    )


def nearer(v, x, original):
    source = Fraction.from_float(float(x))
    return abs(Fraction.from_float(v) - source) < abs(
        Fraction.from_float(original) - source
    )


def direction(v, z, x, cuts, native_meets, in_bounds):
    lower = v < float(x)
    closer = nearer(z, x, v)
    ok = native_meets and in_bounds
    require(
        not (closer and ok),
        "Printed a better feasible answer than the exhaustive native minimum",
    )
    next_value = float(np.nextafter(np.float32(v), np.float32(np.inf)))
    return {
        "lower": lower,
        "higher": not lower,
        "failed": not ok,
        "failed_lower": lower and not ok,
        "failed_higher": not lower and not ok,
        "closer_in_bounds": closer and in_bounds,
        "failed_not_closer": not closer and not ok,
        "failed_outside": not in_bounds,
        "returned_to_split": lower
        and z == next_value
        and z in cuts
        and not native_meets,
        "printed_below_split": v in cuts and z < v and not ok,
        "changed": z != v,
        "missed_target": not native_meets,
    }


def aggregate(groups):
    rows = list(groups.values())
    count = len(rows)
    result = {"cases": count, "feasible": sum(len(g) for g in rows), "formats": {}}
    picks = np.random.default_rng(93003).integers(0, count, (2500, count))
    for method in FORMATS:

        def counts(key):
            return np.array([sum(int(e[method][key]) for e in row) for row in rows])

        first = next(e[method] for row in rows for e in row)
        summary = {key: int(counts(key).sum()) for key in first}
        lost = counts("failed")[picks].sum(1)
        hit = counts("returned_to_split")[picks].sum(1)
        include = lost > 0
        summary["return_fraction"] = (
            summary["returned_to_split"] / summary["failed"]
            if summary["failed"]
            else None
        )
        summary["conditional_row_bootstrap_95"] = (
            np.quantile(hit[include] / lost[include], [0.025, 0.975]).tolist()
            if include.any()
            else None
        )
        summary["draws_with_failures"] = int(include.sum())
        result["formats"][method] = summary
    return result


def run(name, prior, with_ledgers):
    train, test, y, old, _, source = make_split(name)
    idx = subset(train, test, old)
    model = fit(train, y, False)
    digest = hashlib.sha256(model.save_raw(raw_format="json")).hexdigest()
    require(
        digest == prior["source"]["model_sha256"]
        and checksum(idx.tolist()) == prior["source"]["new_indices_sha256"]
    )
    require(source["source_sha256"] == prior["source"]["archive_sha256"])
    if with_ledgers:
        items = json.loads((OUT / f"display_{name}_queries.json").read_text())
        ledger = {(r["row"], r["column"]): r for r in items}
        require(len(ledger) == len(items) == len(idx) * train.shape[1])
    split = dump_splits(model)
    split_values = [set(a.tolist()) for a in split]
    lo, hi = train.min(0), train.max(0)
    groups = {}
    for i, x in enumerate(test[idx]):
        p = float(model.inplace_predict(x[None, :])[0])
        up = p < 0.5
        target = 0.6 if up else 0.4
        groups[i] = []
        for j in range(len(x)):
            v, _, _, _, _ = reference(model, split, x, j, lo[j], hi[j], target, up)
            if with_ledgers:
                prev = ledger[i, j]
                require(prev["continuous"] == (v is not None))
            if v is None:
                continue
            require(v != float(x[j]))
            tokens = [
                format(v, spec) if spec else str(np.float32(v))
                for spec in FORMATS.values()
            ]
            parsed = [float(np.float32(float(s))) for s in tokens]
            edited = np.repeat(x[None, :], len(tokens), axis=0)
            edited[:, j] = parsed
            scores = model.inplace_predict(edited).astype(float)
            result = {}
            for method, z, score, s in zip(
                FORMATS, parsed, scores, tokens, strict=True
            ):
                accepted = bool(score >= target if up else score <= target)
                inside = float(lo[j]) <= z <= float(hi[j])
                if with_ledgers:
                    a = prev["formats"][method]
                    require(
                        a["in_bounds"] == inside
                        and a["valid"] == (inside and accepted)
                        and a["threshold_met"] == accepted
                        and a["chars"] == len(s)
                        and a["coordinate_equal"] == (z == v)
                    )
                result[method] = direction(
                    v, z, x[j], split_values[j], accepted, inside
                )
            groups[i].append(result)
    finding = aggregate(groups)
    require(finding["feasible"] == prior["scores"]["continuous"])
    for method, check in finding["formats"].items():
        p = prior["scores"]["formats"][method]
        require(
            (
                check["failed"],
                check["missed_target"],
                check["changed"],
                check["failed_outside"],
            )
            == (p["invalid"]["n"], p["missed_target"], p["changed"], p["outside"])
        )
    return finding


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--with-ledgers",
        action="store_true",
        help="Also check every case after full display_replay.py",
    )
    cli.add_argument(
        "--check", action="store_true", help="Compare with published boundary counts"
    )
    args = cli.parse_args()
    env = environment()
    prior = json.loads((ROOT / "results/display.json").read_text())
    results = {n: run(n, prior["domains"][n], args.with_ledgers) for n in SOURCES}
    checks = [results[n]["formats"]["sig6"] for n in ("rice", "htru")]
    outcome = all(
        d["failed"] >= 20 and d["returned_to_split"] * 2 > d["failed"] for d in checks
    )
    v = {
        "environment": {**env, "xgboost_cpu": xgb.__version__},
        "plan_sha256": hashlib.sha256(
            (ROOT / "DISPLAY_BOUNDARY_PLAN.md").read_bytes()
        ).hexdigest(),
        "domains": results,
        "both_followups_majority": outcome,
    }
    save("display_boundaries", v)
    if args.check:
        reference = json.loads((ROOT / "results/display_boundaries.json").read_text())
        for k in ("plan_sha256", "domains", "both_followups_majority"):
            require(v[k] == reference[k], k)
        print("Boundary counts and decision match")
    print("Majority in both follow-up domains", outcome)


if __name__ == "__main__":
    main()
