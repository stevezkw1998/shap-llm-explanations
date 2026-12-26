"""Compare regenerated answers with aggregate receipts, ignoring variable timings."""

import json
from pathlib import Path

from measure import OUT, checksum, require

RESULTS = Path(__file__).resolve().parent / "results"


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def check_classification(name):
    stored = read(RESULTS, name)
    actual = read(OUT, name)
    rows = read(OUT, name + "_queries")
    cols = ("dataset", "model", "case", "feature", "up", "target", "selected")
    keys = [[r[k] for k in cols] for r in rows]
    require(len({tuple(r[:4]) for r in keys}) == len(rows) == 576)
    require(len({(r[0], r[2]) for r in keys}) == 48)
    totals = {
        "queries": len(rows),
        "base_rows": 48,
        "choices_sha256": checksum(keys),
        "feasible": sum(x[-1] is not None for x in keys),
        "oracle_points": sum(x["oracle_points"] for x in rows),
        "global_cells": sum(x["cells"]["global"] for x in rows),
        "reachable_cells": sum(x["cells"]["reachable"] for x in rows),
    }
    for report in (stored, actual):
        for key, v in totals.items():
            require(report["totals"][key] == v, f"{name} differs on {key}")
    require(max(max(r["errors"].values()) for r in rows) <= 1e-9)
    for d, meta in stored["datasets"].items():
        current = actual["datasets"][d]
        require(meta["archive_sha256"] == current["archive_sha256"])
        for family, entry in meta["families"].items():
            require(
                current["families"][family]["tree_arrays_sha256"]
                == entry["tree_arrays_sha256"],
                f"{d} {family} trained arrays changed",
            )
            cases = [r for r in rows if r["dataset"] == d and r["model"] == family]
            require(len(cases) == entry["queries"] == 64)
            require(sum(r["selected"] is not None for r in cases) == entry["feasible"])
    print(name, len(rows), "queries match, feasible", totals["feasible"])


def check_regression():
    stored = read(RESULTS, "regression")
    actual = read(OUT, "regression")
    rows = read(OUT, "regression_queries")
    require(len({(r["dataset"], r["case"]) for r in rows}) == 72)
    require(
        sum(r["n_queries"] for r in rows)
        == actual["queries"]
        == stored["queries"]
        == 868992
    )
    require(max(r["max_abs_error"] for r in rows) <= 1e-9)
    for name, meta in stored["settings"].items():
        other = actual["settings"][name]
        require(
            meta["archive_sha256"] == other["archive_sha256"]
            and meta["edge_queries"] == other["edge_queries"]
        )
        require(other["edge_max_error"] <= 1e-9)
    print("regression", actual["queries"], "grid values verified")


if __name__ == "__main__":
    for trial in ("sklearn_python", "sklearn_native"):
        check_classification(trial)
    check_regression()
