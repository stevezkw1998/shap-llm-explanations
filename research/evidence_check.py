"""Recount the ignored case ledgers and compare deterministic published fields."""

import json
import math
from pathlib import Path

import numpy as np
from evidence_data import CONFIG, COUNT, ROUNDS, SOURCES
from evidence_replay import protocol_digest
from evidence_stats import POLICIES, decisions, summarize
from measure import OUT, ROOT, require


def load(path: Path):
    return json.loads(path.read_text())


def check_case(r):
    require(0 <= r["n_feasible"] <= r["n_features"])
    require(r["solvable"] == (r["n_feasible"] > 0))
    for method, res in r["methods"].items():
        require(method in POLICIES)
        require(not res["nearest"] or res["reached"])
        require(not res["reached"] or r["solvable"])
        if res["regret"] is not None:
            require(
                res["reached"] and math.isfinite(res["regret"]) and res["regret"] >= 0
            )
        else:
            require(not res["reached"])
        if method in ("compressed", "profiles"):
            require(res["nearest"] == res["reached"] == r["solvable"])
            require(res["regret"] in (0, None))


def check_domain(domain, d, reference, rows):
    require([r["case"] for r in rows] == list(range(COUNT)))
    for r in rows:
        check_case(r)
    require(sum(r["n_features"] for r in rows) == COUNT * d["editable"])
    require(sum(r["observed_checks"] for r in rows) == COUNT * d["support_total"])
    require(
        d["archive_sha256"] == SOURCES[domain][2]
        and d["splits"]["cross_partition_overlap"] == 0
    )
    # Recompute basic endpoints without the bootstrap summarizer.
    usable = [r for r in rows if r["n_feasible"]]
    require(len(usable) == d["scores"]["any_feasible"])
    for method in POLICIES:
        good = [r["methods"][method] for r in usable]
        m = d["scores"]["methods"][method]
        require(sum(not a["reached"] for a in good) == m["missed"]["count"])
        require(sum(not a["nearest"] for a in good) == m["wrong_nearest"]["count"])
        require(
            sum(a["regret"] is not None and a["regret"] > 0.01 for a in good)
            == m["regret_over_one_percent"]
        )
    reconstructed, warm = summarize(rows)
    require(
        reconstructed == d["scores"] and warm == d["timing"]["warm"],
        domain + " ledger mismatch",
    )
    require(
        all(
            0 < a["setup_ms"] < a["through_first_ms"] <= a["total_100_ms"]
            for a in d["timing"]["from_fitted"].values()
        )
    )
    for k in (
        "fit_ms",
        "support_ms",
        "validation_sweep_ms",
        "predict_ms",
        "path_oracle_ms",
        "v2_ms",
    ):
        require(np.isfinite(d["timing"][k]) and d["timing"][k] > 0)
    require(
        {k: v for k, v in d.items() if k != "timing"}
        == {k: v for k, v in reference.items() if k != "timing"},
        domain + " deterministic fields changed",
    )
    print(
        domain,
        COUNT,
        "cases,",
        len(usable),
        "feasible, all identity and decision hashes match",
    )


def main():
    local = load(OUT / "evidence.json")
    reference = load(ROOT / "results/evidence.json")
    for source in (local, reference):
        require(source["protocol_sha256"] == protocol_digest())
        require(source["config"] == CONFIG and source["rounds"] == ROUNDS)
        require(source["decision"] == decisions(source["datasets"]))
        require(set(source["datasets"]) == set(SOURCES))
    for name in SOURCES:
        d = local["datasets"][name]
        require(d == load(OUT / f"evidence_{name}.json"))
        check_domain(
            name,
            d,
            reference["datasets"][name],
            load(OUT / f"evidence_{name}_queries.json"),
        )
    print("Timing is machine-specific. Local decisions", local["decision"])


if __name__ == "__main__":
    main()
