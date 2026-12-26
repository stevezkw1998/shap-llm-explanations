"""Verify a fresh XGBoost ledger against public aggregates. No new model fit."""

from __future__ import annotations
import json
from pathlib import Path
from statistics import median
import numpy as np
from measure import OUT, checksum, require
from xgb_replay import CONTROLS, METHODS, PROTOCOL, make_split


def main():
    prior = json.loads(
        (Path(__file__).resolve().parent / "results/xgb.json").read_text()
    )
    new = json.loads((OUT / "xgb.json").read_text())
    rows = json.loads((OUT / "xgb_queries.json").read_text())
    require(new["protocol_sha256"] == prior["protocol_sha256"] == PROTOCOL)
    require(
        len({(r["dataset"], r["arm"], r["case"], r["feature"]) for r in rows})
        == len(rows)
        == 2304
    )
    require(len({(r["dataset"], r["case"]) for r in rows}) == 288)
    require(new["totals"] == prior["totals"])
    for name, meta in prior["datasets"].items():
        train, test, _, cases, features, computed = make_split(name)
        require(all(meta[k] == v for k, v in computed.items()))
        repeat = set(i for i in cases if np.any((test[i] == train).all(axis=1)))
        require(meta["base_vectors_found_in_train"] == len(repeat))
        for arm in ("observed", "masked"):
            subset = [r for r in rows if r["dataset"] == name and r["arm"] == arm]
            recorded = meta[arm]
            rerun = new["datasets"][name][arm]
            require(
                {(r["case"], r["feature"]) for r in subset}
                == {(i, j) for i in cases for j in features}
            )
            require(
                rerun["model_json_sha256"] == recorded["model_json_sha256"],
                "Changed model",
            )
            digest = checksum(
                [
                    [
                        r[k]
                        for k in (
                            "case",
                            "feature",
                            "target",
                            "selected",
                            "probability",
                        )
                    ]
                    for r in subset
                ]
            )
            require(
                digest == rerun["answers_sha256"] == recorded["answers_sha256"],
                "Answer mismatch",
            )
            for k in ("oracle_points", "reachable_cells"):
                require(sum(r[k] for r in subset) == rerun[k] == recorded[k])
            for r in subset:
                up = r["target"] == 0.6
                require(up or r["target"] == 0.4)
                yes = r["selected"] is not None
                require(yes == (r["probability"] is not None))
                require(
                    yes
                    == (
                        r["max_probability"] >= 0.6
                        if up
                        else r["min_probability"] <= 0.4
                    )
                )
                if yes:
                    require(r["probability"] >= 0.6 if up else r["probability"] <= 0.4)
                    require(not any(r["pruned"].values()))
                require(all(r["ms"][k] > 0 for k in METHODS))
            require(
                sum(r["selected"] is not None for r in subset)
                == recorded["feasible"]["n"]
            )
            for k in CONTROLS:
                ratio = median(1 - r["ms"]["ordered"] / r["ms"][k] for r in subset)
                require(abs(ratio - rerun["paired"][k]["median_saving"]) < 1e-12)
            clean = [r for r in subset if r["case"] not in repeat]
            print(
                name,
                arm,
                len(subset),
                "verified. Excluding row vectors seen in training,",
                sum(r["selected"] is not None for r in clean),
                "feasible of",
                len(clean),
                "paired vs bounded",
                round(
                    median(1 - r["ms"]["ordered"] / r["ms"]["bounded"] for r in clean),
                    4,
                ),
            )
    print(
        "All answer and model digests match. Warm and 100-query gates on this replay:",
        new["main_warm_gate"],
        new["main_cost_gate_100"],
    )


if __name__ == "__main__":
    main()
