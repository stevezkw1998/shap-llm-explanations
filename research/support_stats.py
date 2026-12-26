"""Paired observations grouped by base record in the support stress test."""

import numpy as np
from measure import checksum, require
from support_data import ARCHIVES, N_TEST

FAMILIES = ("xgb", "forest")
FORMATS = ("sig6", "sig9", "numpy32")


def summarize(rows, width):
    require(len(rows) == N_TEST * width)
    require(
        [(r["row"], r["column"]) for r in rows]
        == [(i, j) for i in range(N_TEST) for j in range(width)]
    )
    rng = np.random.default_rng(94103)
    samples = rng.integers(0, N_TEST, (2500, N_TEST))

    def count(condition):
        flags = [bool(condition(r)) for r in rows]
        return np.asarray(flags, dtype=np.int64).reshape(N_TEST, width).sum(1)

    def ratio(num, den):
        require(np.all(num <= den))
        n, m = int(num.sum()), int(den.sum())
        denom = den[samples].sum(1)
        mask = denom > 0
        ci = None
        if mask.any():
            rates = num[samples].sum(1)[mask] / denom[mask]
            ci = np.quantile(rates, [0.025, 0.975]).tolist()
        return {
            "n": n,
            "denominator": m,
            "rate": n / m if m else None,
            "bootstrap_95": ci,
            "included_draws": int(mask.sum()),
        }

    continuous = count(lambda r: r["continuous"] is not None)
    supported = count(lambda r: r["supported"] is not None)
    lost = continuous - supported
    require((lost >= 0).all())
    extra = count(lambda r: r["extra_one_percent"])
    changes = count(lambda r: r["continuous"] != r["supported"])
    added = [r["extra_fraction"] for r in rows if r["supported"] is not None]
    d = {
        "base_rows": N_TEST,
        "queries": len(rows),
        "rows_with_answer": int((continuous > 0).sum()),
        "outside": sum(int(r["outside"]) for r in rows),
        "native_split_points": sum(r["split_points"] for r in rows),
        "native_support_points": sum(r["support_points"] for r in rows),
        "answer_sha256": checksum(rows),
        "continuous": int(continuous.sum()),
        "supported": int(supported.sum()),
        "changed_or_lost": ratio(changes, continuous),
        "lost": ratio(lost, continuous),
        "extra_one_percent": ratio(extra, continuous),
        "material_cost": ratio(extra + lost, continuous),
        "median_extra_fraction": float(np.median(added)) if added else None,
        "covered_queries": sum(int(r["covered"]) for r in rows),
        "uncovered_lost": sum(
            r["continuous"] is not None and r["supported"] is None and not r["covered"]
            for r in rows
        ),
        "formats": {},
        "controls": {},
    }
    for direction in ("lower", "higher"):
        directed = count(lambda r: r["direction"] == direction)
        changed = count(
            lambda r: r["direction"] == direction and r["continuous"] != r["supported"]
        )
        d[direction + "_changed_or_lost"] = ratio(changed, directed)
    for k in FORMATS:
        invalid = count(
            lambda r: r["continuous"] is not None and not r["formats"][k]["valid"]
        )
        changed = count(
            lambda r: r["continuous"] is not None and not r["formats"][k]["same"]
        )
        d["formats"][k] = {
            "invalid": ratio(invalid, continuous),
            "changed": ratio(changed, continuous),
        }
    for k in ("adjacent", "two_sides"):
        miss = count(lambda r: r["supported"] is not None and r[k] is None)
        wrong = count(lambda r: r[k] is not None and r[k] != r["supported"])
        d["controls"][k] = {
            "abstained": int(miss.sum()),
            "nonoptimal": int(wrong.sum()),
            "wrong_nearest": ratio(miss + wrong, supported),
        }
    return d


def decisions(domains):
    require(set(domains) == set(ARCHIVES))
    scores = {
        name: [domains[name][model]["scores"] for model in FAMILIES]
        for name in ARCHIVES
    }
    eligible = [
        name
        for name, pair in scores.items()
        if all(s["rows_with_answer"] >= 20 for s in pair)
    ]

    def meets(metric, minimum):
        def ok(s):
            q = metric(s)
            return q["denominator"] > 0 and q["n"] * 100 >= minimum * q["denominator"]

        names = [name for name in eligible if all(ok(s) for s in scores[name])]
        return {"domains": names, "passed": len(names) >= 2}

    return {
        "eligible": eligible,
        "support_cost": meets(lambda s: s["material_cost"], 10),
        "over_adjacent": meets(lambda s: s["controls"]["adjacent"]["wrong_nearest"], 5),
        "over_two_sides": meets(
            lambda s: s["controls"]["two_sides"]["wrong_nearest"], 5
        ),
        "sig6_transfer": meets(lambda s: s["formats"]["sig6"]["invalid"], 10),
        "exact_display": {
            k: all(
                s["formats"][k]["changed"]["n"] == 0
                for pair in scores.values()
                for s in pair
            )
            for k in FORMATS
        },
    }
