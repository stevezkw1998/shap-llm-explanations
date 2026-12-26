"""Sensitivity of training-support queries to all attainable stricter targets."""

import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from fractions import Fraction
from time import perf_counter

import numpy as np
import xgboost as xgb
from measure import OUT, ROOT, checksum, environment, require, save
from oracle import points
from sklearn_slice import ticks
from support_data import ARCHIVES, N_TEST, split
from support_geometry import probes, select_native
from support_replay import Study, fit, half_sets
from support_stats import FAMILIES

PLAN = "096a8ca5ce2a6cbe274d03e557a60410be9f5413aca55814610f3a4427859171"
EVENTS = (
    "support_lost",
    "adjacent_abstained",
    "adjacent_nonoptimal",
    "two_sides_abstained",
    "two_sides_nonoptimal",
)


def large_change(p, t):
    return 10 * abs(Fraction.from_float(float(p)) - Fraction.from_float(float(t))) >= 1


def accepts(score, target, up):
    return score >= target if up else score <= target


class Ranking:
    """Integer distance ordering independent of the rational oracle."""

    def __init__(self, v, domain, origin, scores):
        self.x = float(origin)
        src = ticks(origin)
        self.key = lambda z: (abs(ticks(z) - src), z)
        self.scores = scores
        self.support = list(map(float, domain))
        self.ranked = sorted(self.support, key=self.key)
        self.all_points = sorted(map(float, v), key=self.key)
        self.lower = [z for z in self.all_points if z <= self.x]
        self.higher = [z for z in self.all_points if z >= self.x]

    def answer(self, t, up):
        def first(values):
            return next((z for z in values if accepts(self.scores[z], t, up)), None)

        def floor(z):
            return (
                [] if z is None else [self.support[bisect_right(self.support, z) - 1]]
            )

        def ceil(z):
            return [] if z is None else [self.support[bisect_left(self.support, z)]]

        a = first(self.all_points)
        if a is None:
            require(first(self.ranked) is None)
            return None, None, None, None
        actual = first(self.ranked)
        adjacent = first(sorted(floor(a) + ceil(a), key=self.key))
        sides = first(
            sorted(floor(first(self.lower)) + ceil(first(self.higher)), key=self.key)
        )
        return a, actual, adjacent, sides


def flags(result):
    v, truth, adj, sides = result
    return (
        v is not None and truth is None,
        truth is not None and adj is None,
        adj is not None and adj != truth,
        truth is not None and sides is None,
        sides is not None and sides != truth,
    )


def fresh_check(study, x, j, v, a, t, up, result):
    values = np.union1d(v, a)
    p = study.score(x, j, values)

    def select(s):
        return select_native(s, values, p, x[j], t, up)

    full = [select(s) for s in half_sets(v, x[j])]
    trial = probes(a, full)
    expected = (
        full[0],
        select(a),
        select(trial["adjacent"]),
        select(trial["two_sides"]),
    )
    require(
        expected == result, "Fresh rational verification of a counterexample failed"
    )


def query(study, x, j, base):
    domain = study.support.columns[j]
    v = points(study.raw[j], x[j], domain[0], domain[-1])
    all_values = np.union1d(v, domain)
    p = study.score(x, j, all_values)
    scores = dict(zip(all_values.tolist(), p.tolist(), strict=True))
    distinct = sorted({scores[float(z)] for z in v})
    require(
        set(scores.values()) == set(distinct), "Observed score absent from split oracle"
    )
    ranking = Ranking(v, domain, x[j], scores)
    cert = study.certs[j]
    summary = {k: 0 for k in EVENTS}
    large = {k: 0 for k in EVENTS}
    examples = []
    fingerprints = []
    hard = 0
    for target in distinct:
        if target == base:
            continue
        up = target > base
        result = ranking.answer(target, up)
        full, support, adjacent, sides = result
        require(full is not None)
        big = large_change(base, target)
        hard += int(big)
        fingerprint = [target, up, *result]
        fingerprints.append(fingerprint)
        events = [k for k, b in zip(EVENTS, flags(result), strict=True) if b]
        if events:
            fresh_check(study, x, j, v, domain, target, up, result)
            examples.append(
                {"target": target, "up": up, "events": events, "large": big}
            )
        if cert["covered"]:
            require(
                support is not None and sides == support, "Coverage certificate failed"
            )
        if cert["starts_observed"] and full > float(x[j]):
            require(full == support, "Higher endpoint was not in training support")
        for event in events:
            summary[event] += 1
            large[event] += int(big)
    target, up = (0.6, True) if base < 0.5 else (0.4, False)
    fixed = ranking.answer(target, up)
    fresh_check(study, x, j, v, domain, target, up, fixed)
    matched = [p for p in distinct if accepts(p, target, up)]
    if matched:
        require(ranking.answer(min(matched) if up else max(matched), up) == fixed)
    else:
        require(fixed == (None,) * 4)
    return {
        "column": j,
        "points": len(all_values),
        "thresholds": len(fingerprints),
        "large_thresholds": hard,
        "counts": summary,
        "large_counts": large,
        "fixed": list(fixed),
        "digest": checksum(fingerprints),
        "examples": examples,
    }


def aggregate(rows):
    def tally(key, event):
        affected = [r for r in rows if r[key][event]]
        return {
            "rows": len({r["row"] for r in affected}),
            "queries": len(affected),
            "scores": sum(r[key][event] for r in affected),
        }

    def any_failure(key):
        subset = [r for r in rows if any(r[key].values())]
        return {"queries": len(subset), "rows": len({r["row"] for r in subset})}

    return {
        "base_rows": len({r["row"] for r in rows}),
        "queries": len(rows),
        "nonconstant_relative_to_origin": sum(r["thresholds"] > 0 for r in rows),
        "native_points": sum(r["points"] for r in rows),
        "critical_scores": sum(r["thresholds"] for r in rows),
        "large_scores": sum(r["large_thresholds"] for r in rows),
        "fixed_continuous": sum(r["fixed"][0] is not None for r in rows),
        "fixed_supported": sum(r["fixed"][1] is not None for r in rows),
        "rechecked_events": sum(len(r["examples"]) for r in rows),
        "any": any_failure("counts"),
        "any_large": any_failure("large_counts"),
        "events": {k: tally("counts", k) for k in EVENTS},
        "large_events": {k: tally("large_counts", k) for k in EVENTS},
        "answers_sha256": checksum(rows),
    }


def run(ledgers):
    prior = json.loads((ROOT / "results/support.json").read_text())
    verified = {}
    if ledgers:
        original = json.loads((OUT / "support_queries.json").read_text())
        verified = {
            (r["dataset"], r["family"], r["row"], r["column"]): [
                r[k] for k in ("continuous", "supported", "adjacent", "two_sides")
            ]
            for r in original
        }
        require(len(verified) == len(original) == 4352)
    domains = {}
    records = []
    for name in ARCHIVES:
        train, y, test, source = split(name)
        reference = prior["domains"][name]
        require(source == reference["source"])
        domains[name] = {}
        for family in FAMILIES:
            begin = perf_counter()
            study = Study(family, fit(family, train, y), train)
            ref = reference[family]
            require(
                study.digest == ref["model_sha256"]
                and study.support.digest() == ref["support_sha256"]
            )
            require(study.certs == ref["certificates"])
            base = study.native(test)
            rows = []
            for i, x in enumerate(test):
                for j in range(len(x)):
                    r = {"row": i, **query(study, x, j, float(base[i]))}
                    if ledgers:
                        require(verified[name, family, i, j] == r["fixed"])
                    rows.append(r)
                    records.append({"dataset": name, "family": family, **r})
            stats = aggregate(rows)
            require(stats["base_rows"] == N_TEST)
            require(
                stats["fixed_continuous"] == ref["scores"]["continuous"]
                and stats["fixed_supported"] == ref["scores"]["supported"]
            )
            require(all(not any(flags(row["fixed"])) for row in rows))
            domains[name][family] = {"seconds": perf_counter() - begin, "scores": stats}
            print(
                name,
                family,
                stats["critical_scores"],
                stats["any"],
                stats["any_large"],
                flush=True,
            )
    save(
        "thresholds",
        {
            "domains": domains,
            "environment": {**environment(), "xgboost_cpu": xgb.__version__},
            "plan_sha256": PLAN,
            "support_protocol_sha256": prior["protocol_sha256"],
        },
        records,
    )


def check():
    prior = json.loads((ROOT / "results/thresholds.json").read_text())
    generated = json.loads((OUT / "thresholds.json").read_text())
    rows = json.loads((OUT / "thresholds_queries.json").read_text())
    require(len(rows) == 4352)
    require(prior["plan_sha256"] == generated["plan_sha256"] == PLAN)
    require(
        prior["support_protocol_sha256"]
        == generated["support_protocol_sha256"]
        == json.loads((ROOT / "results/support.json").read_text())["protocol_sha256"]
    )
    for name in ARCHIVES:
        for family in FAMILIES:
            sub = [
                {k: v for k, v in r.items() if k not in ("dataset", "family")}
                for r in rows
                if r["dataset"] == name and r["family"] == family
            ]
            require(
                aggregate(sub)
                == prior["domains"][name][family]["scores"]
                == generated["domains"][name][family]["scores"]
            )
            print(name, family, "threshold sweep verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-ledgers", action="store_true")
    mode.add_argument("--check", action="store_true")
    options = parser.parse_args()
    require(
        hashlib.sha256((ROOT / "THRESHOLD_PROTOCOL.md").read_bytes()).hexdigest()
        == PLAN
    )
    check() if options.check else run(options.with_ledgers)
