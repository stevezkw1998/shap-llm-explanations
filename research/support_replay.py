"""Run the two-family study of nearest training-value edits."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import xgboost as xgb
from measure import OUT, ROOT, bench, environment, require, save
from observed_support import Support, accepted, from_cells, goal, occupied
from oracle import points
from sklearn.ensemble import RandomForestClassifier
from sklearn_native import Prepared, solve
from sklearn_replay import model_digest
from sklearn_slice import global_cuts
from support_data import ARCHIVES, split
from support_geometry import cells, certificate, compare, halves, probes, select_native
from support_stats import FAMILIES, decisions, summarize
from xgb_model import Snapshot
from xgb_reference import dump_splits

PLAN = "bd8c505f2de624ff825852780f50838012f255bfbce3718713bb321f9ccd9fce"


def fit(family, train, y):
    if family == "forest":
        return RandomForestClassifier(
            n_estimators=96,
            max_depth=5,
            max_features="sqrt",
            random_state=94102,
            n_jobs=1,
            bootstrap=True,
        ).fit(train, y)
    require(family == "xgb")
    return xgb.train(
        dict(
            objective="binary:logistic",
            tree_method="hist",
            booster="gbtree",
            max_depth=5,
            seed=94102,
            nthread=1,
            device="cpu",
            eta=0.1,
        ),
        xgb.DMatrix(train, label=y, nthread=1),
        num_boost_round=96,
    )


class Study:
    def __init__(self, family, model, train):
        self.model = model
        self.forest = family == "forest"
        self.support = Support(train, list(range(train.shape[1])))
        if self.forest:
            self.prepared = Prepared(model)
            self.digest = model_digest(model)
            self.raw = [
                np.concatenate(
                    [t.tree_.threshold[t.tree_.feature == j] for t in model.estimators_]
                )
                for j in self.support.columns
            ]
            cuts = [global_cuts(model, j) for j in self.support.columns]
        else:
            self.prepared = Snapshot(model)
            self.digest = self.prepared.digest
            self.raw = dump_splits(model)
            cuts = self.raw
        self.certs = [certificate(a, cuts[j]) for j, a in self.support.columns.items()]

    def native(self, rows):
        p = (
            self.model.predict_proba(rows)[:, 1]
            if self.forest
            else self.model.inplace_predict(rows)
        )
        require(
            p.shape == (len(rows),)
            and np.isfinite(p).all()
            and np.all((p >= 0) & (p <= 1))
        )
        return p.astype(float)

    def score(self, x, j, values):
        rows = np.tile(x, (len(values), 1))
        rows[:, j] = values
        return self.native(rows)

    def continuous(self, x, j, t, up):
        def ask(band):
            if band is None:
                return None
            if self.forest:
                return solve(self.prepared, x, j, *band, t, up, "compiled", None)[0]
            return self.prepared.solve(x, j, *band, t, up, "ordered").value

        return [ask(b) for b in halves(x[j], self.support.columns[j])]

    def constrained(self, x, j, t, up):
        domain = self.support.columns[j]
        if self.forest:
            cuts, full = self.prepared.compile(x, j)
            starts = cells(domain, cuts)
            p = full[np.searchsorted(cuts, starts, side="right")].copy()
            near = np.abs(p - t) <= 1e-10
            if near.any():
                p[near] = self.score(x, j, starts[near])
        else:
            starts, _, p = self.prepared.profile(x, j, domain[0], domain[-1])
        first, last = occupied(domain, starts)
        best = from_cells(self.support, x, j, first, last, p, accepted(p, t, up))
        return starts, p, best


def formatted(v):
    if v is None:
        return {}
    texts = {
        "sig6": format(v, ".6g"),
        "sig9": format(v, ".9g"),
        "numpy32": str(np.float32(v)),
    }
    return {k: float(np.float32(float(s))) for k, s in texts.items()}


def half_sets(v, x):
    # Native oracle values already lie inside the training span. The original
    # position is one of them whenever in range. Both halves include equality.
    return [v, v[v <= x], v[v >= x]]


def verify(study, x, j, t, up, choices, profile):
    a = study.support.columns[j]
    v = points(study.raw[j], x[j], a[0], a[-1])
    printed = formatted(choices[0])
    probe = probes(a, choices)
    # Directly evaluate all observed inputs, split neighbors and reparsed
    # display inputs. Share equal coordinates inside this one query only.
    universe = np.unique(
        np.concatenate([v, a, np.asarray(list(printed.values()), np.float32)])
    )
    p = study.score(x, j, universe)

    def native_choice(s):
        return select_native(s, universe, p, x[j], t, up)

    expected = [native_choice(s) for s in half_sets(v, x[j])]
    require(
        choices == expected, "Continuous full or one-sided optimum differs from native"
    )
    reference = native_choice(a)
    starts, scores, best = profile
    require(
        (None if best is None else best.value) == reference,
        "Nearest supported value mismatch",
    )
    candidates = np.union1d(v, a)
    idx = np.searchsorted(universe, candidates)
    require(np.array_equal(universe[idx], candidates))
    slots = np.searchsorted(starts, candidates, side="right") - 1
    require(
        np.all(slots >= 0) and np.isin(starts, v).all(),
        "Profile cell not covered by reference",
    )
    tol = 1e-12 if study.forest else 0.0
    difference = float(np.max(np.abs(scores[slots].astype(float) - p[idx])))
    require(
        difference <= tol
        and np.array_equal(accepted(scores[slots], t, up), accepted(p[idx], t, up)),
        "Profile does not match native predictor",
    )
    if best is not None:
        got = float(p[np.searchsorted(universe, best.value)])
        require(abs(got - best.probability) <= tol)
    control = {k: native_choice(values) for k, values in probe.items()}
    cert = study.certs[j]
    result = compare(
        x[j],
        choices[0],
        reference,
        cert,
        control["adjacent"],
        control["two_sides"],
        study.support.spans[j],
    )
    fmt = {}
    for k, z in printed.items():
        pos = np.searchsorted(universe, z)
        require(float(universe[pos]) == z)
        valid = float(a[0]) <= z <= float(a[-1]) and (
            p[pos] >= t if up else p[pos] <= t
        )
        fmt[k] = {"same": z == choices[0], "valid": bool(valid)}
        require(not fmt[k]["same"] or valid)
    direction = None
    if choices[0] is not None:
        require(choices[0] != float(x[j]))
        direction = "lower" if choices[0] < float(x[j]) else "higher"
    return {
        "continuous": choices[0],
        "one_sided": choices[1:],
        "supported": reference,
        "coverage_error": difference,
        "direction": direction,
        "covered": cert["covered"],
        "target": t,
        "split_points": len(v),
        "support_points": len(a),
        "distinct_native": len(universe),
        "outside": bool(x[j] < a[0] or x[j] > a[-1]),
        "formats": fmt,
        **control,
        **result,
    }


def run_one(family, train, y, test):
    begin = perf_counter()
    model, fit_ms = bench(lambda: fit(family, train, y))
    study, setup = bench(lambda: Study(family, model, train))
    initial, scoring = bench(lambda: study.native(test))
    times = {
        "fit": fit_ms,
        "prepare": setup,
        "score_original": scoring,
        "three_continuous_searches": 0.0,
        "support_projection": 0.0,
        "native_verification_and_controls": 0.0,
    }
    rows = []
    for i, x in enumerate(test):
        t, up = goal(initial[i])
        for j in study.support.columns:
            choices, ct = bench(lambda: study.continuous(x, j, t, up))
            profile, pt = bench(lambda: study.constrained(x, j, t, up))
            row, vt = bench(lambda: verify(study, x, j, t, up, choices, profile))
            times["three_continuous_searches"] += ct
            times["support_projection"] += pt
            times["native_verification_and_controls"] += vt
            rows.append({"row": i, "column": j, **row})
    scores = analyze(rows, test.shape[1])
    times["elapsed"] = (perf_counter() - begin) * 1000
    return {
        "model_sha256": study.digest,
        "support_sha256": study.support.digest(),
        "certificates": study.certs,
        "scores": scores,
        "timings_ms": times,
    }, rows


def analyze(rows, width):
    return {
        **summarize(rows, width),
        "distinct_native": sum(r["distinct_native"] for r in rows),
        "max_score_difference": max(r["coverage_error"] for r in rows),
    }


def run():
    env = {**environment(), "xgboost_cpu": xgb.__version__}
    records = []
    domains = {}
    for name in ARCHIVES:
        train, y, test, source = split(name)
        domain = {"source": source}
        for family in FAMILIES:
            result, rows = run_one(family, train, y, test)
            domain[family] = result
            records.extend({"dataset": name, "family": family, **r} for r in rows)
            s = result["scores"]
            print(
                name,
                family,
                s["continuous"],
                s["supported"],
                "of",
                s["queries"],
                flush=True,
            )
        require(domain["xgb"]["support_sha256"] == domain["forest"]["support_sha256"])
        domains[name] = domain
    decision = decisions(domains)
    require(len(records) == 4352)
    save(
        "support",
        {
            "environment": env,
            "protocol_sha256": PLAN,
            "domains": domains,
            "decision": decision,
        },
        records,
    )
    print(decision)


def check():
    prior = json.loads((ROOT / "results/support.json").read_text())
    actual = json.loads((OUT / "support.json").read_text())
    rows = json.loads((OUT / "support_queries.json").read_text())
    require(prior["protocol_sha256"] == actual["protocol_sha256"] == PLAN)
    require(prior["decision"] == actual["decision"] == decisions(actual["domains"]))
    require(len(rows) == 4352)
    for name in ARCHIVES:
        expected = prior["domains"][name]
        got = actual["domains"][name]
        require(got["source"] == expected["source"] == split(name)[-1])
        width = got["source"]["shape"][1]
        for family in FAMILIES:
            sub = [
                {k: v for k, v in r.items() if k not in ("dataset", "family")}
                for r in rows
                if r["dataset"] == name and r["family"] == family
            ]
            for k in ("model_sha256", "support_sha256", "certificates", "scores"):
                require(got[family][k] == expected[family][k], f"{name} {family} {k}")
            require(analyze(sub, width) == got[family]["scores"])
            print(name, family, len(sub), "verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    require(
        hashlib.sha256((ROOT / "SUPPORT_PROTOCOL.md").read_bytes()).hexdigest() == PLAN
    )
    check() if args.check else run()
