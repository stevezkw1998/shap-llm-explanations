"""Predeclared diagnostics and paired resampling. No raw observations are saved."""

import math
import statistics

import numpy as np
from measure import checksum, require

POLICIES = ("abs_shap", "opposing_shap", "gain", "grid", "profiles", "compressed")


def decision(result):
    """Canonical digest input. Include every empty feature and exact distance."""
    answers, best = result
    return [
        None if best is None else best.feature,
        [
            [j, None]
            if e is None
            else [
                j,
                e.value,
                e.probability,
                e.distance.numerator,
                e.distance.denominator,
            ]
            for j, e in sorted(answers.items())
        ],
    ]


def select(phi, p, gains, features):
    return {
        "abs_shap": max(features, key=lambda j: abs(phi[j])),
        "opposing_shap": max(features, key=lambda j: -phi[j] if p < 0.5 else phi[j]),
        "gain": max(features, key=lambda j: gains[j]),
    }


def case_result(idx, x, phi, p, gains, support, truth, grid, flat, count, ms):
    exact, best = truth
    selected = select(phi, p, gains, tuple(support.columns))
    answers = {k: exact[j] for k, j in selected.items()}
    answers.update(grid=grid[1], profiles=best, compressed=best)
    n_good = sum(e is not None for e in exact.values())
    methods = {}
    for key, edit in answers.items():
        require(edit is None or (best is not None and edit.distance >= best.distance))
        regret = None if edit is None else float(edit.distance - best.distance)
        methods[key] = {
            "reached": edit is not None,
            "nearest": edit is not None and edit == best,
            "regret": regret,
        }
    top = selected["abs_shap"]
    return {
        "case": idx,
        "ms": ms,
        "solvable": best is not None,
        "n_features": len(exact),
        "n_feasible": n_good,
        "observed_checks": count,
        "nonzero_robust": sum(int(abs(phi[j]) > 2e-5) for j in exact),
        "flat_robust": sum(int(flat[j] and abs(phi[j]) > 2e-5) for j in exact),
        "flat": sum(flat.values()),
        "top_flat": flat[top],
        "top_zero": bool(phi[top] == 0),
        "outside": sum(
            int(not (a[0] <= x[j] <= a[-1])) for j, a in support.columns.items()
        ),
        "decision_sha256": checksum(decision(truth)),
        "grid_sha256": checksum(decision(grid)),
        "methods": methods,
    }


def summarize(rows):
    n = len(rows)
    picks = np.random.default_rng(82014).integers(0, n, (2500, n))
    feasible = np.array([r["solvable"] for r in rows], bool)
    total = int(feasible.sum())
    denominator = feasible[picks].sum(1)
    included = denominator > 0

    def misses(outcome):
        fail = (~np.array(outcome, dtype=bool)) & feasible
        count = int(fail.sum())
        ranges = None
        if included.any():
            draws = fail[picks].sum(1)[included] / denominator[included]
            ranges = np.quantile(draws, [0.025, 0.975]).tolist()
        return {
            "count": count,
            "fraction": count / total if total else None,
            "row_bootstrap_95": ranges,
        }

    methods = {}
    for k in POLICIES:
        z = [r["methods"][k] for r in rows]
        success = [a["reached"] for a in z]
        nearest = [a["nearest"] for a in z]
        regret = [a["regret"] for a in z if a["reached"]]
        require(
            all(
                (not s or f) and (not h or s)
                for s, h, f in zip(success, nearest, feasible, strict=True)
            )
        )
        methods[k] = {
            "feasible_cases_reached": sum(success),
            "nearest_correct_when_feasible": sum(nearest),
            "missed": misses(success),
            "wrong_nearest": misses(nearest),
            "mean_regret_when_reached": statistics.fmean(regret) if regret else None,
            "median_regret_when_reached": statistics.median(regret) if regret else None,
            "max_regret_when_reached": max(regret, default=None),
            "regret_over_one_percent": sum(v > 0.01 for v in regret),
        }
    totals = {
        key: sum(r[key] for r in rows)
        for key in (
            "n_features",
            "n_feasible",
            "observed_checks",
            "flat",
            "nonzero_robust",
            "flat_robust",
            "top_flat",
            "top_zero",
            "outside",
        )
    }
    costs = {
        key: np.array([r["ms"][key] for r in rows])
        for key in ("profiles", "compressed", "grid")
    }
    require(all((np.isfinite(a) & (a > 0)).all() for a in costs.values()))
    savings = 1 - costs["profiles"] / costs["compressed"]
    times = {
        "row_median_ms": {k: float(np.median(a)) for k, a in costs.items()},
        "profile_wins": int((savings > 0).sum()),
        "median_saving": float(np.median(savings)),
        "paired_bootstrap_95": np.quantile(
            np.median(savings[picks], 1), [0.025, 0.975]
        ).tolist(),
    }
    scores = {
        "rows": n,
        "any_feasible": total,
        "empty": n - total,
        "bootstrap_nonempty_draws": int(included.sum()),
        "counts": totals,
        "methods": methods,
        "exact_sha256": checksum([r["decision_sha256"] for r in rows]),
        "grid_sha256": checksum([r["grid_sha256"] for r in rows]),
        "random_expected_fraction_reached_given_feasible": math.fsum(
            r["n_feasible"] / r["n_features"] for r in rows
        )
        / total
        if total
        else None,
    }
    return scores, times


def decisions(results):
    hits = grid = 0
    speed = True
    for r in results.values():
        info = r["scores"]
        m = info["methods"]
        if info["any_feasible"] >= 40:
            hits += int(m["abs_shap"]["missed"]["fraction"] >= 0.2)
            grid += int(
                m["grid"]["missed"]["fraction"] >= 0.1
                or m["grid"]["wrong_nearest"]["fraction"] >= 0.25
            )
        timing = r["timing"]
        totals = timing["from_fitted"]
        speed &= (
            timing["warm"]["median_saving"] >= 0.30
            and totals["profiles"]["total_100_ms"]
            < totals["compressed"]["total_100_ms"]
        )
    return {
        "domains_abs_shap_miss_at_least_20pct": hits,
        "material_ranking_gap": hits >= 2,
        "domains_grid_shortfall": grid,
        "material_grid_gap": grid >= 2,
        "profile_cost_gate": speed,
    }
