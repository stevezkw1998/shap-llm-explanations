"""Additional holdouts, single-input contrasts and controlled report validation."""

import argparse
import copy
import hashlib
import json
import math
import statistics
from collections import Counter

import numpy as np
import xgboost as xgb
from evidence_bridge import Companion, check_values
from evidence_card import Study, canonical, decode, match
from evidence_data import CONFIG, FOLLOWUP_COUNT, ROUNDS, SOURCES
from evidence_paths import path_oracle
from measure import OUT, ROOT, bench, checksum, environment, require, save

from shap_local_v2 import load_v2_snapshot


def mutations(obj):
    """Programmatic controls, not human-authored or sampled natural mistakes."""

    def copy_field(key, value):
        new = copy.deepcopy(obj)
        new[key] = value
        return new

    new = copy.deepcopy(obj)
    new["original"]["model_sha256"] = "f" * 64
    yield "model", new
    new = copy.deepcopy(obj)
    new["source"]["support_sha256"] = "0" * 64
    yield "support", new
    new = copy.deepcopy(obj)
    new["original"]["target_id"] = "different"
    new["original"]["output_ids"] = ["different"]
    yield "positive_label", new
    new = copy.deepcopy(obj)
    observed = new["original"]["observed_inputs"]
    key = sorted(observed)[0]
    observed[key] = math.nextafter(observed[key], math.inf)
    yield "input", new
    new = copy.deepcopy(obj)
    new["original"]["record"]["unit"] = "raw"
    yield "unit", new
    new = copy.deepcopy(obj)
    attrs = new["original"]["record"]["features"]
    lo = min(attrs, key=lambda a: a["shap"])
    hi = max(attrs, key=lambda a: a["shap"])
    if hi["shap"] != lo["shap"]:
        hi["shap"], lo["shap"] = lo["shap"], hi["shap"]
        load_v2_snapshot(new["original"])
        yield "preserve_sum_swap", new
    new = copy.deepcopy(obj)
    q = new["question"]
    q["relation"] = "ge" if q["relation"] == "le" else "le"
    yield "threshold_relation", new
    if obj["nearest"] is None:
        yield "invented_answer", copy_field("nearest", {"feasible": True})
    else:
        yield "suppressed_answer", copy_field("nearest", None)
        new = copy.deepcopy(obj)
        new["nearest"]["probability"] = math.nextafter(
            obj["nearest"]["probability"], 0.5
        )
        yield "edited_probability", new
        new = copy.deepcopy(obj)
        new["contrast"]["feature_deltas"][0]["attribution_delta"] += 0.125
        yield "attribution_delta", new
    yield (
        "appended_prose",
        copy_field("text", obj["text"] + " The model proves a causal effect."),
    )
    yield "scope", copy_field("causal", True)


def challenge(actual, reference):
    submitted = decode(canonical(actual).encode())
    match(submitted, reference)
    rejected = []
    for kind, bad in mutations(submitted):
        require(canonical(bad) != canonical(submitted))
        # All altered ORIGINAL snapshots still satisfy internal v2 arithmetic.
        # The v2 loader never claimed to bind external identity or final text.
        load_v2_snapshot(bad["original"])
        try:
            match(decode(canonical(bad).encode()), reference)
        except ValueError:
            rejected.append(kind)
        else:
            raise ValueError(f"Accepted altered report {kind}")
    return rejected


def summarize(events):
    n = len(events)
    if not n:
        return {"feasible": 0}
    material = np.array([e["material"] for e in events])
    bootstrap = np.random.default_rng(82017).choice(material, size=(2500, n)).mean(1)

    def quantile(key):
        z = [e[key] for e in events]
        return {
            "median": float(statistics.median(z)),
            "mean": statistics.fmean(z),
            "max": max(z),
        }

    return {
        "feasible": n,
        "net_at_least_tenth": int(material.sum()),
        "fraction": float(material.mean()),
        "conditional_row_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "path_decision_differences": sum(e["classification_changed"] for e in events),
        "net_ratio": quantile("net_ratio"),
        "fixed_abs_share": quantile("fixed_abs_share"),
        "fixed_terms_over_4e_minus_5": quantile("fixed_terms_over_4e_minus_5"),
        "fixed_changes_present": sum(
            e["fixed_terms_over_4e_minus_5"] > 0 for e in events
        ),
        "fixed_opposite_signs": sum(e["both_signs"] for e in events),
        "fixed_net_against_margin": sum(e["against_margin"] for e in events),
        "largest_fixed_stump_difference": max(e["stump_delta"] for e in events),
    }


def metrics(phi, margin, oracle, oracle_margin, stumps, i, k, j):
    change = phi[k] - phi[i]
    fixed = np.delete(change, j)
    net = math.fsum(fixed)
    d = float(margin[k]) - float(margin[i])
    require(abs(d) > 0.4, "Contrast did not cross the requested target")
    oracle_d = oracle_margin[k] - oracle_margin[i]
    oracle_net = math.fsum(np.delete(oracle[k] - oracle[i], j))
    # Use the independently reconstructed path outputs for this sensitivity check.
    material = bool(abs(net) >= 0.1 * abs(d))
    other = bool(abs(oracle_net) >= 0.1 * abs(oracle_d))
    delta = float(np.max(abs(np.delete(stumps[k] - stumps[i], j))))
    require(delta <= 4e-5, "Fixed contribution moved on additive stumps")
    return {
        "material": material,
        "classification_changed": material != other,
        "net_ratio": abs(net) / abs(d),
        "fixed_abs_share": math.fsum(abs(fixed)) / math.fsum(abs(change)),
        "fixed_terms_over_4e_minus_5": int((abs(fixed) > 4e-5).sum()),
        "against_margin": net * d < 0,
        "both_signs": bool((fixed > 4e-5).any() and (fixed < -4e-5).any()),
        "stump_delta": delta,
    }


def run(name):
    study = Study.open(name)
    data = study.data
    require(len(data.test) == FOLLOWUP_COUNT)
    rows = list(data.test)
    pairs = []
    probes = 0
    reports = []
    rejected = Counter()
    times = Counter()
    for i, x in enumerate(data.test):
        candidate, a_ms = bench(lambda: study.candidate(i))
        (direct, grid, count), b_ms = bench(lambda: study.direct(i))
        labels, check_ms = bench(lambda: challenge(candidate, direct))
        times.update(
            {
                "profile_reports": a_ms,
                "direct_reports": b_ms,
                "mutation_checks": check_ms,
            }
        )
        rejected.update(labels)
        reports.append(checksum(candidate))
        probes += count
        for kind in ("nearest", "grid"):
            if kind == "nearest":
                edit = direct["nearest"]
                if edit is None:
                    require(direct["edited"] is None and direct["contrast"] is None)
                    continue
                j = data.names.index(edit["feature"])
                val = edit["to"]
                p = edit["probability"]
            else:
                if grid is None:
                    continue
                j = grid.feature
                val = grid.value
                p = grid.probability
            updated = x.copy()
            updated[j] = val
            require(
                np.count_nonzero(updated != x) == 1 and val in study.support.columns[j]
            )
            pairs.append((kind, i, len(rows), j, p))
            rows.append(updated)
        if (i + 1) % 32 == 0:
            print(name, i + 1, "reports rechecked", flush=True)
    table = np.stack(rows)
    phi, margin, p, info = check_values(study.source, table, data.eligible)
    _, independent, terminal, _, _ = path_oracle(study.model, table)
    stump = xgb.train(
        {**CONFIG, "max_depth": 1},
        xgb.DMatrix(data.x, label=data.y, nthread=1),
        num_boost_round=ROUNDS,
    )
    fixed, _, _, control = check_values(
        Companion(stump, data.names, data.target), table, data.eligible
    )
    for label, report in (("depth5", info), ("depth1", control)):
        for k in ("predict_ms", "path_oracle_ms", "v2_ms"):
            times[label + "_" + k] = report.pop(k)
    by_kind = {"nearest": [], "grid": []}
    for kind, i, k, j, expected in pairs:
        require(float(p[k]) == expected)
        require((float(p[k]) >= 0.6 if float(p[i]) < 0.5 else float(p[k]) <= 0.4))
        values = metrics(phi, margin, independent, terminal, fixed, i, k, j)
        by_kind[kind].append(values)
    stats = {kind: summarize(values) for kind, values in by_kind.items()}
    counts = dict(rejected)
    require(counts["model"] == len(reports) == counts["appended_prose"])
    require(
        counts.get("invented_answer", 0) + counts.get("suppressed_answer", 0)
        == len(reports)
    )
    return {
        "splits": data.splits,
        "source": info,
        "stump_control": control,
        "profiles": stats,
        "direct_native_edits": probes,
        "valid_reports": len(reports),
        "report_digest": checksum(reports),
        "rejected": counts,
        "rejected_total": sum(counts.values()),
        "tested_rows_including_edits": len(rows),
        "timings_ms": dict(times),
    }, by_kind


def decision(results):
    qualifying = 0
    for report in results.values():
        nearest = report["profiles"]["nearest"]
        if nearest["feasible"] >= 20 and nearest["fraction"] >= 0.25:
            qualifying += 1
    return {
        "qualifying_domains": qualifying,
        "material_fixed_attribution_shift": qualifying >= 2,
    }


def check_results():
    output = json.loads((OUT / "contrast_study.json").read_text())
    expected = json.loads((ROOT / "results/contrast_study.json").read_text())
    for key in ("protocol_sha256", "decision"):
        require(output[key] == expected[key])
    require(output["decision"] == decision(output["datasets"]))
    require(
        output["protocol_sha256"]
        == hashlib.sha256((ROOT / "CONTRAST_PROTOCOL.md").read_bytes()).hexdigest()
    )
    for name in SOURCES:
        current = output["datasets"][name]
        reference = expected["datasets"][name]

        def keep(r):
            return {k: v for k, v in r.items() if k != "timings_ms"}

        require(keep(current) == keep(reference), name + " differs from reference")
        require(current == json.loads((OUT / f"contrast_{name}.json").read_text()))
        events = json.loads((OUT / f"contrast_{name}_queries.json").read_text())
        for kind in ("grid", "nearest"):
            require(summarize(events[kind]) == current["profiles"][kind])
        require(current["rejected_total"] == sum(current["rejected"].values()))
        require(current["valid_reports"] == FOLLOWUP_COUNT)
        print(name, "recount and deterministic fields match", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check", action="store_true", help="Recount completed local results only"
    )
    a = cli.parse_args()
    if a.check:
        check_results()
        return
    meta = environment()
    results = {}
    for name in SOURCES:
        report, events = run(name)
        results[name] = report
        save("contrast_" + name, report, events)
    outcome = decision(results)
    save(
        "contrast_study",
        {
            "environment": {**meta, "xgboost_cpu": xgb.__version__},
            "protocol_sha256": hashlib.sha256(
                (ROOT / "CONTRAST_PROTOCOL.md").read_bytes()
            ).hexdigest(),
            "datasets": results,
            "decision": outcome,
        },
    )
    print(outcome)


if __name__ == "__main__":
    main()
