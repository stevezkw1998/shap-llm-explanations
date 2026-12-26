"""Check public summary bytes and selected cross-study identities, offline.

This is a packaging and arithmetic check. The separate replay commands
are required to refit models or establish agreement with native predictors.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINNED = {
    "contrast_study": "39de42dff81fa22c5bfca0f451d1e7d6a5fdcab7abb74a3caa0757d83d01f1ed",
    "display": "cec60db3d785681471ffc1b1c3d27ea0397f2f8a566eb999b3d7d625e7d5c077",
    "display_boundaries": "9369dc6be82a08b586dfc9d1d9261f14eb7c99c292777b44a7fadd1e135125e8",
    "evidence": "0824e8a4601299fe469dfd72efa141589c4120d075c402f91c18389c93ea4e6c",
    "external_fax": "6ae52b722318e1a3600f83f85a26335c8859b57f190a69d84c67fcfc56e15ee9",
    "external_fifa": "f9134da5292564843abe1a744d7cf5e5f5a488c1b1ef22961cc1dbd6f1c14aa3",
    "external_ttm": "656e6e33cb4b56773b89e81984d4512f88d961413597f1863fb4dcbb80daf944",
    "regression": "f8c9934fd55b36d1f9b470eb75f1bab33eb476ee8215c1e3252d62c72d42934c",
    "sklearn_native": "6af8d9de69a2f44d19307187caa94cd63befda63af8501c6e79d8723c8985824",
    "sklearn_python": "98e66588a2bf3cb40279f0fa33cfbdbb949cc480c6405fc5e029ab613eb94a9a",
    "support": "1667c6a8bb7d14e196a7740ccab2a55c511b07d3a6f889246900389ef0308e45",
    "thresholds": "56310dfb971ba79b37ce46c33427e2f4038e2f54116d0303042bb6b5db5727c2",
    "xgb": "73fb771cd78a10401fd36cf9a2e0615a3da6bab43a2fe3697c8787c99618479e",
}

PLANS = {
    "xgb": ("XGB_PROTOCOL.md", "protocol_sha256"),
    "evidence": ("EVIDENCE_PROTOCOL.md", "protocol_sha256"),
    "contrast_study": ("CONTRAST_PROTOCOL.md", "protocol_sha256"),
    "display": ("DISPLAY_PROTOCOL.md", "protocol_sha256"),
    "display_boundaries": ("DISPLAY_BOUNDARY_PLAN.md", "plan_sha256"),
    "support": ("SUPPORT_PROTOCOL.md", "protocol_sha256"),
    "thresholds": ("THRESHOLD_PROTOCOL.md", "plan_sha256"),
}


def same(label, *values):
    if any(v != values[0] for v in values[1:]):
        raise ValueError(label + " mismatch")


def load(root=ROOT):
    folder = root / "results"
    same("Summary file set", {p.stem for p in folder.glob("*.json")}, set(PINNED))
    reports = {}
    for name, digest in PINNED.items():
        data = (folder / (name + ".json")).read_bytes()
        same(name + " SHA-256", hashlib.sha256(data).hexdigest(), digest)
        reports[name] = json.loads(data)
    for name, (file, field) in PLANS.items():
        same(
            file,
            hashlib.sha256((root / file).read_bytes()).hexdigest(),
            reports[name][field],
        )
    sources = json.loads((root / "external_sources.json").read_text(encoding="utf-8"))
    for name in ("fifa", "ttm", "fax"):
        same(
            name + " revision",
            sources[name]["revision"],
            reports["external_" + name]["revision"],
        )
    return reports


def basic(d):
    rows = []
    for name in ("sklearn_python", "sklearn_native"):
        r = d[name]
        total = r["totals"]
        families = [
            model
            for source in r["datasets"].values()
            for model in source["families"].values()
        ]
        for key in ("queries", "feasible"):
            same(name + " " + key, sum(m[key] for m in families), total[key])
        same(
            name + " base rows",
            sum(v["base_rows"] for v in r["datasets"].values()),
            total["base_rows"],
        )
        rows.append(
            f"{name}  {total['feasible']}/{total['queries']} feasible, {total['base_rows']} base rows"
        )
    rows.append(f"regression  {d['regression']['queries']:,} grid inputs")
    x = d["xgb"]
    arms = [v[a] for v in x["datasets"].values() for a in ("observed", "masked")]
    for arm in arms:
        same(
            "XGBoost partitions",
            arm["all"]["n"],
            arm["feasible"]["n"] + arm["empty"]["n"],
        )
    same("XGBoost queries", sum(a["all"]["n"] for a in arms), x["totals"]["queries"])
    same(
        "XGBoost feasible",
        sum(a["feasible"]["n"] for a in arms),
        x["totals"]["feasible"],
    )
    same(
        "XGBoost native checks",
        sum(a["oracle_points"] for a in arms),
        x["totals"]["independent_oracle_points"],
    )
    total = x["totals"]
    rows.append(
        f"xgb  {total['feasible']}/{total['queries']} feasible, {total['base_rows']} base rows, warm speed gate {x['main_warm_gate']}"
    )
    return rows


def external(d):
    f = d["external_fifa"]["aggregate"]
    r = f["reconstruction"]
    same(
        "FIFA recovered rows",
        r["test"],
        r["heldout_row_matches"],
        r["native_class_match"],
        r["source_shap_exact_rounded_rows"],
    )
    z = f["score_profiles"]
    t = d["external_ttm"]["aggregate"]["subsets"]["xai"]
    p = d["external_fax"]["aggregate"]
    same("FAX actions", p["checks"]["n"], p["checks"]["numpy_argmax_agree"])
    b = p["budget"]["0.5"]
    return [
        f"FIFA  {z['in_range_flat_and_nonzero']}/{z['in_range_and_nonzero']} in-range nonzero attributions had a flat score profile",
        f"TalkToModel  {t['correct']['selective_route']} selective vs {t['correct']['strong_route']} strong correct of {t['n']} XAI queries",
        f"FAX  {b['learned_risk']['wrong_actions']} learned vs {b['margin_per_distance']['wrong_actions']} simple policy errors at 50% budget",
    ]


def attribution(d):
    e = d["evidence"]["datasets"]
    c = d["contrast_study"]["datasets"]
    same("Attribution domains", set(e), set(c))
    for name, r in e.items():
        q = c[name]
        same(
            name + " fitted model",
            r["companion"]["model_sha256"],
            q["source"]["model_sha256"],
        )
        same(
            name + " original indices",
            r["splits"]["evaluation_sha256"],
            q["splits"]["previous_evaluation_sha256"],
        )
        same(
            name + " disjoint",
            q["splits"]["previous_overlap"],
            r["splits"]["cross_partition_overlap"],
            q["splits"]["cross_partition_overlap"],
            0,
        )
        same(name + " report count", q["valid_reports"], q["splits"]["evaluated"])
        same(
            name + " report mutations", q["rejected_total"], sum(q["rejected"].values())
        )
        scores = r["scores"]
        same(
            name + " ranking rows",
            scores["rows"],
            scores["empty"] + scores["any_feasible"],
        )
        for method in ("abs_shap", "grid"):
            m = scores["methods"][method]
            same(
                name + " " + method,
                scores["any_feasible"],
                m["missed"]["count"] + m["feasible_cases_reached"],
                m["nearest_correct_when_feasible"] + m["wrong_nearest"]["count"],
            )
    feasible = sum(v["scores"]["any_feasible"] for v in e.values())
    exact = sum(
        v["scores"]["methods"]["grid"]["nearest_correct_when_feasible"]
        for v in e.values()
    )
    nr = sum(v["valid_reports"] for v in c.values())
    changed = sum(v["profiles"]["nearest"]["fixed_changes_present"] for v in c.values())
    return [
        f"observed values  {exact}/{feasible} exact grid optima among feasible rows",
        f"contrast  {nr} reports, {changed} nearest edits with changes in fixed-feature attributions",
    ]


def display(d):
    scored = d["display"]["domains"]
    native = d["display_boundaries"]["domains"]
    models = d["xgb"]["datasets"]
    same("Display domains", set(scored), set(native), set(models))
    for name, r in scored.items():
        s = r["scores"]
        same(
            name + " display model",
            models[name]["observed"]["model_json_sha256"],
            r["source"]["model_sha256"],
        )
        same(
            name + " display rows",
            s["queries"],
            s["base_rows"] * r["source"]["width"],
            s["continuous"] + s["empty"],
        )
        same(
            name + " display solutions",
            s["continuous"],
            s["two_place"] + s["continuous_only"],
            native[name]["feasible"],
        )
        for fmt, z in s["formats"].items():
            oracle = native[name]["formats"][fmt]
            same(name + " " + fmt + " errors", z["invalid"]["n"], oracle["failed"])
            same(name + " " + fmt + " changes", z["changed"], oracle["changed"])
    feasible = sum(v["scores"]["continuous"] for v in scored.values())
    lost = sum(v["scores"]["formats"]["sig6"]["invalid"]["n"] for v in scored.values())
    count = sum(v["scores"]["native_grid_scores"] for v in scored.values())
    return [
        f"display  {lost}/{feasible} invalid at six significant digits, {count:,} native hundredth checks"
    ]


def support(d):
    s = d["support"]
    t = d["thresholds"]
    same("Support protocol", s["protocol_sha256"], t["support_protocol_sha256"])
    same("Support domains", set(s["domains"]), set(t["domains"]))
    count = feasible = changed = levels = issues = 0
    for name, r in s["domains"].items():
        same(
            name + " common support",
            r["forest"]["support_sha256"],
            r["xgb"]["support_sha256"],
        )
        for family in ("forest", "xgb"):
            a = r[family]["scores"]
            b = t["domains"][name][family]["scores"]
            for key in ("continuous", "supported"):
                same(name + " fixed " + key, a[key], b["fixed_" + key])
            same(name + " support count", a["queries"], b["queries"])
            same(
                name + " support losses",
                a["continuous"] - a["supported"],
                a["lost"]["n"],
            )
            count += a["queries"]
            feasible += a["continuous"]
            changed += a["changed_or_lost"]["n"]
            levels += b["critical_scores"]
            issues += b["any"]["queries"]
    return [
        f"training support  {changed}/{feasible} continuous optima changed or lost",
        f"thresholds  {issues}/{count:,} coordinate queries with exceptions over {levels:,} critical scores",
    ]


def verify(root=ROOT):
    reports = load(root)
    return [
        line
        for check in (basic, external, attribution, display, support)
        for line in check(reports)
    ]


if __name__ == "__main__":
    try:
        lines = verify()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Summary check failed. {exc}")
    print(
        f"Checked {len(PINNED)} summary digests, {len(PLANS)} plan digests and selected cross-study counts."
    )
    print(*lines, sep="\n")
    print("No training or model replay was performed.")
