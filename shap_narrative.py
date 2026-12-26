"""Audit and compare typed numeric SHAP attribution records; no model or dependencies required."""
import argparse
import json
import math
from pathlib import Path

UNITS = {"raw", "log_odds", "probability"}
TOL = 1e-8


def finite(x):
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    except (OverflowError, TypeError, ValueError):
        return False


def finite_sum(values, context):
    try:
        value = math.fsum(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"non-finite or out-of-range {context}") from exc
    if not finite(value):
        raise ValueError(f"non-finite or out-of-range {context}")
    return value


def require_fields(d, keys):
    if not isinstance(d, dict) or set(d) != set(keys):
        raise ValueError("expected exactly: " + ", ".join(keys))


def load_record(d):
    require_fields(d, ("base", "prediction", "unit", "features"))
    if d["unit"] not in UNITS or not finite(d["base"]) or not finite(d["prediction"]):
        raise ValueError("invalid output unit or non-finite base/prediction")
    if d["unit"] == "probability" and not (0 <= d["base"] <= 1 and 0 <= d["prediction"] <= 1):
        raise ValueError("probability endpoints must lie in [0,1]")
    vals = {}
    if not isinstance(d["features"], list) or not d["features"]:
        raise ValueError("features must be a nonempty list")
    for f in d["features"]:
        require_fields(f, ("name", "shap"))
        name, v = f["name"], f["shap"]
        if not isinstance(name, str) or not name.strip() or name in vals or not finite(v):
            raise ValueError("invalid/duplicate feature or non-finite attribution")
        vals[name] = v
    reconstructed = d["base"] + finite_sum(vals.values(), "attribution sum")
    if not finite(reconstructed):
        raise ValueError("non-finite or out-of-range reconstructed prediction")
    if not math.isclose(reconstructed, d["prediction"], rel_tol=TOL, abs_tol=TOL):
        raise ValueError("additivity check failed; verify output scale, base and completeness")
    return vals


def direction(v):
    return "increase" if v > 0 else "decrease" if v < 0 else "zero"


def rank(vals, name):
    return 1 + sum(abs(v) > abs(vals[name]) for v in vals.values())


def make_claims(record):
    vals = load_record(record)
    return [
        {"kind": "contribution", "feature": name, "value": vals[name],
         "direction": direction(vals[name]), "rank": rank(vals, name), "unit": record["unit"]}
        for name in sorted(vals, key=lambda n: (-abs(vals[n]), n))
    ]


def audit(record, claims):
    vals = load_record(record)
    if not isinstance(claims, list):
        raise ValueError("claims must be a JSON list")
    seen, valid, errors = set(), set(), []
    for idx, c in enumerate(claims):
        problems = []
        try:
            require_fields(c, ("kind", "feature", "value", "direction", "rank", "unit"))
            if c["kind"] != "contribution":
                problems.append("unsupported claim type (causal/global/counterfactual claims require separate evidence)")
            name = c["feature"]
            if not isinstance(name, str) or name not in vals:
                problems.append("unknown feature")
            else:
                if name in seen:
                    problems.append("duplicate claim")
                seen.add(name)
                if not finite(c["value"]) or not math.isclose(c["value"], vals[name], rel_tol=TOL, abs_tol=TOL):
                    problems.append("attribution value mismatch")
                if c["direction"] != direction(vals[name]):
                    problems.append("direction mismatch")
                if type(c["rank"]) is not int or c["rank"] != rank(vals, name):
                    problems.append("absolute-magnitude rank mismatch")
            if c["unit"] != record["unit"]:
                problems.append("output scale mismatch")
        except (ValueError, TypeError, KeyError) as exc:
            problems.append(str(exc))
        if problems:
            errors.append({"index": idx, "errors": problems})
        else:
            valid.add(c["feature"])
    missing = sorted(set(vals) - valid)
    return {"valid": not errors and not missing, "claim_count": len(claims),
            "validated_unique_features": len(valid), "source_features": len(vals),
            "coverage": len(valid) / len(vals), "missing_or_invalid_features": missing, "errors": errors,
            "scope": "typed numerical feature claims only; no arbitrary prose or causal validation"}


def explain(record):
    claims = make_claims(record)
    unit = record["unit"]
    text = [
        f"Model output: {record['prediction']:.6g} {unit}; baseline: {record['base']:.6g} {unit}."
    ]
    for c in claims:
        text.append(f"{c['feature']}: contribution {c['value']:+.6g} {unit}, {c['direction']}, magnitude rank {c['rank']}.")
    text.append("These are local model attributions relative to the specified baseline, not causal effects or advice.")
    return {"claims": claims, "narrative": " ".join(text), "audit": audit(record, claims)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("explain", help="render and validate a deterministic narrative")
    exp.add_argument("record", type=Path)
    check = sub.add_parser("audit", help="audit a list of typed contribution claims")
    check.add_argument("record", type=Path)
    check.add_argument("claims", type=Path)
    ctr = sub.add_parser("contrast", help="compare two compatible local SHAP attribution records")
    ctr.add_argument("document", type=Path)
    drf = sub.add_parser("drift", help="compare provenance and exact factorial aggregate replay")
    drf.add_argument("document", type=Path)
    args = parser.parse_args()
    try:
        if args.command in ("contrast", "drift"):
            def unique_fields(pairs):
                result = {}
                for key,value in pairs:
                    if key in result:
                        raise ValueError("duplicate JSON field: " + key)
                    result[key] = value
                return result
            doc = json.loads(args.document.read_text(), object_pairs_hook=unique_fields)
            if args.command == "contrast":
                from contrastive_delta import contrast_document
                result = contrast_document(doc)
            else:
                from provenance_drift import compare_document
                result = compare_document(doc)
        else:
            record = json.loads(args.record.read_text())
            result = explain(record) if args.command == "explain" else audit(record, json.loads(args.claims.read_text()))
        payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError, OSError, ArithmeticError) as exc:
        parser.exit(2, f"Invalid input: {exc}\n")
    print(payload)
    if args.command in ("contrast", "drift"):
        return 0 if result["status"] in ("shared_reference_delta", "exact_replay") else 1
    return 0 if (result["audit"]["valid"] if args.command == "explain" else result["valid"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
