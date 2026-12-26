"""Separate, opt-in v2 local snapshot/contrast contract with numeric residuals.

The v1 JSON/CLI interfaces are unchanged. All model, target, feature and
reference identities remain caller assertions. No missing contribution or model
prediction is invented, normalized, or replaced by a reconstructed output.
"""
import math
from decimal import Decimal, localcontext
from json import dumps

from shap_adapter import AdaptedExplanation, _fingerprint, _identifier, _tolerance, _names
from shap_narrative import UNITS, direction, finite, finite_sum, rank, require_fields

POLICY = "bounded-isclose-native-v1"


def _num(v, label):
    if not finite(v):
        raise ValueError(f"invalid finite JSON number for {label}")
    # Also reject an integer outside finite binary64, rather than emit an unusable receipt.
    try:
        x = float(v)
    except OverflowError as exc:
        raise ValueError(f"out-of-range {label}") from exc
    if not finite(x) or v != x:
        raise ValueError(f"out-of-range or lossy numeric {label}")
    return x


def _same(a, b):
    return _num(a, "residual receipt") == _num(b, "recomputed residual")


def load_v2_snapshot(s):
    """Strict v2-only schema, return normalized finite feature map."""
    require_fields(s, ("schema_version", "target_id", "row_id", "model_sha256", "reference_sha256",
                       "explainer", "reference_semantics", "feature_ids", "output_ids", "output_index",
                       "record", "observed_inputs", "native_additivity"))
    if type(s["schema_version"]) is not int or s["schema_version"] != 2:
        raise ValueError("expected v2 local snapshot; v1 and v2 cannot be mixed")
    for k in ("model_sha256", "reference_sha256"):
        _fingerprint(s[k], k)
    for k in ("target_id", "row_id", "explainer", "reference_semantics"):
        _identifier(s[k], k)
    if not isinstance(s["feature_ids"], list) or not isinstance(s["output_ids"], list):
        raise ValueError("v2 feature_ids and output_ids must be JSON arrays")
    contract_names = _names(s["feature_ids"], "complete expected feature IDs")
    output_ids = _names(s["output_ids"], "output IDs")
    i = s["output_index"]
    if i is None:
        if output_ids != (s["target_id"],):
            raise ValueError("scalar output contract mismatch")
    elif type(i) is not int or i < 0 or i >= len(output_ids) or output_ids[i] != s["target_id"]:
        raise ValueError("output axis does not select target")
    rec = s["record"]
    require_fields(rec, ("base", "prediction", "unit", "features"))
    if not isinstance(rec["unit"], str) or rec["unit"] not in UNITS:
        raise ValueError("unsupported unit")
    base = _num(rec["base"], "base")
    native = _num(rec["prediction"], "native prediction")
    if rec["unit"] == "probability" and not (0 <= base <= 1 and 0 <= native <= 1):
        raise ValueError("probability endpoints outside [0,1]")
    attrs = {}
    if not isinstance(rec["features"], list) or not rec["features"]:
        raise ValueError("complete nonempty feature list required")
    for f in rec["features"]:
        require_fields(f, ("name", "shap"))
        name = _identifier(f["name"], "feature name")
        if name in attrs:
            raise ValueError("duplicate feature name")
        attrs[name] = _num(f["shap"], "attribution")
    if tuple(attrs) != contract_names:
        raise ValueError("attributions do not match complete ordered feature contract")
    obs = s["observed_inputs"]
    if obs is not None:
        require_fields(obs, tuple(attrs))
        for value in obs.values():
            if value is None or type(value) in (str, bool):
                continue
            _num(value, "observed input")
    n = s["native_additivity"]
    require_fields(n, ("policy", "absolute_tolerance", "relative_tolerance", "reconstructed",
                       "residual_native_minus_reconstructed"))
    if n["policy"] != POLICY:
        raise ValueError("unknown v2 numeric policy")
    atol = _tolerance(_num(n["absolute_tolerance"], "absolute tolerance"), "absolute tolerance")
    rtol = _tolerance(_num(n["relative_tolerance"], "relative tolerance"), "relative tolerance")
    reconstructed = base + finite_sum(attrs.values(), "attribution sum")
    residual = native - reconstructed
    if not finite(reconstructed) or not finite(residual):
        raise ValueError("non-representable reconstruction/residual")
    if not _same(n["reconstructed"], reconstructed) or not _same(n["residual_native_minus_reconstructed"], residual):
        raise ValueError("v2 numeric receipt disagrees with recomputed native residual")
    if not math.isclose(native, reconstructed, abs_tol=atol, rel_tol=rtol):
        raise ValueError("native additivity fails the explicit bounded tolerance")
    return attrs


def from_adapted(adapted):
    """Export a checked adapter receipt as distinct v2 JSON (not a v1 record)."""
    if not isinstance(adapted, AdaptedExplanation):
        raise ValueError("AdaptedExplanation receipt required")
    s = {
        "schema_version": 2,
        "target_id": adapted.target_id, "row_id": adapted.row_id,
        "model_sha256": adapted.model_sha256, "reference_sha256": adapted.reference_sha256,
        "explainer": adapted.explainer, "reference_semantics": adapted.reference_semantics,
        "feature_ids": list(adapted.feature_ids), "output_ids": list(adapted.output_ids),
        "output_index": adapted.output_index,
        "record": {"base": adapted.base, "prediction": adapted.prediction, "unit": adapted.unit,
                   "features": [{"name": n, "shap": v} for n, v in zip(adapted.feature_ids, adapted.attributions)]},
        "observed_inputs": dict(zip(adapted.feature_ids, adapted.observed_inputs)) if adapted.observed_inputs is not None else None,
        "native_additivity": {"policy": POLICY, "absolute_tolerance": adapted.abs_tol,
                              "relative_tolerance": adapted.rel_tol, "reconstructed": adapted.reconstructed,
                              "residual_native_minus_reconstructed": adapted.residual},
    }
    load_v2_snapshot(s)
    return s


def describe_v2(s):
    """Validated deterministic v2 local facts; not a free-text verifier."""
    attrs = load_v2_snapshot(s); r = s["record"]; n = s["native_additivity"]
    claims = [{"kind": "contribution", "feature": name, "value": attrs[name],
               "direction": direction(attrs[name]), "rank": rank(attrs, name), "unit": r["unit"]}
              for name in sorted(attrs, key=lambda name: (-abs(attrs[name]), name))]
    text = [f"Native output: {r['prediction']:.17g} {r['unit']}; baseline: {r['base']:.17g}.",
            f"Attribution reconstruction: {n['reconstructed']:.17g}; native minus reconstructed: {n['residual_native_minus_reconstructed']:+.17g}.",
            f"Checked within declared absolute tolerance {n['absolute_tolerance']:.17g} and relative tolerance {n['relative_tolerance']:.17g}."]
    for c in claims:
        text.append(f"{dumps(c['feature'])}: contribution {c['value']:+.17g} {c['unit']}, {c['direction']}, magnitude rank {c['rank']}.")
    text.append("Local model attributions relative to the recorded baseline; no causal or free-text verification claim.")
    return {"schema_version": 2, "target_id": s["target_id"], "row_id": s["row_id"], "claims": claims,
            "native_additivity": dict(n), "native_prediction": r["prediction"], "narrative": " ".join(text)}


def _incompatible(fields):
    return {"schema_version": 2, "status": "incompatible", "incompatible_fields": fields,
            "scope": "Distinct target, unit, complete feature identities, tolerance policy or inconsistent same-context baseline; no delta.", "causal": False}


def compare_v2(old, new):
    """Native-output contrast preserving an explicit numeric residual component.

    Tolerance policy is part of comparison compatibility. Different artifact or
    reference settings downgrade to arithmetic-only; no causal claim.
    """
    a = load_v2_snapshot(old); b = load_v2_snapshot(new)
    ar = old["record"]; br = new["record"]; an = old["native_additivity"]; bn = new["native_additivity"]
    mismatch = []
    if old["target_id"] != new["target_id"]: mismatch.append("target_id")
    if ar["unit"] != br["unit"]: mismatch.append("unit")
    if old["output_ids"] != new["output_ids"] or old["output_index"] != new["output_index"]:
        mismatch.append("output_axis")
    if set(a) != set(b): mismatch.append("feature_ids")
    pkeys = ("policy", "absolute_tolerance", "relative_tolerance")
    if any(an[k] != bn[k] for k in pkeys): mismatch.append("native_additivity_policy")
    if mismatch:
        return _incompatible(mismatch)
    contexts = ("model_sha256", "reference_sha256", "explainer", "reference_semantics")
    changed = [f for f in contexts if old[f] != new[f]]
    if not changed and not math.isclose(ar["base"], br["base"], abs_tol=an["absolute_tolerance"], rel_tol=an["relative_tolerance"]):
        return _incompatible(["base"])
    # Decimal arithmetic of input number spellings preserves exact reconciliation,
    # not a new contribution. Snapshot residuals are the native binary64 receipts.
    with localcontext() as ctx:
        ctx.prec = 1000
        dec = lambda x: Decimal(str(x))
        dp = dec(br["prediction"]) - dec(ar["prediction"])
        db = dec(br["base"]) - dec(ar["base"])
        diffs = {n: dec(b[n])-dec(a[n]) for n in a}
        sum_diff = sum(diffs.values(), Decimal(0))
        res_decimal = dp - db - sum_diff
        residual_change = dec(bn["residual_native_minus_reconstructed"]) - dec(an["residual_native_minus_reconstructed"])
        numeric = (dp, db, sum_diff, res_decimal, residual_change, *diffs.values())
        numeric_f = [float(x) for x in numeric]
        if not all(finite(x) for x in numeric_f):
            raise ValueError("non-representable contrast delta")
        delta_rows = [{"feature": name, "old_attribution": a[name], "new_attribution": b[name],
                       "attribution_delta": float(diffs[name]), "attribution_delta_decimal": str(diffs[name])}
                      for name in sorted(a)]
    return {"schema_version": 2, "status": "arithmetic_only" if changed else "shared_reference_delta",
            "changed_context_fields": changed, "target_id": old["target_id"], "unit": ar["unit"],
            "tolerance_policy": {k: an[k] for k in pkeys},
            "old_native_prediction": ar["prediction"], "new_native_prediction": br["prediction"],
            "native_prediction_delta": float(dp), "native_prediction_delta_decimal": str(dp),
            "base_delta": float(db), "base_delta_decimal": str(db), "attribution_delta_sum": float(sum_diff),
            "attribution_delta_sum_decimal": str(sum_diff), "feature_deltas": delta_rows,
            "old_native_residual": an["residual_native_minus_reconstructed"],
            "new_native_residual": bn["residual_native_minus_reconstructed"],
            "native_residual_change": float(residual_change),
            "decimal_numeric_residual_component": float(res_decimal),
            "decimal_numeric_residual_component_exact": str(res_decimal),
            "scope": "Native difference = base delta + attribution deltas + explicit decimal numeric residue. Native per-snapshot float residuals can differ slightly from decimal arithmetic. No missing feature or intervention inference.",
            "causal": False}
