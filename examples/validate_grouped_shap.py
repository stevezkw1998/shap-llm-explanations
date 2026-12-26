"""Optional example: validation of explicitly grouped *existing* scalar SHAP sums."""
import math
from shap_local_v2 import load_v2_snapshot
from shap_narrative import finite_sum

def validate_grouped_sum(source, grouped, feature_map):
    """Return group-wise source sums, or reject. Identity for unmentioned original names.

    Both snapshots are independently validated. Supply the original complete
    snapshot before grouping and the intended explicit map. Re-grouping does not
    change prediction, baseline or context. Legitimate many-to-one mapping is
    permitted; duplicate IDs, unknown source names, missing or extra groups,
    changed provenance and wrong group contributions are rejected. This is
    arithmetic verification of recorded contributions, not of the underlying
    SHAP estimator or a new grouped coalition game. Input values are not
    checked or returned. Original contributions and provenance are caller claims.
    """
    a = load_v2_snapshot(source)
    b = load_v2_snapshot(grouped)
    fields=("target_id","row_id","model_sha256","reference_sha256","explainer",
            "reference_semantics","output_ids","output_index")
    if any(source[f]!=grouped[f] for f in fields):
        raise ValueError("grouping requires the same recorded scalar/row/model/reference/axis context")
    for f in ("unit","prediction","base"):
        if source["record"][f]!=grouped["record"][f]:
            raise ValueError("grouping cannot alter the recorded unit, native output or baseline")
    for f in ("policy","absolute_tolerance","relative_tolerance"):
        if source["native_additivity"][f]!=grouped["native_additivity"][f]:
            raise ValueError("grouping cannot alter the native numeric policy")
    if not isinstance(feature_map,dict) or not set(feature_map).issubset(a):
        raise ValueError("group map must contain only original feature IDs")
    groups={}
    for name,value in a.items():
        group=feature_map.get(name,name)
        if not isinstance(group, str) or not group.strip():
            raise ValueError("group ID must be a nonempty string")
        groups.setdefault(group,[]).append(value)
    if set(groups)!=set(b):
        raise ValueError("grouped snapshot differs from the explicit grouping contract")
    # Tighter fixed bound just for arithmetic, distinct from native model tolerance.
    expected={g:finite_sum(values,"group contribution sum") for g,values in groups.items()}
    wrong=[g for g in expected if not math.isclose(expected[g],b[g],rel_tol=1e-12,abs_tol=1e-12)]
    if wrong:
        raise ValueError("group contribution mismatch: "+", ".join(sorted(wrong)))
    return expected
