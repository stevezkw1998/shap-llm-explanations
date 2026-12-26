"""Fail-closed conversion of a single tabular SHAP Explanation.

The caller independently establishes prediction, feature/class mappings, and
artifact provenance. No SHAP import is required. This adapter verifies
numerical additivity, not the authenticity of the supplied model or attribution.
"""
from dataclasses import dataclass
import json
import math
import re
from numbers import Real
from typing import Optional, Tuple

from shap_narrative import TOL, UNITS, load_record
from provenance_drift import load_snapshot

_HASH = re.compile(r"[0-9a-f]{64}\Z")
_MAX_TOL = 2e-5


def _plain(x):
    return x.tolist() if callable(getattr(x, "tolist", None)) else x


def _seq(x, label):
    x = _plain(x)
    if not isinstance(x, (list, tuple)):
        raise ValueError(f"{label} must be an array")
    return list(x)


def _names(x, label):
    names = _seq(x, label)
    if not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError(f"{label} must contain nonempty string identifiers")
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate {label}")
    return tuple(names)


def _identifier(x, name):
    if not isinstance(x, str) or not x.strip():
        raise ValueError(f"nonempty {name} required")
    return x


def _fingerprint(x, name):
    if not isinstance(x, str) or not _HASH.fullmatch(x):
        raise ValueError(f"canonical lowercase SHA256 required for {name}")
    return x


def _number(x, label):
    x = _plain(x)
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError(f"{label} must be a finite numeric scalar")
    try:
        f = float(x)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {label}") from exc
    if not math.isfinite(f):
        raise ValueError(f"nonfinite {label}")
    if x != f:
        raise ValueError(f"lossy binary64 conversion for {label}")
    return f


def _tolerance(x, name):
    value = _number(x, name)
    if not 0 <= value <= _MAX_TOL:
        raise ValueError(f"{name} must be within [0, {_MAX_TOL}]")
    return value


def _single_batch(x, label):
    rows = _seq(x, label)
    if len(rows) != 1:
        raise ValueError(f"{label} requires exactly one sample")
    return rows[0]


def _source_output_names(explanation, count):
    x = _plain(getattr(explanation, "output_names", None))
    if x is None:
        return None
    if isinstance(x, str):
        x = [x]
    x = _seq(x, "Explanation.output_names")
    # Some Explanation versions attach sample-specific names with one batch row.
    if len(x) == 1 and isinstance(_plain(x[0]), (list, tuple)):
        x = _seq(x[0], "Explanation.output_names row")
    names = _names(x, "Explanation.output_names")
    if len(names) != count:
        raise ValueError("Explanation.output_names length conflicts with selected axis")
    return names


def _observed_scalar(x, missing_policy):
    x = _plain(x)
    if x is None:
        if missing_policy == "null":
            return None
        raise ValueError("missing observed input; choose missing_policy='null' to disclose null")
    if type(x) in (str, bool, int):
        if type(x) is int:
            _number(x, "observed input")
        return x
    if isinstance(x, Real):
        try:
            f = float(x)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("invalid observed input") from exc
        if math.isnan(f):
            # Require actual NaN in the source, not merely a lossy conversion.
            if missing_policy == "null" and x != x:
                return None
            raise ValueError("observed NaN requires explicit null policy")
        return _number(x, "observed input")
    raise ValueError("observed input must be a finite JSON scalar; NaN requires explicit null policy")


@dataclass(frozen=True)
class AdaptedExplanation:
    """Immutable conversion receipt; local v1 export has its original stricter gate."""

    feature_ids: Tuple[str, ...]
    attributions: Tuple[float, ...]
    base: float
    prediction: float
    unit: str
    target_id: str
    row_id: str
    model_sha256: str
    reference_sha256: str
    explainer: str
    reference_semantics: str
    abs_tol: float
    rel_tol: float
    reconstructed: float
    residual: float
    source_feature_ids: Tuple[str, ...]
    output_ids: Tuple[str, ...]
    output_index: Optional[int]
    source_output_names: Optional[Tuple[str, ...]]
    observed_inputs: Optional[tuple]
    order_policy: str
    missing_policy: str

    def __post_init__(self):
        # Even direct construction/dataclasses.replace cannot bypass the numeric gate.
        names = _names(self.feature_ids, "feature IDs")
        original = _names(self.source_feature_ids, "source feature IDs")
        values = tuple(_number(v, "SHAP attribution") for v in self.attributions)
        if set(names) != set(original) or len(values) != len(names):
            raise ValueError("inconsistent complete feature IDs or attribution vector")
        if self.order_policy not in ("reject", "align") or (self.order_policy == "reject" and names != original):
            raise ValueError("inconsistent feature-order policy")
        for field in ("model_sha256", "reference_sha256"):
            _fingerprint(getattr(self, field), field)
        for field in ("row_id", "target_id", "explainer", "reference_semantics"):
            _identifier(getattr(self, field), field)
        if not isinstance(self.unit, str) or self.unit not in UNITS:
            raise ValueError("unsupported output unit")
        ids = _names(self.output_ids, "output IDs")
        idx = self.output_index
        if idx is None:
            if ids != (self.target_id,):
                raise ValueError("scalar target mismatch")
        elif type(idx) is not int or idx < 0 or idx >= len(ids) or ids[idx] != self.target_id:
            raise ValueError("invalid target-axis binding")
        if self.source_output_names is not None:
            raw_names = _names(self.source_output_names, "source output names")
            if len(raw_names) != len(ids):
                raise ValueError("source output-name axis mismatch")
            object.__setattr__(self, "source_output_names", raw_names)
        atol = _tolerance(self.abs_tol, "abs_tol")
        rtol = _tolerance(self.rel_tol, "rel_tol")
        base = _number(self.base, "base value")
        pred = _number(self.prediction, "independent native prediction")
        if self.unit == "probability" and not (0 <= base <= 1 and 0 <= pred <= 1):
            raise ValueError("probability endpoints outside [0,1]")
        try:
            reconstructed = base + math.fsum(values)
            residual = pred - reconstructed
        except (ValueError, OverflowError) as exc:
            raise ValueError("non-representable reconstruction") from exc
        if not math.isfinite(reconstructed) or not math.isfinite(residual):
            raise ValueError("invalid reconstructed output")
        declared_reconstructed = _number(self.reconstructed, "receipt reconstruction")
        declared_residual = _number(self.residual, "receipt residual")
        if (reconstructed != declared_reconstructed or residual != declared_residual
                or not math.isclose(pred, reconstructed, abs_tol=atol, rel_tol=rtol)):
            raise ValueError("invalid native additivity receipt")
        if self.missing_policy not in ("reject", "null"):
            raise ValueError("invalid missing policy")
        if self.observed_inputs is not None:
            obs = tuple(_observed_scalar(x, self.missing_policy) for x in self.observed_inputs)
            if len(obs) != len(names):
                raise ValueError("observed input length mismatch")
            object.__setattr__(self, "observed_inputs", obs)
        for k, v in (("feature_ids", names), ("source_feature_ids", original),
                     ("attributions", values), ("output_ids", ids), ("base", base),
                     ("prediction", pred), ("abs_tol", atol), ("rel_tol", rtol),
                     ("reconstructed", declared_reconstructed), ("residual", declared_residual)):
            object.__setattr__(self, k, v)

    def _native_record(self):
        return {
            "base": self.base,
            "prediction": self.prediction,
            "unit": self.unit,
            "features": [{"name": n, "shap": v} for n, v in zip(self.feature_ids, self.attributions)],
        }

    @property
    def v1_compatible(self):
        try:
            load_record(self._native_record())
            return True
        except ValueError:
            return False

    def to_record(self):
        """Export only when the original strict v1 record validator accepts it."""
        record = self._native_record()
        try:
            load_record(record)
        except ValueError as exc:
            raise ValueError("adapter additivity passed, but native record fails unchanged v1 export tolerance") from exc
        return record

    def _comparison_explainer_identity(self, purpose):
        """Bind adapter policy and ordered output axis in existing v1 metadata.

        Canonical JSON avoids delimiter ambiguity from arbitrary caller-supplied
        labels or explainer text. It is an identity claim, not authentication.
        """
        if purpose not in ("v1_contrast", "aggregate_drift"):
            raise ValueError("invalid adapter comparison purpose")
        identity = {
            "identity_version": 1,
            "purpose": purpose,
            "explainer": self.explainer,
            "output_ids": list(self.output_ids),
            "output_index": self.output_index,
            "adapter_numeric_policy": {
                "name": "bounded-isclose-native-v1",
                "absolute_tolerance": self.abs_tol,
                "relative_tolerance": self.rel_tol,
            },
        }
        if purpose == "v1_contrast":
            identity["local_v1_export_tolerance"] = {"absolute_tolerance": TOL, "relative_tolerance": TOL}
        return "shap-adapter-contract:" + json.dumps(
            identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )

    def to_contrast_snapshot(self):
        return {
            "target_id": self.target_id,
            "model_sha256": self.model_sha256,
            "reference_sha256": self.reference_sha256,
            "explainer": self._comparison_explainer_identity("v1_contrast"),
            "reference_semantics": self.reference_semantics,
            "record": self.to_record(),
            "observed_inputs": (dict(zip(self.feature_ids, self.observed_inputs))
                                if self.observed_inputs is not None else None),
        }

    def to_local_v2_snapshot(self):
        """Explicit opt-in v2 export; never substitute reconstructed output."""
        from shap_local_v2 import from_adapted
        return from_adapted(self)

    def receipt(self):
        """Return a JSON-compatible check receipt, not a v1 narrative input."""
        return {
            "adapter_receipt_version": 1,
            "scope": "Caller-supplied identities and independent native output; numerical additivity only.",
            "row_id": self.row_id,
            "target_id": self.target_id,
            "unit": self.unit,
            "model_sha256": self.model_sha256,
            "reference_sha256": self.reference_sha256,
            "explainer": self.explainer,
            "reference_semantics": self.reference_semantics,
            "source_feature_ids": list(self.source_feature_ids),
            "feature_ids": list(self.feature_ids),
            "order_policy": self.order_policy,
            "output_ids": list(self.output_ids),
            "output_index": self.output_index,
            "source_output_names": (list(self.source_output_names) if self.source_output_names is not None else None),
            "base": self.base,
            "native_prediction": self.prediction,
            "reconstructed": self.reconstructed,
            "residual_native_minus_reconstructed": self.residual,
            "absolute_tolerance": self.abs_tol,
            "relative_tolerance": self.rel_tol,
            "v1_export_compatible": self.v1_compatible,
            "observed_inputs_included": self.observed_inputs is not None,
            "missing_policy": self.missing_policy,
        }


def from_shap_explanation(
    explanation, *, native_prediction, feature_ids, model_sha256, reference_sha256,
    explainer, reference_semantics, row_id, target_id, unit, batched=True,
    output_index=None, output_ids=None, expected_output_names=None,
    order_policy="reject", include_inputs=False, missing_policy="reject",
    abs_tol=TOL, rel_tol=TOL,
):
    """Convert one selected, complete scalar output into an immutable receipt.

    By default, require SHAP arrays shaped (1,F) / (1,F,K). Use batched=False
    explicitly for (F,) / (F,K) from an already sliced Explanation. Multioutput
    requires independent, ordered output_ids and an integer output_index.
    No guessed model output, automatically selected prediction class or inferred
    output scale is allowed. Actual native prediction is never overwritten.
    """
    if type(batched) is not bool or type(include_inputs) is not bool:
        raise ValueError("batched and include_inputs must be boolean")
    expected = _names(feature_ids, "expected feature IDs")
    source = _names(getattr(explanation, "feature_names", None), "Explanation.feature_names")
    if set(expected) != set(source):
        raise ValueError("Explanation features differ from the complete expected feature set")
    if order_policy not in ("reject", "align"):
        raise ValueError("order_policy must be 'reject' or explicit 'align'")
    if order_policy == "reject" and source != expected:
        raise ValueError("Explanation feature order differs; opt in to unique-name alignment")
    positions = [source.index(n) for n in expected]
    if missing_policy not in ("reject", "null"):
        raise ValueError("missing_policy must be 'reject' or explicit 'null'")
    _fingerprint(model_sha256, "model_sha256")
    _fingerprint(reference_sha256, "reference_sha256")
    for key, val in (("explainer", explainer), ("reference_semantics", reference_semantics),
                     ("row_id", row_id), ("target_id", target_id)):
        _identifier(val, key)
    if not isinstance(unit, str) or unit not in UNITS:
        raise ValueError("unsupported output unit")
    atol = _tolerance(abs_tol, "abs_tol")
    rtol = _tolerance(rel_tol, "rel_tol")
    pred = _number(native_prediction, "independent native prediction")
    raw_vals = _plain(getattr(explanation, "values", None))
    vals = _seq(_single_batch(raw_vals, "Explanation.values") if batched else raw_vals,
                "feature attribution axis")
    if len(vals) != len(source):
        raise ValueError("Explanation attribution length differs from feature names")
    raw_base = _plain(getattr(explanation, "base_values", None))
    if output_index is None:
        # Exactly one scalar per feature; nested output axes require explicit class selection.
        attrs = [_number(v, "SHAP attribution") for v in vals]
        if output_ids is not None and _names(output_ids, "output IDs") != (target_id,):
            raise ValueError("scalar output IDs must match the explicit target")
        ids = (target_id,)
        if isinstance(raw_base, (list, tuple)):
            if len(raw_base) != 1:
                raise ValueError("scalar base value must be scalar or a singleton")
            raw_base = raw_base[0]
        base = _number(raw_base, "base value")
    else:
        if type(output_index) is not int or output_index < 0:
            raise ValueError("output_index must be a nonnegative integer")
        ids = _names(output_ids, "independent output IDs")
        if output_index >= len(ids) or ids[output_index] != target_id:
            raise ValueError("output_index must select the explicit target_id")
        attrs = []
        for v in vals:
            coord = _seq(v, "SHAP output axis")
            if len(coord) != len(ids):
                raise ValueError("SHAP output axis differs from independent output IDs")
            # Refuse nonfinite values even outside the selected coordinate, not partial tensors.
            numeric = [_number(s, "SHAP attribution") for s in coord]
            attrs.append(numeric[output_index])
        bases = _seq(_single_batch(raw_base, "Explanation.base_values") if batched else raw_base,
                     "base output axis")
        if len(bases) != len(ids):
            raise ValueError("base output axis differs from independent output IDs")
        numeric_bases = [_number(v, "base value") for v in bases]
        base = numeric_bases[output_index]
    names = _source_output_names(explanation, len(ids))
    if expected_output_names is not None:
        declared = _names(expected_output_names, "expected Explanation.output_names")
        if names is None or declared != names:
            raise ValueError("source output names disagree with explicit expected output names")
    elif names is not None and names != ids and names != tuple(f"Output {i}" for i in range(len(ids))):
        raise ValueError("source output names are not the independently declared class IDs; supply expected_output_names to bind them")
    selected = tuple(attrs[i] for i in positions)
    if unit == "probability" and not (0 <= base <= 1 and 0 <= pred <= 1):
        raise ValueError("probability base and native output must lie within [0,1]")
    try:
        reconstructed = base + math.fsum(selected)
        residual = pred - reconstructed
    except (OverflowError, ValueError) as exc:
        raise ValueError("non-representable reconstruction") from exc
    if not math.isfinite(reconstructed) or not math.isfinite(residual):
        raise ValueError("non-finite reconstruction or residual")
    if not math.isclose(pred, reconstructed, abs_tol=atol, rel_tol=rtol):
        raise ValueError(f"native additivity failed: residual {residual:.17g} exceeds configured tolerance")
    inputs = None
    if include_inputs:
        raw = _plain(getattr(explanation, "data", None))
        data = _seq(_single_batch(raw, "Explanation.data") if batched else raw, "observed input axis")
        if len(data) != len(source):
            raise ValueError("observed inputs do not match complete expected feature IDs")
        inputs = tuple(_observed_scalar(data[i], missing_policy) for i in positions)
    return AdaptedExplanation(expected, selected, base, pred, unit, target_id, row_id,
                              model_sha256, reference_sha256, explainer, reference_semantics,
                              atol, rtol, reconstructed, residual, source, ids, output_index,
                              names, inputs, order_policy, missing_policy)


def aggregate_drift_snapshot(adapted, *, evaluation_sha256, metric="mean_abs_shap"):
    """Aggregate fully checked receipts under one contract; all rows must be supplied.

    Evaluation fingerprint/row IDs are caller assertions. The receipt tolerances
    may exceed local v1 tolerance but are bounded by the adapter, and must match
    for every row. No latent filtering or normalization of missing rows occurs.
    """
    _fingerprint(evaluation_sha256, "evaluation_sha256")
    rows = tuple(adapted)
    if not rows or not all(isinstance(x, AdaptedExplanation) for x in rows):
        raise ValueError("nonempty collection of AdaptedExplanation receipts required")
    first = rows[0]
    fields = ("feature_ids", "target_id", "unit", "explainer", "reference_semantics",
              "model_sha256", "reference_sha256", "abs_tol", "rel_tol", "output_ids", "output_index")
    if len(set(x.row_id for x in rows)) != len(rows):
        raise ValueError("duplicate row IDs in evaluation snapshot")
    if any(any(getattr(x, f) != getattr(first, f) for f in fields) for x in rows):
        raise ValueError("incompatible row contract, provenance, or tolerance")
    if metric not in ("mean_abs_shap", "mean_signed_shap"):
        raise ValueError("unsupported drift metric")
    n = len(rows)
    values = [math.fsum((abs(x.attributions[i]) if metric == "mean_abs_shap" else x.attributions[i])/n
                       for x in rows) for i in range(len(first.feature_ids))]
    snapshot = {
        "contract": {"feature_ids": list(first.feature_ids), "target_id": first.target_id,
                     "unit": first.unit,
                     "explainer": first._comparison_explainer_identity("aggregate_drift"),
                     "reference_semantics": first.reference_semantics, "metric": metric},
        "model_sha256": first.model_sha256,
        "reference_sha256": first.reference_sha256,
        "evaluation_sha256": evaluation_sha256,
        "values": values,
    }
    load_snapshot(snapshot)
    return snapshot
