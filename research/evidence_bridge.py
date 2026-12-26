"""Opt-in bridge from a pinned native binary model to the existing v2 adapter.

The feature mapping and label semantics must come from the caller's trusted
data loader. A positional Booster alone cannot attest to their truth.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import xgboost as xgb
from evidence_paths import path_oracle
from measure import bench, checksum, require
from xgb_model import checked_model

from shap_adapter import from_shap_explanation
from shap_local_v2 import describe_v2, from_adapted, load_v2_snapshot

ATOL = 2e-5
EXPLAINER = "XGBoost 3.1.3 CPU exact pred_contribs"
SEMANTICS = "Path-dependent tree cover with native scalar class-1 margin bias"


class Companion:
    """Compute actual scalar-margin contributions and bind source metadata."""

    def __init__(self, model, feature_names, target):
        _, width, _, self.model_digest = checked_model(model)
        self.names = tuple(feature_names)
        require(len(self.names) == width and len(set(self.names)) == width)
        require(all(type(f) is str and f.strip() for f in self.names))
        require(type(target) is str and target.strip())
        self.target = target
        self.model = model
        self.reference_digest = checksum(
            {
                "model": self.model_digest,
                "method": EXPLAINER,
                "semantics": SEMANTICS,
                "feature_order": self.names,
                "positive_label": target,
            }
        )

    def predict(self, rows):
        require(
            rows.dtype == np.float32
            and rows.ndim == 2
            and rows.shape[1] == len(self.names)
            and np.isfinite(rows).all(),
            "Expected a complete finite float32 table",
        )
        dm = xgb.DMatrix(rows, nthread=1)
        shap = self.model.predict(
            dm, pred_contribs=True, approx_contribs=False, strict_shape=True
        )
        require(shap.shape == (len(rows), 1, len(self.names) + 1))
        margin = self.model.inplace_predict(rows, predict_type="margin")
        prob = self.model.inplace_predict(rows, predict_type="value")
        require(np.array_equal(margin, self.model.predict(dm, output_margin=True)))
        require(np.array_equal(prob, self.model.predict(dm)))
        require(
            np.isfinite(shap).all()
            and np.isfinite(margin).all()
            and np.isfinite(prob).all()
        )
        return shap[:, 0, :], margin, prob

    def snapshot(self, values, margin, row, row_id):
        expl = SimpleNamespace(
            values=values[:-1],
            base_values=values[-1],
            data=row,
            feature_names=self.names,
        )
        checked = from_shap_explanation(
            expl,
            native_prediction=margin,
            feature_ids=self.names,
            model_sha256=self.model_digest,
            reference_sha256=self.reference_digest,
            explainer=EXPLAINER,
            reference_semantics=SEMANTICS,
            row_id=row_id,
            target_id=self.target,
            unit="log_odds",
            batched=False,
            include_inputs=True,
            abs_tol=ATOL,
            rel_tol=0.0,
        )
        # Exercise serialized JSON rather than assume a dataclass is portable.
        return json.loads(json.dumps(from_adapted(checked), allow_nan=False))

    def validate(self, s, values, margin, row, row_id):
        """Require external metadata and per-feature equality, beyond additivity."""
        attrs = load_v2_snapshot(s)
        expected = {
            "row_id": row_id,
            "model_sha256": self.model_digest,
            "reference_sha256": self.reference_digest,
            "explainer": EXPLAINER,
            "reference_semantics": SEMANTICS,
            "target_id": self.target,
            "output_ids": [self.target],
            "output_index": None,
            "feature_ids": list(self.names),
        }
        require(
            all(s[k] == v for k, v in expected.items()), "Snapshot identity mismatch"
        )
        record = s["record"]
        receipt = s["native_additivity"]
        require(
            record["unit"] == "log_odds"
            and record["prediction"] == float(margin)
            and record["base"] == float(values[-1])
            and receipt["absolute_tolerance"] == ATOL
            and receipt["relative_tolerance"] == 0.0,
            "Scale, output or policy mismatch",
        )
        observed = s["observed_inputs"]
        require(
            type(observed) is dict
            and all(
                type(observed[k]) is float and observed[k] == float(x)
                for k, x in zip(self.names, row, strict=True)
            ),
            "Source row mismatch",
        )
        require(
            all(
                attrs[k] == float(v)
                for k, v in zip(self.names, values[:-1], strict=True)
            ),
            "Contribution mismatch",
        )
        claims = describe_v2(s)["claims"]
        require(len(claims) == len(self.names))
        for c in claims:
            f = c["feature"]
            v = attrs[f]
            require(
                c["unit"] == "log_odds"
                and c["value"] == v
                and c["rank"] == 1 + sum(abs(w) > abs(v) for w in attrs.values())
                and c["direction"]
                == ("increase" if v > 0 else "decrease" if v < 0 else "zero"),
                "Claim mismatch",
            )
        return claims


def check_values(c, rows, features):
    """Independent logical, path-wise and numerical validation for every row."""
    (native, margin, prob), predict_ms = bench(lambda: c.predict(rows))
    (bias, expected, terminal, count, repeated), oracle_ms = bench(
        lambda: path_oracle(c.model, rows)
    )
    phi = native[:, :-1].astype(float)
    delta = np.abs(expected - phi)
    bias_delta = np.abs(native[:, -1].astype(float) - bias)
    add = np.array(
        [
            abs(float(m) - float(b) - math.fsum(v))
            for m, b, v in zip(margin, native[:, -1], phi, strict=True)
        ]
    )
    errors = {
        "max_attribution_error": float(delta.max()),
        "max_bias_error": float(bias_delta.max()),
        "max_additivity_error": float(add.max()),
        "max_path_to_native_margin_error": float(
            np.max(abs(terminal - margin.astype(float)))
        ),
    }
    require(max(errors.values()) <= ATOL, f"Numerical validation failed {errors}")

    def cases():
        receipts = []
        for i, (row, values, m) in enumerate(zip(rows, native, margin, strict=True)):
            key = f"heldout-{i}"
            snap = c.snapshot(values, m, row, key)
            c.validate(snap, values, m, row, key)
            receipts.append(checksum(snap))
        return checksum(receipts)

    receipt_hash, v2_ms = bench(cases)
    near = np.abs(phi) <= ATOL
    rank = np.sort(np.abs(phi[:, features]), axis=1)
    fragile = (rank[:, -1] - rank[:, -2]) <= 2 * ATOL
    changed = np.argmax(np.abs(expected[:, features]), axis=1) != np.argmax(
        np.abs(phi[:, features]), axis=1
    )
    require(not np.any(changed & ~fragile))
    require(not np.any((np.sign(expected) != np.sign(phi)) & ~near))
    info = {
        **errors,
        "paths": count,
        "repeated_feature_paths": repeated,
        "max_abs_tolerance": ATOL,
        "all_feature_terms": phi.size,
        "near_zero_terms": int(near.sum()),
        "sign_disagreements": int((np.sign(expected) != np.sign(phi)).sum()),
        "top_two_within_2atol": int(fragile.sum()),
        "top_rank_disagreements": int(changed.sum()),
        "snapshots_sha256": receipt_hash,
        "target_id": c.target,
        "reference_sha256": c.reference_digest,
        "model_sha256": c.model_digest,
        "predict_ms": predict_ms,
        "path_oracle_ms": oracle_ms,
        "v2_ms": v2_ms,
    }
    return phi, margin, prob, info
