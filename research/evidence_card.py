"""Create or independently replay one deterministic observed-edit report.

Use only the pinned, numerical study models fitted locally by this command.
Reports contain actual local inputs. Keep them in an ignored location.
"""

import argparse
import hashlib
import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from evidence_bridge import Companion
from evidence_data import FOLLOWUP_COUNT, SOURCES, load
from measure import ROOT, checksum, require
from observed_reference import reference
from observed_support import Profiles, Support, goal

from shap_local_v2 import compare_v2

SCHEMA = "observed-single-edit-v1"
MAX_BYTES = 1_000_000


def reject_constant(_):
    raise ValueError("Non-finite JSON number")


def unique_pairs(pairs):
    obj = {}
    for name, value in pairs:
        require(name not in obj, "Duplicate JSON key")
        obj[name] = value
    return obj


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )


def decode(raw):
    require(type(raw) is bytes and len(raw) <= MAX_BYTES, "Report must be <=1 MB")
    obj = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique_pairs,
        parse_constant=reject_constant,
    )
    require(type(obj) is dict and obj.get("schema") == SCHEMA, "Unknown report schema")
    canonical(obj)
    return obj


def match(actual, expected):
    """Compare parsed object values and types, allowing formatting differences."""
    require(
        canonical(actual) == canonical(expected),
        "Report differs from independent replay",
    )


def render(obj):
    """Render only trusted, newly computed fields. Never render an untrusted file."""
    before = obj["original"]["record"]
    q = obj["question"]
    top = obj["largest_editable_contribution"]
    best = obj["nearest"]
    target = obj["original"]["target_id"].replace("_", " ")
    words = "at least" if q["relation"] == "ge" else "at most"
    text = [
        f"The model gives {target} a probability of {q['original_probability']:.9g}. "
        f"Its raw margin is {before['prediction']:.9g} log-odds and the attribution baseline is {before['base']:.9g}.",
        f"Among editable inputs, {top['feature']} has the largest absolute SHAP contribution "
        f"({top['value']:+.9g} log-odds).",
        f"The requested probability is {words} {q['level']}. "
        f"{obj['feasible_features']} of {len(q['editable'])} inputs can reach it on their own.",
    ]
    if best is None:
        text.append("No single edit to an observed training value reaches the target.")
    else:
        if top["best_edit"] is None:
            text.append(
                f"Changing {top['feature']} alone cannot reach that target on this support."
            )
        elif top["feature"] != best["feature"]:
            text.append(
                f"Changing {top['feature']} can reach the target. Another input wins the distance and tie rules."
            )
        text.append(
            f"The nearest supported edit changes {best['feature']} from {best['from']:.9g} to "
            f"{best['to']:.9g}. The model then gives probability {best['probability']:.9g}. "
            f"Distance is {best['distance']:.9g} of the fitted training span."
        )
        d = obj["contrast"]
        text.append(
            f"The margin changes by {d['native_prediction_delta']:+.9g} log-odds. "
            f"The edited input's attribution changes by {obj['edited_change']:+.9g} and the other "
            f"attributions change by {obj['fixed_net_change']:+.9g} in total. "
            f"The baseline change is {d['base_delta']:+.9g} and the numerical remainder is "
            f"{d['decimal_numeric_residual_component']:+.9g}."
        )
    text.append(
        "Displayed values are rounded. The search holds all other inputs fixed. "
        "Individual training values do not establish joint feasibility or causation."
    )
    return "\n".join(text)


def contrast_parts(before, after, name):
    """Check the companion decomposition with individual record spellings."""
    result = compare_v2(before, after)
    require(result["status"] == "shared_reference_delta" and result["causal"] is False)
    with localcontext() as ctx:
        ctx.prec = 1000
        a, b = before["record"], after["record"]

        def dec(x):
            return Decimal(str(x))

        changes = {
            x["name"]: dec(y["shap"]) - dec(x["shap"])
            for x, y in zip(a["features"], b["features"], strict=True)
        }
        by_id = {
            r["feature"]: Decimal(r["attribution_delta_decimal"])
            for r in result["feature_deltas"]
        }
        require(changes == by_id)
        delta = dec(b["prediction"]) - dec(a["prediction"])
        base = dec(b["base"]) - dec(a["base"])
        require(
            delta == Decimal(result["native_prediction_delta_decimal"]) and delta != 0
        )
        require(base == Decimal(result["base_delta_decimal"]))
        require(
            delta
            == base
            + sum(changes.values())
            + Decimal(result["decimal_numeric_residual_component_exact"])
        )
        return (
            result,
            float(changes[name]),
            float(sum(v for k, v in changes.items() if k != name)),
        )


class Study:
    def __init__(self, data, model):
        self.data = data
        self.model = model
        self.source = Companion(model, data.names, data.target)
        self.support = Support(data.x, data.eligible)
        self.support_hash = self.support.digest()
        self.profiles = Profiles(model, self.support)

    @classmethod
    def open(cls, name):
        data = load(name, followup=True)
        study = cls(data, data.fit())
        prior = json.loads((ROOT / "results/evidence.json").read_text())["datasets"][
            name
        ]
        require(
            data.splits["train_sha256"] == prior["splits"]["train_sha256"]
            and data.splits["previous_evaluation_sha256"]
            == prior["splits"]["evaluation_sha256"]
            and study.source.model_digest == prior["companion"]["model_sha256"]
            and study.source.reference_digest == prior["companion"]["reference_sha256"]
            and study.support_hash == prior["support_sha256"]
            and checksum(data.names) == prior["features_sha256"],
            "Fitted source differs from the published study",
        )
        return study

    def case(self, index):
        require(
            type(index) is int and 0 <= index < len(self.data.test),
            "Case index out of range",
        )
        return self.data.test[index]

    def _live(self):
        raw = self.model.save_raw(raw_format="json")
        require(
            hashlib.sha256(raw).hexdigest() == self.source.model_digest,
            "Booster changed after preparation",
        )

    def receipt(self, x, case_id):
        attrs, margin, p = self.source.predict(x[None, :])
        snap = self.source.snapshot(attrs[0], margin[0], x, case_id)
        self.source.validate(snap, attrs[0], margin[0], x, case_id)
        return snap, float(p[0])

    def _assemble(self, i, x, original, p, answers):
        results, best = answers
        data = self.data
        t, up = goal(p)
        attrs = original["record"]["features"]
        top = max(data.eligible, key=lambda j: abs(attrs[j]["shap"]))

        def edit(e):
            if e is None:
                return None
            j = e.feature
            lo, hi = self.support.columns[j][[0, -1]]
            require(
                e.value != x[j] and (e.probability >= t if up else e.probability <= t)
            )
            return {
                "feature": data.names[j],
                "from": float(x[j]),
                "to": e.value,
                "probability": e.probability,
                "training_min": float(lo),
                "training_max": float(hi),
                "distance": float(e.distance),
                "distance_fraction": [e.distance.numerator, e.distance.denominator],
            }

        new = contrast = changed = fixed = None
        if best is not None:
            x2 = x.copy()
            x2[best.feature] = best.value
            require(
                np.count_nonzero(x2 != x) == 1
                and best.value in self.support.columns[best.feature]
            )
            new, p2 = self.receipt(x2, original["row_id"] + "-edited")
            require(p2 == best.probability, "Edited probability mismatch")
            contrast, changed, fixed = contrast_parts(
                original, new, data.names[best.feature]
            )
        result = {
            "schema": SCHEMA,
            "source": {
                "dataset": data.name,
                "followup_case": i,
                "training_sha256": data.splits["train_sha256"],
                "evaluation_sha256": data.splits["evaluation_sha256"],
                "support_sha256": self.support_hash,
            },
            "question": {
                "unit": "probability",
                "original_probability": p,
                "level": t,
                "relation": "ge" if up else "le",
                "support": "fit_set_column_values",
                "editable": [data.names[j] for j in data.eligible],
                "order": "absolute_change_over_fit_span_then_column_index_then_value",
            },
            "original": original,
            "largest_editable_contribution": {
                "feature": data.names[top],
                "value": attrs[top]["shap"],
                "unit": "log_odds",
                "best_edit": edit(results[top]),
            },
            "feasible_features": sum(e is not None for e in results.values()),
            "nearest": edit(best),
            "edited": new,
            "contrast": contrast,
            "edited_change": changed,
            "fixed_net_change": fixed,
            "causal": False,
        }
        result["text"] = render(result)
        return result

    def candidate(self, i):
        self._live()
        x = self.case(i)
        original, p = self.receipt(x, f"{self.data.name}-followup-{i}")
        return self._assemble(i, x, original, p, self.profiles.query(x, p))

    def direct(self, i):
        """Rebuild from native evaluations of every observed candidate value."""
        self._live()
        x = self.case(i)
        original, p = self.receipt(x, f"{self.data.name}-followup-{i}")
        full, grid, _, n = reference(
            self.model, self.profiles.snapshot, self.data.x, self.data.eligible, x, p
        )
        return self._assemble(i, x, original, p, full), grid[1], n

    def verify(self, i, report):
        expected, _, _ = self.direct(i)
        match(report, expected)
        return expected["text"]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("show", "make", "check"))
    cli.add_argument("dataset", choices=tuple(SOURCES))
    cli.add_argument(
        "case",
        type=int,
        help=f"Zero-based additional holdout position 0..{FOLLOWUP_COUNT - 1}",
    )
    cli.add_argument(
        "report", type=Path, nargs="?", help="Local JSON to verify, only for check"
    )
    args = cli.parse_args(argv)
    if (args.action == "check") != (args.report is not None):
        cli.error("Supply the report path only with check")
    if not 0 <= args.case < FOLLOWUP_COUNT:
        cli.error("Case index out of range")
    try:
        if args.action == "check":
            with args.report.open("rb") as f:
                submitted = decode(f.read(MAX_BYTES + 1))
        study = Study.open(args.dataset)
        if args.action != "check":
            submitted = study.candidate(args.case)
        rendered = study.verify(args.case, submitted)
        if args.action == "make":
            print(canonical(submitted))
        else:
            print(rendered)
        return 0
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        print(
            f"Unable to verify report ({type(exc).__name__}). Check the case, input and fitted source.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
