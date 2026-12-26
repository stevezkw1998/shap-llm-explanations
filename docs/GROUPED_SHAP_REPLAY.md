# Optional recipe: verify sums after regrouping SHAP contributions

[SHAP issue #5202](https://github.com/shap/shap/issues/5202) reports a partial
mapping to an existing feature name that drops that feature's attribution.
The issue was open when independently read on 2026-12-25. We reproduced the
behavior using released SHAP 0.52.0 and 0.54.1 (the latest release at that check).
The same grouping implementation was present in upstream source
[6a62529602a6df6067675d8532f3cbf5a7796230](https://github.com/shap/shap/blob/6a62529602a6df6067675d8532f3cbf5a7796230/shap/_explanation.py);
a separate Linux replay tested that source. The existing issue has priority;
this example does not claim to discover or patch the upstream problem.

## Check a known original snapshot before grouping

```python
from examples.validate_grouped_shap import validate_grouped_sum

# Caller supplies complete checked v2 scalar snapshots, before and after grouping.
# Every unmentioned original feature maps to itself; the named mapping is one-hop.
sums = validate_grouped_sum(original_snapshot, grouped_snapshot, {"x": "y", "z": "w"})
# Raises ValueError on invalid snapshot, context, map, group IDs or group values.
```

Retain the original snapshot **before** grouping. Choose the map independently
of the grouped result. The example validates complete v2 schemas, requires the
same row, model/reference, explainer, reference semantics, scalar target/output
axis, unit, prediction, base, and native tolerance policy, then computes each
group using the original values with `math.fsum`. Group values must match
within a fixed absolute and relative tolerance of 1e-12; total-native validation
uses its separately declared tolerance. Missing or extra groups, duplicate
feature names, unknown original IDs, blank group IDs, and invalid or overflowing
numbers fail closed. Group output order may differ; validation is by name.

This is validation of sums of existing contributions. It is not a grouped
coalition/Shapley estimator, causal explanation, authentication of caller-supplied
IDs/values, or validation of observed input values. Error cancellation within a
single group or numerical differences within tolerance cannot be detected.
If the original values were incorrect or are unavailable, this recipe cannot
prove or reconstruct them. An explicit destination identity (e.g.
`{"x":"y","y":"y"}`) is a workaround in the tested affected releases only;
retain and check the source rather than assume that a workaround is universal.

## Reproduce the measured behavior

Python 3.12.13, macOS arm64. This optional example needs no APIs, model
downloads, or external dataset downloads at runtime; scikit-learn bundles
the UCI Wine dataset (Aeberhard and Forina, [DOI](https://doi.org/10.24432/C5PC7J),
[CC BY 4.0](https://archive.ics.uci.edu/dataset/109/wine), nonpersonal chemical
measurements). The existing dependency-free starter and CLI remain unchanged.

From repository root, create a separate environment:

```sh
python3.12 -m venv .venv/grouped-shap
. .venv/grouped-shap/bin/activate
python -m pip install -r requirements-grouped-shap.txt
python examples/grouped_shap_replay.py
python -m unittest discover -s tests
```

The pinned environment uses SHAP 0.54.1. A separate replay used SHAP 0.52.0 on
the same training split and held-out rows (not 48 independent observations).
The replay exits nonzero if the intentionally pinned affected-version behavior
differs; a future upstream fix may change the partial-map outcome and should
not be interpreted as a regression of this validation recipe.

### Real fitted model (24 distinct held-out rows)

RandomForestClassifier, 32 trees, depth 4, model seed 2026; stratified 75/25
train-test split seed 816, then 24 held-out cases chosen with seed 911.
TreeExplainer path-dependent attributions for class 0; native model probabilities
are independently queried via predict_proba.

| Condition | Total adapter | Group check | Simple total baseline | Simple per-group arithmetic |
|---|---:|---:|---:|---:|
| Original | 24/24 | 24/24 | 24/24 | 24/24 |
| Affected partial mapping into an existing feature | 0/24 | 0/24 | 0/24 | 0/24 |
| Explicit identity for destination | 24/24 | 24/24 | 24/24 | 24/24 |

Both tested releases yielded these counts. Max native residual for the partial
map was 0.03229920933 probability (3.23 percentage points), and maximum per-group
arithmetic error was the same to displayed precision. The original and explicit
identity maximum native residual was 1.6653e-16 in the Mac replay. Tiny numerical
differences across platforms are possible.

### Independent analytic cancellation control

For f(x,y,z,w)=x+2y+z−2w with zero background and point (3,1,1,1),
the known individual contributions are [3,2,1,−2] (up to floating-point rounding).
Actual SHAP ExactExplainer reproduced them. Native output = 4.
Partial map {"x":"y","z":"w"} produces named group values [3,1] rather than
the intended [5,−1] in both affected releases. Both vectors sum to 4.
Thus the normal total-only gate accepts the incorrect vector in this analytic
control, while the group-wise check detects the discrepancy. The explicit
destination identity map produces the intended values within tolerance.

The independent straightforward per-group arithmetic baseline detects exactly
the same corruption as the recipe. The added benefit is composition with
the existing explicit provenance and numeric snapshot contracts, not a
novel attribution algorithm or statistical performance improvement.
