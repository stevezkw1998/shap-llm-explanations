# Changelog

## Unreleased

- Add `benchmarks/` with two explicitly qualified contrast/analyst-query
  reproducibility pilots, public dataset citations, fixed holdout indices,
  synthetic prompts, objective scoring and aggregate results. No raw API
  logs, data, model weights or credentials. Optional inference defaults to
  dry-run and rejects unrecognized request fields, excessive or duplicate
  jobs and non-finite/insufficient budget; the reserve is a local estimate
  and not a guaranteed provider billing cap.

- Add optional local-only Python packaging and a `shap-narrative` console
  entry point; preserve direct scripts, first-party imports, MIT license and
  zero runtime dependencies. Add a read-only GitHub Actions unit-test workflow
  for Python 3.9/3.12 that neither calls APIs nor installs a model.

- Add `contrast` to produce signed, reconciled shared-reference SHAP attribution
  differences, ranks and explicit observed-input change flags. Changed context
  yields arithmetic-only output; incomparable target, unit, features or
  inconsistent base abstains. Include the interacting `f(x,y) = xy` control
  showing why a difference of SHAP vectors is not pair-reference attribution.
- Add `drift` for provenance-first comparison of aggregate SHAP snapshots and
  descriptive exact factorial decomposition only with complete replay. Reject
  incompatible contracts, conflicting repeated states and unknown schema; do
  not infer a cause, regression or contribution from missing replay cells.
- Document new strict v1 comparison schema, fingerprints' trust boundary,
  expected nonzero CLI statuses, safe synthetic fixtures and optional pinned
  public Wine model-backed smoke test using independent model-output checking
  and a Möbius oracle.
- Reject non-finite and out-of-range numeric results even when finite input
  snapshots overflow during endpoint subtraction, marginal/interaction replay
  or summation. Fail closed via CLI exit 2 without a partial JSON document.
- Preserve existing `explain` and `audit`, original tests and citation metadata.
  All four CLI commands remain standard-library-only. Optional CPU test has
  separate requirements. These changes are new companion software, not a claim
  of a novel SHAP estimator or evidence of historical paper experiments.
