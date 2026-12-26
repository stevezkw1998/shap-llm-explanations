# Optional native SHAP adapter replay on public Wine data

This is a notebook-free CPU engineering check of the adapter and opt-in V2
native numeric contract, not an attribution-estimation paper or a human
usability study. It is separate from the original V1 Wine compare/drift example
and does not change the four V1 CLI commands or the package's dependencies.

## Reproduce

Use Python 3.12 in a fresh optional environment. Do not combine its pins with
the older `requirements-replay.txt` example.

```bash
python3.12 -m venv ../.venv-native-wine
source ../.venv-native-wine/bin/activate
python -m pip install -r requirements-native-wine.txt
python examples/native_wine_adapter.py
```

The script checks the pinned versions, prints them, and emits only structured
summary evidence and public dataset row indices. The exact released versions
used and verified for the reported run were Python 3.12.16, SHAP 0.52.0,
XGBoost 3.1.3, scikit-learn 1.8.0, numpy 2.3.5, pandas 2.2.3, SciPy 1.17.0
and the other optional requirements listed. It was run on Linux x86_64.
The standard XGBoost Linux wheel may install NCCL even though this example
uses CPU only. No downloads, credentials, external models or API calls are
used at runtime. Binary-wheel availability and floating-point results can
vary by platform; `--allow-environment-variation` explicitly permits a
non-pinned run and reports the mismatch rather than treating it as a release
reproduction.

Dataset: Aeberhard, S. & Forina, M. (1992), *Wine*, UCI Machine Learning
Repository, [DOI 10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J),
[dataset and CC BY 4.0 notice](https://archive.ics.uci.edu/dataset/109/wine).
The code uses the non-personal dataset bundled in
`sklearn.datasets.load_wine`; no external files or dataset redistribution.
Dataset-matrix hash (names and canonical little-endian float64 values):
`42d647ed73c86e97bbd69c5e226dc8613abacbf9dc7bf5ae030755c021279d96`.

## What is compared

One fixed stratified split (133 train, 45 held-out), then 24 distinct held-out
rows selected without replacement and repeated under four model-output
configurations, making **96 model/output records, not 96 independent input
rows**. Three fixed fitted estimators (binary XGBoost, multiclass XGBoost and
RandomForest), 32 train-only interventional background rows, and deterministic
model/feature/class configuration. The adapter is supplied an independently
queried native prediction, not an output reconstructed by SHAP.

- **Manual control:** a deliberately unsafe manual exporter sets prediction
  to base plus the supplied SHAP values. It can pass the schema despite
  disagreeing with the actual model; its count is not a fidelity score.
- **Strict V1:** requires matching the independently supplied native output
  within the original absolute/relative tolerances 1e-8. No silent rounding
  or reconstruction replacement.
- **Opt-in V2:** same native output with explicitly bounded absolute/relative
  tolerance 2e-5, verifies residual before export, and preserves the native
  prediction and residual through JSON serialization. This is a selected
  experimental numeric policy, not universal production advice. A relative
  tolerance can permit a larger absolute deviation for large-scale outputs.

| Released SHAP 0.52.0, 24 records per config | Manual accepted | Strict V1 exports | Native V2 exports |
|---|---:|---:|---:|
| Binary XGB raw log-odds | 24 | 0 | 24 |
| Binary XGB interventional probability | 24 | 18 | 24 |
| Multiclass XGB raw selected class | 24 | 1 | 24 |
| Multiclass RF interventional probability | 24 | 8 | 23 |
| **Total** | **96/96** | **27/96** | **95/96** |

The one remaining released-version V2 rejection was a real RF attribution
reconstruction discrepancy in this run (absolute native residual
0.04166666637254063, i.e. about 4.17 probability points). V2 did not mask it.
The other three maximum native residuals were 1.03e-6 (binary raw), 4.46e-8
(binary probability) and 7.96e-7 (multiclass raw). Many numerically normal
records fall outside the strict V1 tolerance; this is a practical conversion
compatibility issue, not permission to overwrite actual model output.

## Explicit release/backend limitation

A separate, synthetic one-feature threshold control (not part of the 96
records) has known native-class probability residual 1.0 on SHAP 0.52.0.
The naive manual control accepts that reconstructed result; V1 and V2 reject
it. The replay deliberately disables SHAP's own additivity check **only to
allow this diagnostic comparison**, then verifies independently from the
native model. Do not disable validation in normal use.

The related threshold precision and background precision issues are already
addressed upstream: SHAP [#5116](https://github.com/shap/shap/issues/5116) /
[merged PR #5365](https://github.com/shap/shap/pull/5365), and
[#5401](https://github.com/shap/shap/issues/5401) /
[merged PR #5402](https://github.com/shap/shap/pull/5402).
The same script was separately run on an independently built **unmodified
official main commit `6a62529602a6df6067675d8532f3cbf5a7796230`** using
`--allow-environment-variation`. There the synthetic residual was zero, all
96 V2 Wine records passed, and only 28 passed unchanged strict V1. This
confirms the already-merged fixes in that tested source build. It is not a
recommendation to deploy an unreleased development build, or a claim of a
newly discovered upstream issue. The example defaults to the verified
published version and reports a non-pinned run explicitly.

The adapter checks stated feature/target identities and independently
supplied native additivity, not the authenticity of external model metadata
or correctness of every individual SHAP contribution. Results are limited
to these fixed models, objectives, data, versions and chosen tolerance;
there is no claim about causality or paper novelty.
