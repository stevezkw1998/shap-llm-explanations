# Optional integration replay: native SHAP adapter and CLE-SH

[CLE-SH](https://doi.org/10.1109/ACCESS.2026.3654890) by Kyungjin Kim, Youngro Lee and Jongmo Seo (IEEE Access, 2026;
[author preprint v2, reference 58](https://arxiv.org/html/2409.12578v2))
cites the original SHAP + LLM paper. Its [official Python package](https://pypi.org/project/cle-sh/1.0.0/)
consumes aligned feature data and SHAP arrays to generate statistical
explanations. This independent compatibility demonstration uses that
unmodified API after validating named native SHAP records. It is not a
reproduction of their paper's experiment or evidence of third-party adoption.

## Reproduce (optional dependencies; CPU only)
Python 3.12.13; recorded on macOS arm64. The pinned UCI data archive contains
nonpersonal physical measurements: I-Cheng Yeh (2007), [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67),
licensed [CC BY 4.0](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).
The archive is downloaded explicitly and is not distributed in this repo.
Install into a separate environment, from the repository root:

```sh
python3.12 -m venv .venv/clesh
. .venv/clesh/bin/activate
mkdir -p data outputs
python -m pip install -r requirements-clesh.txt
curl --fail --location --proto '=https' \
  'https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip' \
  -o data/concrete.zip
python examples/native_clesh_adapter.py data/concrete.zip --output outputs/clesh-summary.json
```

The script requires the exact public archive SHA256
`dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7`.
Supply the same archive directly if already downloaded. Running the example
itself requires no network/API calls, keys, external model checkpoints, or
private inputs. The optional output is aggregate JSON; existing output files
are not overwritten. Dependencies are separate from the core project.

## Protocol and results

RandomForestRegressor (64 trees, depth 6, seed 2026) is fitted on 772
training rows (split seed 818, 75% train); 80 distinct held-out rows are
selected with seed 417. SHAP TreeExplainer uses path-dependent tree
cover. Independent native model predictions are in MPa. Features and output
target are explicitly named; modeled reference and model fingerprints are
local run identities, not authenticated artifact signatures. A bounded
numeric tolerance of `2e-5` absolute and relative is used, alongside the
unchanged strict v1 policy. The baseline independently checks ordered
feature names and additive reconstruction against native model prediction.

| Condition | Released adapter | Direct name/additivity baseline |
|---|---:|---:|
| Correct explanation | 80/80 accepted (strict and bounded) | 80/80 accepted |
| Deliberately reversed named feature order | 80/80 refused by default | 80/80 refused |
| Opt-in exact name alignment | 80/80 original vectors restored | 80/80 restored |
| Wrong-row attribution paired with another row's native prediction | 80/80 refused | 80/80 refused |
| Deliberately mismatched native unit (MPa → psi) | 80/80 refused | 80/80 refused |

Reported numeric point estimates below are from the macOS arm64 replay. An independent pinned Linux replay reproduced all acceptance counts and the feature rankings, but fitted-model estimates varied slightly (age 7.093306 vs 7.091988 MPa; cement 6.014186 vs 6.022134 MPa; maximum rank-value difference 0.00794746 MPa). Exact numeric agreement across platforms is not required. Maximum absolute native reconstruction residual for clean data:
`6.395e-14` MPa; no identical-native-output collisions in this sample.

CLE-SH's documented unmodified positional-array API ran the complete
analysis on four matrices, with eight univariate and eight interaction
outputs each. Passing an intentionally reversed **unnamed** attribution
matrix while keeping the original feature DataFrame changed labels:
the correct ranking began with age (7.091988 MPa), cement (6.022134 MPa);
the misaligned ranking began with cement (7.091988), age (6.022134).
The adapter's explicit name alignment recovered the original vector and
ranking exactly. Wrong row ordering preserved the global mean-absolute
importance ranking, illustrating that aggregate metrics do not identify row
pairing. Numerical curve-fit warnings in CLE-SH were not scored as failures.

The test intentionally violates the documented alignment requirement.
It does **not** establish an upstream bug or that actual studies made this
mistake. The straightforward baseline is equally effective; no new
attribution estimator, novelty or statistical performance advantage is
claimed. Neither implementation verifies independently supplied identities,
nor can additive equality detect incorrect provenance when model outputs
coincide or all labels are falsely asserted. This is a defensive interop
pattern, not causal validation, independent adoption, or a faithful
replication of the citing paper's original experiments.
