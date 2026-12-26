# SHAP + LLM explanations: auditable feature-attribution narratives

Turn local **SHAP feature attributions** into clear natural-language model explanations,
and verify whether structured explanation claims preserve the feature, sign, numeric
value, magnitude rank, and model-output scale. Runs offline with Python 3.9+, no
model downloads, SHAP installation, or API key required for the starter examples.

Research companion to [**Enhancing the Interpretability of SHAP Values Using Large Language Models**](https://arxiv.org/abs/2409.00079)
by **Xianlong Zeng and Kewen Zhu** ([v2, March 2026](https://arxiv.org/abs/2409.00079v2)). The original [v1, August 2024](https://arxiv.org/abs/2409.00079v1) listed Xianlong Zeng alone.
[Paper DOI](https://doi.org/10.48550/arXiv.2409.00079) · [Citation](CITATION.cff) · [Research roadmap](docs/ROADMAP.md)

## Quick start

```bash
git clone https://github.com/stevezkw1998/shap-llm-explanations.git
cd shap-llm-explanations
python3 shap_narrative.py explain examples/record.json
python3 -m unittest discover -s tests -v
```

Alternatively, install this **development candidate from a local checkout**
into a virtual environment (no runtime dependencies):

```bash
python -m pip install .
shap-narrative explain examples/record.json
shap-narrative --help
```

The distribution name is `stevezkw1998-shap-llm-explanations`; it is not
published on PyPI. The optional entry point is equivalent to running
`python shap_narrative.py` directly. The first-party Python APIs remain
`shap_narrative.explain`, `shap_narrative.audit`,
`contrastive_delta.contrast_document` and `provenance_drift.compare_document`.
To avoid installing even build tools, use the direct-script Quick start above.

The example is synthetic: a base output of -0.3 log-odds plus three
attributions (+0.7, -0.2, +0.3) yields 0.5 log-odds. The deterministic
narrative reports each direction, value and magnitude rank. The audit
returns `valid: true`, `coverage: 1.0`.

To test deliberately invalid machine-readable claims:

```bash
python3 shap_narrative.py audit examples/record.json examples/bad_claims.json
# expected exit 1; direction and scale mismatches, unknown feature and missing claims
```

## Compare two explanations or model versions

```bash
# Shared-reference comparison, including changed attribution vs changed input
python3 shap_narrative.py contrast examples/contrast_shared_reference.json
# Complete version/context replay; descriptive factor effects
python3 shap_narrative.py drift examples/drift_complete.json
# Both return exit 0 in these valid synthetic examples.
```

The comparison ledger reconciles `prediction_delta = base_delta + sum(attribution_delta)`.
It separates changes in a feature's attribution from changes in its recorded
input value. Model/reference/explainer changes are explicitly flagged as
arithmetic-only; incompatible class, unit or features abstain. The drift tool
first compares artifact fingerprints, then allocates aggregate attribution
changes across model, reference and evaluation versions **only if complete
factorial replay is provided**. Incomplete or arithmetic-only comparisons
return exit 1; malformed or incompatible drift schemas return exit 2. These
commands use only the standard library. They do not prove causation, forecast
unseen outcomes, validate supplied fingerprints or determine model performance.
See [comparison schemas and worked examples](docs/COMPARISONS.md).

## Input and outputs

Supply one JSON object for a scalar model output with a common baseline.
The complete set of attributions must sum with the baseline to the output.
Use the actual explainer output scale, not a post-transformed probability.

```json
{"base":-0.3,"prediction":0.5,"unit":"log_odds","features":[
  {"name":"feature_A","shap":0.7},
  {"name":"feature_B","shap":-0.2},
  {"name":"feature_C","shap":0.3}
]}
```

Supported units: `raw`, `log_odds`, `probability`. Ranks use absolute values
and ties share a rank. A scalar SHAP explanation from a user-provided explainer can
be converted to this record by pairing its feature names with the corresponding
values; explicitly choose the correct model output and class. The four CLI commands do not compute SHAP values, run XGBoost, or infer a model's output scale. An optional CPU-only Wine demo separately exercises real trained models (see the comparison guide).

For an existing, named single-row SHAP Explanation, the optional dependency-free
Python adapter `shap_adapter.from_shap_explanation` requires an independently
computed native model output and explicit feature, class, output-scale and
artifact identities. It does not infer these from SHAP. The opt-in
`shap_local_v2` Python interface validates a bounded tolerance receipt and retains
the actual native output and explicit numeric residual. The existing v1 export
and four CLI commands retain their strict tolerance and schema unchanged.
See [adapter and separate v2 API](docs/ADAPTER.md). For a separate optional pinned CPU replay on public Wine data, see the [native Wine adapter example](docs/NATIVE_WINE_REPLAY.md). This replay measures compatibility with independently queried native outputs, not the fidelity of every attribution or a new attribution method. For a separate optional CPU-only test of interoperability with the real citing CLE-SH toolkit on public industrial data, see the [CLE-SH adapter replay](docs/CLESH_REPLAY.md). For a separate defensive arithmetic check for regrouped SHAP contributions, see the [grouped SHAP validation recipe](docs/GROUPED_SHAP_REPLAY.md). For a separate optional real CPU forecast-horizon integration with KIT SHAP4TSFMs, see [the time-series replay](docs/KIT_TSFM_REPLAY.md).

An LLM integration can generate a list of claims with
`kind: "contribution"`, `feature`, `value`, `direction`,
`rank`, and `unit`, pass those claims to `audit`, and use
`explain` as a deterministic fallback. Only these typed numeric claims are
checked. A fluent free-form paragraph can still contain unsupported assertions;
this tool deliberately does not claim to verify arbitrary prose.

## Paper versus this software

The preprint describes using natural language to make SHAP explanations easier
to understand, with an implementation using locally deployed Mistral 7B and
an illustrative XGBoost Titanic example. It discusses the need for user studies,
domain adaptation and usability metrics. It does not provide a large,
controlled comparison of faithfulness or user comprehension.

This is a **newly written independent companion starter**, not the historical
experiment implementation or a reproduction of its reported narrative examples.
The default test fixtures are invented, contain no patient, financial or
other private records, and are not benchmark performance results. The optional
Wine demo is a software smoke test on public non-personal data. The separate
engineering benchmark section reports new, scoped LLM pilots; neither the
software nor those pilots establishes human usability, clinical validation, or
a novel attribution estimator.

## Reproducible engineering benchmarks

The [benchmark bundle](benchmarks/README.md) contains code, pinned dependency
versions, public Wine/Wine Quality dataset provenance, fixed holdout indices,
synthetic prompt samples, offline objective scoring, qualified aggregate
results, and a standard-library-only smoke test:

```bash
cd benchmarks
python3 smoke.py
python3 api_runner.py --plan sample_prompts.json  # dry run only; no keys or API
```

The reconstruction was separately verified against the original 30 contrastive
cases and 48 analyst-query prompts and gold answers on the pinned Linux setup.
The original model-response transcripts are not included and model outputs are
not guaranteed to repeat; exact numerical regeneration may depend on platform
and dependency versions. At the higher output cap, the direct-vs-ledger accuracy
gap largely disappeared; the ledger explicitly supplies computed facts. These
pilots are not evidence of a novel attribution estimator, human usability, or
clinical/financial effectiveness. No paid calls are made by the default smoke
or dry-run commands.

## Experimental model queries

Check the [research summaries](research/README.md) offline with the
standard library. The command verifies file digests and selected
counts. The linked experiments include the separate model replays.

```bash
python3 -I -S -B research/verify_results.py
```

The [optional CPU research directory](research/README.md) tests what a fitted
tree model predicts when one numerical input changes. It includes an independent
native oracle, compiled controls, reproducible public-data experiments and
[negative results](research/SKLEARN.md). The [binary XGBoost replay](research/XGBOOST.md)
checks numerical boundaries, missing values and end-to-end costs.
[Three external pilots](research/EXTERNAL.md) illustrate why an attribution,
a model response to an edit and the wording of a narrative need separate
checks. A [three-domain comparison](research/EVIDENCE.md) links this
question to the v2 adapter and checks every feature contribution against
an independent calculation. A [checked local report](research/CONTRAST.md)
replays one available edit or confirms that none qualifies, then shows how
attributions on unchanged inputs can move. [Printing the edit](research/DISPLAY.md)
can change the answer at a split. [Training-value constraints](research/SUPPORT.md)
can also change which edit is closest. The original four CLI commands
retain their existing dependencies.

## Useful next research directions

- Evaluate evidence-grounded LLM narratives against a deterministic baseline
  using factual fidelity, coverage, unsupported claim and abstention rates.
- Stress test log-odds versus probability, ties, negative and zero SHAP
  values, truncated explanations, and causal overstatement.
- Test transfer across independent public, appropriately licensed tabular
  datasets and local models, keeping cost and latency visible.

See [roadmap and related work](docs/ROADMAP.md).
SHAP values describe a trained model, not actual causation and not a medical,
financial or security decision by themselves.

## Cite the paper

```bibtex
@article{zeng2026enhancing,
  title = {Enhancing the Interpretability of SHAP Values Using Large Language Models},
  author = {Zeng, Xianlong and Zhu, Kewen},
  year = {2026},
  journal = {arXiv preprint arXiv:2409.00079v2},
  doi = {10.48550/arXiv.2409.00079},
  url = {https://arxiv.org/abs/2409.00079v2}
}
```

The paper is independently accessible from arXiv; this repository's new code
is MIT-licensed. No third-party model weights or historical datasets are included.
