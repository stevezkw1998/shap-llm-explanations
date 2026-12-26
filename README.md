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

The example is synthetic: a base output of -0.3 log-odds plus three
attributions (+0.7, -0.2, +0.3) yields 0.5 log-odds. The deterministic
narrative reports each direction, value and magnitude rank. The audit
returns `valid: true`, `coverage: 1.0`.

To test deliberately invalid machine-readable claims:

```bash
python3 shap_narrative.py audit examples/record.json examples/bad_claims.json
# expected exit 1; direction and scale mismatches, unknown feature and missing claims
```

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
values; explicitly choose the correct model output and class. The starter tool
does not compute SHAP values, run XGBoost, or infer a model's output scale.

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
The test fixture is invented, contains no patient, financial or other private
records, and is not a benchmark performance result. No LLM experiments,
user study, clinical validation, or novel method claim is made here.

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
