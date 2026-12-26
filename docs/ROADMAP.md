# Research roadmap (proposals, not findings)

The 2024 preprint makes SHAP explanations accessible via language models. A
research extension should address factual fidelity and reliable adoption,
not merely generate more persuasive text. The following is a starting plan.

## 1. Grounded, verifiable claims and risk–coverage

**Hypothesis:** Structured attribution claims plus a deterministic gate can
reduce incorrect feature names, signs, values, ranks and output-scale claims
without claiming unavailable causal knowledge.

Use exact ground-truth SHAP attributions and preregister an independent
corruption suite (flipped sign, incorrect unit, rank changes, invented
features, missing contribution, zero/ties, ambiguous baseline) and valid
controls. Compare deterministic narratives, direct prompting,
a model-based grader, and structured claims with deterministic rejection
and fallback. Report false acceptance, false rejection, coverage (including
indeterminate cases), macro rates and paired intervals, as well as latency
and inference cost. Score arbitrary free-text and typed claims separately;
do not hide parser failures. Confirm generalization on held-out model/data
families and independently authored perturbations.

Existing work already addresses verification and narrative grading:
[Explingo](https://arxiv.org/abs/2412.05145),
[a two-stage LLM meta-verification framework](https://arxiv.org/abs/2604.12543),
[SHAP narrative agents](https://arxiv.org/abs/2603.20003).
Any new claim needs a careful comparison and demonstrated gap.

## 2. Domain transfer rather than a single anecdote

Build rights-cleared tabular experiments with pinned public datasets and
model versions, using supervised estimators such as XGBoost and SHAP.
Train/test and any prompt tuning must be separated. Include domains such as
general tabular classification, finance and security where legal and data
permissions allow. Clinical applications require a separate limitations
statement, not a clinical recommendation; a human study needs appropriate
ethical review, consent and domain expertise.

Useful independent prior studies include
[ICU prompt framework](https://doi.org/10.1186/s12911-025-03239-6)
and [clinician-friendly versus SHAP explanations](https://doi.org/10.1038/s41746-025-01958-8).

## 3. Usability and efficient local deployment

Separate readability from factual correctness. Evaluate template-only versus
local LLM narratives on the same source records, and measure latency and
resource consumption on consumer hardware. Readability proxies are not
human comprehension; avoid claiming a usability effect without validated
outcomes. Revisit user studies or domain adaptation only if the fidelity
benchmark justifies them.

## Reproducibility conventions

Use fixed seeds, provenance, split definitions, model hashes, raw metrics,
failure accounting and clearly separated validation/test sets. Never
select only flattering cases. Publish software and evaluation schemas
under appropriate licenses; link to datasets rather than redistribute them
unless permission is explicit. The initial synthetic tests in this
repository are implementation checks, not research outcomes.

## Novelty gate and first experimental decision

Do not claim that deterministic verification or structured evidence is new.
[PONTE](https://arxiv.org/abs/2603.06485) already checks mandatory numerical
tags and offers refinement/refusal; [Reasoning Externalization](https://arxiv.org/abs/2609.38869)
binds finance narrative claims to structured evidence. The proposed next
testable differentiator is **semantic conformance across output spaces and
class axes**, including actual model output/additivity, tie handling, residuals,
class/feature identity, and the mismatch between verified sidecar claims and
unverified final prose. See [TreeExplainer's output-scale documentation](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html).

Pilot only (not yet executed): 24–40 held-out independent examples, six
semantic-error families, paired valid controls. Expand to 300 examples
from three independently licensed public tabular datasets only if the pilot
finds an evidence-backed gap. Use model output and SHAP provenance to establish
ground truth independent of the language-model grader. Report unsafe
acceptance, valid acceptance, actual accepted-error risk, coverage, paired
uncertainty, and latency. Provisional go criteria: >=90% valid acceptance,
<=2% unsafe acceptance with confidence intervals disclosed, no critical
class/scale/causal misses on >=60 untouched critical cases, and a material
advantage over strong existing baselines; else narrow or stop.

A second independent stress test would preserve verified structured claims
but mutate the final prose. Compare a free-form narrative with a conservative
renderer and report coverage and claim/prose disagreement. The present
starter verifies typed contributions only, supports scalar outputs and does
not validate arbitrary natural language or class identity.
