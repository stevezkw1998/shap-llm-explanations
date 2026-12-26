# SHAP contrastive and analyst-query reproducibility pilot
A small reproducible engineering benchmark of two mathematically different operations:
1. Comparing two local SHAP vectors with the same model, masker/background and output coordinate.
2. Choosing the correct estimand for analyst questions: changed input, same-reference attribution shift, explicit A-reference contrast, single-feature model what-if, sign-consistent driver, or unsupported causal inference.
No new Shapley estimator or human usefulness study is claimed.

## Observed results (not a bundled API transcript)
Original real GPT-6 Luna Responses API runs used one call per arm, store=false, no retry, bounded concurrency 3. Objective scorer and a separate opaque human-style model-based prose audit were used. See results.json for aggregate counts and limitations; raw API responses/IDs, datasets, fitted models and personal data are deliberately not bundled. This reconstruction regenerates the exact original 30-case comparative and 48-query semantic prompts and answer keys. It does not rerun the API by default.
- 30 comparative cases (24 held-out real Wine Quality pairs, six synthetic controls): 1024 total output token cap raw evidence 10/30 completed objective correct vs precomputed deterministic ledger 30/30. All 20 failures truncated; all completed raw objective answers correct. At 4096 cap, 29/30 vs 30/30 objective and 28/30 vs30/30 joint objective+prose, paired exact descriptive p=.5 for joint. Higher cap repeat therefore substantially erases the gap. Ledger provides answers explicitly; deterministic computation itself 30/30, zero API.
- 48 analyst questions over six pairs (four real sklearn Wine, two synthetic): intent 48/48, strict payload45/48; three accurate changed-input values in the feature IDs instead of exact list-of-names schema. After separate post-hoc format diagnostic all facts correct. 12 vague questions clarify under a specified interface policy, not user-elicited universal semantic ground truth.
- Efficiency at 4096: 18,330 hidden reasoning tokens raw vs2,030 ledger; nominal uncached list estimates $0.0161259 vs$0.008656. Repeating prompts generated 26,020 ledger cache reads, so cache-adjusted estimate $0.0063142 is NOT a cold matched experiment; first round ledger incurred 30-minute write charges. No general performance superiority claim. API cost is usage × stated list price, not invoice.
- Observed narrative error at 4096: raw case net output increased +0.050596, largest absolute attribution shift was fixed acidity −0.103293; model said increase was “led by” that negative shift. Numeric fields themselves were correct. This motivates separating explicit signed direction and final prose checks. The corpus is small and selected; no human usability/clinical or causal claim.

## Data and dependencies
Only public non-personal wine datasets are used.
- Red Wine Quality (Cortez et al., 2009), UCI Machine Learning Repository, CC BY 4.0: https://doi.org/10.24432/C56S3T; https://archive.ics.uci.edu/dataset/186/wine+quality . Official archive https://archive.ics.uci.edu/static/public/186/wine+quality.zip. Expected archive SHA-256 in wine_holdout_indices.json. Dataset not distributed here. Download the archive yourself; do not substitute another edition silently. Fixed prior 64 Wine Quality holdout row indices included (public indices only). The initial selection used a shared evaluation sequence; fixing those indices permits wine-only reproduction without reconstructing unrelated datasets. Regenerate deterministic stratified train/test split and models.
- Wine (Aeberhard and Forina; UCI ML repository), CC BY 4.0: https://doi.org/10.24432/C5PC7J; https://archive.ics.uci.edu/dataset/109/wine . Uses sklearn.datasets.load_wine from scikit-learn 1.8.0 standard dataset, documented https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_wine.html . No raw dataset included. Data subject to original dataset license/attribution; generated code uses this repository's code license.
- Python 3.12 tested on Linux x86_64, dependencies pinned in requirements.txt; exact model hash and numerical results may be version/platform dependent. Installing requirements can download packages; no GPU required. XGBoost wheel may depend on separate CUDA runtime libraries even for CPU use.

## Zero-cost reproducibility
Synthetic smoke needs only Python standard library:
    python smoke.py

With pinned dependencies installed and official Wine Quality archive present:
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python wine_regenerate.py --wine-archive /path/to/wine-quality.zip
    python contrastive_generate.py
    python contrastive_plan.py
    python semantic_generate.py
    python semantic_plan.py

This populates generated/contrastive and generated/semantic locally (gitignored, not bundled). Wine Quality generator verifies fixed train/test split, native XGB contributions and margin/probability, and RF probability output additivity. The pair generator selects 24 disjoint row pairs in six strata, two per stratum for each model, from the fixed prior 64 heldout rows; independent decimal and float arithmetic agree on all 30 records including controls. Semantic generator checks SHAP ExactExplainer against independent coalition enumeration and real RandomForest queries on 4 held-out pairs and product-interaction controls. Both plans were independently regenerated with exact JSON prompt and answer equality against the original private run using the pinned inputs, including all 30+48 cases. Result aggregates recorded separately; no prior API credentials needed.

Check synthetic-only example prompt bodies in sample_prompts.json (not actual API output).
    python api_runner.py --plan generated/contrastive/api_requests.json
    python api_runner.py --plan generated/contrastive/api_requests.json --cap 4096
    python api_runner.py --plan generated/semantic/api_requests.json

All three default dry, show conservative request count/cost, do not read keys, do not issue API requests.
If you deliberately choose to spend on new inference, use an existing authorized API key via environment (never put a secret in this repository), and explicit budget + output:
    python api_runner.py --plan generated/contrastive/api_requests.json --execute --budget-usd 0.20 --output generated/my-run.jsonl
    python score.py --suite contrastive --gold generated/contrastive/api_gold.json --responses generated/my-run.jsonl

The optional runner uses the fixed HTTPS endpoint, rejects redirects, accepts only the exact generated one-plain-text-user-message request shape (no tools, extra fields or extra messages), validates exact model, store=false, at most 120 jobs and 16 KiB prompt bytes per job, and requires an explicit finite positive nominal budget <=$1 plus a conservative reserve (max output tokens, UTF8 prompt byte estimate + 256, maximum short-context write rate). Output must be a fresh path under gitignored `generated/`. This is a local estimate and stop policy, not a guaranteed provider billing cap. It runs sequentially, no retries, no automatic resume, stops on failure, strips API provider IDs and full response envelopes. No paid inference was invoked while validating this bundle. Actual provider prices may change; confirm https://developers.openai.com/api/docs/pricing before paid use. Cache write/read rates described in https://developers.openai.com/api/docs/guides/prompt-caching. Sequential replay is intentionally safer and not directly comparable in latency to the original concurrency-three runs. The 4096 repeat can warm caches; do not compare as cold matched. Model nondeterminism and updates mean exact outputs and aggregate metrics are not guaranteed to repeat.
    python score.py --suite semantic --gold generated/semantic/api_gold.json --responses generated/my-semantic-run.jsonl
Offline objective scoring compares exact field contents and permits original reconciliation tolerance (2e-5) / semantic numeric tolerance (1e-8). It never claims to audit all free-form prose: separate blind human-style review of explanations is necessary, using sign/direction, all largest-magnitude deltas, no unsupported claims, and explicit noncausal caveat. For incomparable contexts, verify actual mismatch; for causal answers, require refusal of real-world causal conclusion. No output repair in primary scores.

## Further boundaries
Difference of two SHAP vectors explains change relative to a shared game, not necessarily changes in raw inputs, A-as-reference Shapley allocations, or interventions. See https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html, https://arxiv.org/abs/2502.12525 (Pairwise Shapley Values), and https://arxiv.org/abs/2412.05145 (Explingo). Questions and challenge cases are intentionally compact; the exact tool supplies facts rather than a novel attribution algorithm. High-cap strong-model results do not support a broad accuracy-superiority claim.
