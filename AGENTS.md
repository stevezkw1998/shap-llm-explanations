# Research companion contributor guide

- Read README.md and docs/ROADMAP.md first.
- Run `python3 -B -m unittest discover -s tests -v`. Smoke-test all four CLI commands, including arithmetic-only and incomplete replay exit statuses.
- Preserve controlled and negative results. Synthetic tests are not real model results.
- Keep paper authorship and DOI intact. Do not confuse newly developed code with original paper experiments.
- Never claim that SHAP is causal or that a typed-claim check verifies free-form prose.
- No private data, secrets, proprietary model weights, or unlicensed benchmark data.
- Do not introduce a dependency on paid APIs; document and pin optional dependencies and model revisions.
