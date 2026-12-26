# Optional interoperability replay: KIT SHAP4TSFMs
This optional small CPU example connects a trusted in-memory named forecast-horizon and coalition record to the companion's v2 typed local narrative. It does not modify the KIT model or estimate new attributions.

[SHAP4TSFMs](https://github.com/KIT-IAI/SHAP4TSFMs/tree/f63e2f2bd17542bf5bf8fb302fa4f7fc0fec07af), MIT source (copyright 2026 Karlsruhe Institute of Technology, Matthias Hertel and Alexandra Nikoltchovska), provides grouped SHAP for forecasts. The example executes the original pinned `powerset` and exact attribution accumulation statements, validates group values from a separate Möbius coefficient calculation, binds a native independently queried prediction and baseline, and constructs one v2 record per named forecast timestamp and output statistic. The bridge uses trusted in-memory native vectors; it never opens arbitrary pickle or copies ground truth/raw context data. It requires complete coalition vectors and caller-provided trusted metadata, including explicit feature groups, physical units, forecast timestamp, and as-of data. It does not authenticate caller fingerprints or establish external covariate availability.

## Reproducibility
See [installation and commands](../examples/kit_tsfm/RUN.md). Optional dependency files are isolated from the core package. The original MIT source and data must be obtained directly by the reproducer; no upstream data or third-party model weights are included. The original repo's ENTSO-E data terms are separate and republication permission is pending at the pinned source. This example never uses those data.

Actual public UCI [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) (Candanedo, 2017; [CC BY4.0](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)), aggregated to complete hourly energy sums. Small 72-hour history (48h and24h groups), one deterministic calendar group, six-hour horizon, four recorded naive-clock origins. Unlike full upstream experiments, no future weather or actual target covariates. Two measured forecast providers:
* Actual [Chronos-2 CPU](https://huggingface.co/amazon/chronos-2/tree/915ec4364a8c2ad819c5cbfaf17fb092943969b0) checkpoint (Apache2, exact hash), torch2.9.1+cpu, chronos-forecasting2.2.2, transformers4.57.3, chooses `predict_df["predictions"]` point forecast (not assumed 0.5 quantile). No local training; external pretraining cutoff unknown.
* Separate fitted chronological Ridge direct multi-horizon provider, not TSFM.

|Provider|Valid forecast steps|Max absolute native residual|Refused deliberate invalid origin records|
|---|---:|---:|---:|
|Chronos-2|24/24|5.684e-14 Wh per hour|56/56|
|Chronological Ridge|24/24|5.684e-14 Wh per hour|56/56|

Per provider: four origin records × six related forecast steps; 14 deliberate invalid families per origin. Simple named-total checking refuses 16/56, independent direct permutation and metadata baseline also refuses 56/56. These artificial corruptions are engineering controls, not an estimate of real-world error rates; no new algorithm or advantage versus a straightforward strongest verifier. No forecast performance, external adoption, clinical or causal claims, and this is not a reproduction of KIT authors' original experiments. Source attribution and exact public file hashes are in [the replay instructions](../examples/kit_tsfm/RUN.md).

[Full experiment report and aggregate receipts](../examples/kit_tsfm/receipts/REPORT.md).
