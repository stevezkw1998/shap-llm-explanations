# Model queries behind an explanation

A contribution describes a prediction relative to an attribution baseline. A
different question is what the fitted model would output if just one numerical
input changed. These experiments check the latter directly, including cases
where no allowed edit can reach the requested score.

This directory contains new CPU experiments for the companion. The original
preprint, its authorship, the four standard-library commands and the explanation
schema are unchanged. None of the results measure the correctness of unrestricted
prose, human understanding, physical feasibility or causal effects.

## Check the published numbers without installing packages

From the repository root, run this command in a clean checkout.

```bash
python3 -I -S -B research/verify_results.py
```

It uses the standard library to check 13 summary files, seven plan
digests, external source revisions, selected counts and model identities
shared across studies. It takes no input data and makes no network calls.
The pinned bytes correspond to the repository's LF line endings. A
mismatch exits with an error. These checks catch inconsistent packaging
or arithmetic. They cannot authenticate a checkout or substitute for
refitting and rescoring the models. Use the individual replay commands
for that.

## Choose a replay

- [Test which edits have a training value](SUPPORT.md) across two model
  families. Check a sufficient condition for preserving feasibility,
  then [replay every stricter score threshold](THRESHOLDS.md) to
  see where shortcuts break.
- [Verify the printed coordinate](DISPLAY.md) against the actual model.
  Six significant digits lost the requested score on 513 of 845 answers.
  A shorter replay checks the mechanism without enumerating the full grid.
- [Check one explanation and its nearest edit](CONTRAST.md) with a local
  command. It recomputes the native answer and uses the existing v2 contrast
  to distinguish changed inputs from changed attributions.
- [From SHAP ranking to an observed edit](EVIDENCE.md) tests the existing
  v2 adapter against independent tree-path contributions. An inexpensive
  grid often finds an edit but can miss the nearest observed value.
- [Binary XGBoost](XGBOOST.md) checks strict split equality, learned missing
  directions and float32 accumulation on 288 held-out indices. It compares
  early stopping and bound-based searches and includes total setup costs.
  The general 30% warm speed criterion failed against the bounded control.
- [sklearn classifiers and regressors](SKLEARN.md) cover three ensemble
  families, short searches and the batch-size crossover for sensitivity grids.
- [External diagnostics](EXTERNAL.md) reconstruct published soccer
  attributions and test two selective query policies against public sources.
  The results separate the meaning of a claim from the model's response.
- [Prior methods](COMPARATORS.md) documents the objective and numerical
  differences with CF-Maps, FACET and OCEAN.

## Run the offline test suites

Inside `research/`, `make summary-test` checks the dependency-free
entry point and exercises deliberate inconsistencies. To test all local
model queries with generated fixtures, install the optional packages
on Linux x86-64 with Python 3.12, Make and a C++17 compiler. Run these
commands inside `research/`.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r xgb-requirements.txt
python3 -m pip install --no-deps ..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make core-test
```

The separate [external test suite](EXTERNAL.md) needs PyYAML and
CPU PyTorch. To include it, extend the same environment as follows.

```bash
python3 -m pip install -r fax-requirements.txt
python3 -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python3 -m pip check
make test-all
```

Neither target downloads data or makes model API calls. Run the
repository's original tests separately from the project root with
`python3 -B -m unittest discover -s tests -v`.

## Reproduce the sklearn experiments

From the project root on Linux x86-64 with Python 3.12, Make and a C++17
compiler, run the following commands. Only dependency installation and explicit
downloads require a network. The tests use small generated fixtures.

```bash
cd research
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make test
python3 -B sources.py --download
python3 -B sklearn_replay.py python
python3 -B sklearn_replay.py native
python3 -B regression.py
python3 -B check_replay.py
```

Use `sources.py` without the flag to check an existing cache. Each archive is
verified before parsing. No dataset or serialized estimator is tracked. Scripts
write local summaries and per-query ledgers to ignored `outputs/`. Checked-in
[results](results) contain aggregates, seeds, model/decision digests and
environment information. The final check recomputes counts and digests and
compares deterministic fields with those published. Results can drift across
software versions, architectures and compiler flags. Keep timing comparisons
on the same machine and avoid parallel benchmark runs.

Read the [protocol and results](SKLEARN.md), [prior-art review](COMPARATORS.md)
and [research log](LOG.md). For model inputs drawn from other distributions,
including engineered missingness, the support conditions must be reconsidered.

## Quick example with a fitted model

After `make`, from this directory, a trusted sklearn CPU classifier can be
queried as follows. It must stay unchanged after preparation.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn_native import Prepared, solve

model = RandomForestClassifier(n_estimators=1, bootstrap=False, random_state=1)
model.fit([[0], [1], [2], [3]], [0, 0, 1, 1])
x = np.array([0.0], dtype=np.float32)
value, edits, scores, rechecked = solve(
    Prepared(model), x, 0, 0.0, 3.0, 0.6, True, "compiled", None
)
assert value == float(np.nextafter(np.float32(1.5), np.float32(np.inf)))
assert model.predict_proba([[value]])[0, 1] >= 0.6
```

Here `True` requests an inclusive lower bound. `False` requests an inclusive
upper bound. `None` as the returned value means that no cell met this target.
The final argument is a precomputed cut vector used only by the global
controls. `edits` contains one nearest representative per reachable partition
cell, including cells with equal predictions. `scores` reports the corresponding
class-1 probabilities. Use only locally fitted models and freshly built
libraries. This is experimental code for controlled, trusted inputs.

## Source credit

The three source archives are from the UCI Machine Learning Repository
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- P. Cortez et al. (2009), [Wine Quality](https://doi.org/10.24432/C56S3T),
  [red wine table](https://archive.ics.uci.edu/dataset/186/wine+quality).
- I.-C. Yeh (2007), [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67),
  [dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).
- L. Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G),
  [dataset](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction).

We convert numerical predictors to float32, omit the energy timestamp,
construct binary labels for the classification study, and use the continuous
outcomes unchanged in the regression study. The energy task is contemporaneous.
No assumption of forecasting accuracy or independent time points is needed.
