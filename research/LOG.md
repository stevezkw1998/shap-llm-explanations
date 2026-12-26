# Research log

## 2026-12-26 · Tree queries and baseline selection

1. Reconstructed the earlier regression, Python classification and native
   classification runs from source. Recompilation and replay reproduced all
   deterministic per-query fields in the archived trials. The first regression
   script had shadowed the loader before any fit. The first native test asked
   sklearn to predict an empty batch on a constant slice. The fixes rename the
   local variable and explicitly check for one level in a constant slice.
2. Charging compilation against compiled per-tree kernels reversed the
   impression from a high-level API comparison on small regression grids.
   Python classification also failed. Retained both negative results.
3. The original native run saved 52.7–69.6% versus full reachable scans,
   with 14.8–54.7 ms of shared setup. An unchanged-source rerun gave
   48.7–69.1%. The [portable implementation](SKLEARN.md) adds input checks,
   an independent global-neighbor oracle and exact distance tie handling.
   An intermediate build checked inputs more often in the direct traversal.
   The reported implementation validates the context once per method.
   The final code matched all 576 archived native decisions and all 576
   archived Python decisions, including infeasible searches. Timings vary.
4. The [comparison review](COMPARATORS.md) found objective and precision
   mismatches with three public interfaces. The next meaningful test is
   strict-split binary XGBoost with a native oracle, default-direction
   missing-value paths, a nearest-first compiled control and startup costs.
   Keep solver speed separate from narrative fidelity.

## 2026-12-26 · XGBoost and early termination

- Froze [the protocol](XGB_PROTOCOL.md) before fitting the three new
  domains. With 288 base indices, the 2,304 nearest or empty answers and
  639,058 native check points agreed exactly. All nine numerical and
  rejection test groups passed. The [results](XGBOOST.md) include the
  prespecified failure against the strongest bounded direct traversal.
- In a separate clean Python 3.12 environment installed from the optional
  dependency pins, all six fitted-model hashes and all answer hashes
  matched. Observed-arm savings against Bounded were +7.2%, +1.3% and
  −9.1% in Banknote, Rice and HTRU2 order. The 100-query cost criterion
  against Official passed again. Setup and timing varied appreciably.
- Three Banknote test vectors had exact duplicates in the training data.
  Recounting the remaining queries left the speed decision unchanged.
  The main analysis keeps all prespecified rows. For future studies
  group repeated feature vectors before splitting.
- Prefer the simple bound for workloads dominated by empty answers.
  A profile still provides the full set of reachable scores for auditing
  questions about direction and range. Investigate which explanation
  claims can actually be checked on independent native evidence.

## 2026-12-26 · Three external diagnostics

- Replayed the prior [external pilots](EXTERNAL.md) from verified source
  files. Their published formats, semantic parsing targets and policy actions
  supply different kinds of evidence. No API calls or human grading were used.
- In a post-hoc extension, every numerical FIFA feature was tested against
  native scores. Of 149 in-range coordinates with a reported nonzero
  contribution, 59 had a flat score profile. Only nine distinct rounded
  explanation vectors occur in these 30 cases.
- The frozen TalkToModel implementation sorted tied margins by string ID.
  Rechecking stable source order changed zero routing decisions. The XAI
  subset failed both selective routing criteria.
- Replaced the previous manually reviewed FAX class import with an
  independent functional implementation. All 864 paired action decisions
  have the same digest as the original class. A zero denominator for errors
  among unchecked cases is now represented by JSON null.
- Neither pilot justifies a larger free-form routing study on its own.
  Next, test which score claims an actual attribution workflow can support
  on fresh domains. Preserve the distinction between a correct contribution
  and any interpretation about what an edit will achieve.

## 2026-12-26 · From attributions to observed edits

- Froze the [design](EVIDENCE_PROTOCOL.md) before fitting steel, bean
  and satellite tasks. Removed 68 redundant bean rows. No exact input
  vector crossed a training/test boundary. The three new fits supplied
  1,152 cases and 30,336 feature attributions through the companion.
  [All deterministic checks](EVIDENCE.md) passed on the first full run.
- The top absolute attribution missed 126/253, 9/120 and 18/35 feasible
  cases respectively. The last domain had too few feasible rows to
  qualify. The ranking discrepancy criterion failed. This does not imply
  an error in the underlying attributions.
- The grid found feasible edits on 407/408 rows that had one. It returned
  only 100 exact optima. On beans, most differences were small. All
  68,089,728 profile probes matched the predictor. Both complete searches
  matched 29,568 per-feature answers. The performance
  gate against compressed native evaluation failed.
- Test an additional consequence of a real edit with the original v2
  shared-reference contrast. When only one input changes, determine
  whether attribution changes on other features materially affect the
  arithmetic. Use unused holdouts and an additive stump control.

## 2026-12-26 · Additional rows and a local evidence report

- A fresh Python environment installed from a clean replay of the
  preceding patch reproduced all model, attribution and decision hashes
  on the original 1,152 rows. The [timing sensitivity](EVIDENCE.md)
  did not change the cost decision.
- Before examining another 96 rows per domain, froze the
  [contrast protocol](CONTRAST_PROTOCOL.md). The same depth-five
  models yielded 105 feasible cases among the 288 new rows. The
  [primary criterion](CONTRAST.md) failed. A secondary grid edit
  crosses the bean threshold and illustrates sensitivity to the
  choice of edit. Fixed terms never moved in the stump control.
- Implemented a checked report linking the actual v2 adapter and
  shared-reference contrast with exhaustive native replay. All 288
  reports matched the reference. The checker rejected 3,090 deliberate
  changes. These checks require deterministic wording and do not judge
  paraphrases. CLI tests on a real steel case confirmed display and
  JSON round-trip agreement and rejection of a different case, edited
  text and an out-of-range index.

## 2026-12-26 · Re-entering a displayed coordinate

- Locked the [display design](DISPLAY_PROTOCOL.md) before using
  another 192 distinct rows per domain on the observed XGBoost fits.
  The [continuous and fixed-place checks](DISPLAY.md) agreed with the
  independent native references for 3,648 searches, including 2,803
  continuous empty sets. The grid reference scored 480,680,256 edits.
- Six significant digits invalidated 513 of 845 solutions. The simple
  NumPy float32 string and nine and seventeen significant digits all
  round-tripped. Restricting the answer to hundredths restored 372 of
  375 ordinary two-decimal formatting failures. Three Rice queries
  had no feasible hundredth. A further three had a solution that
  the two-probe control missed. The advantage criterion failed.
- All 143 Banknote failures at six digits returned to an exact split.
  The [follow-up hypothesis](DISPLAY_BOUNDARY_PLAN.md) failed on both
  remaining domains, with only 40/200 and 0/170 exact returns. Printing
  below a successful split was common on HTRU2. The quick native-only
  replay reproduced all format counts and the failed follow-up decision.
  Separate CPU tasks overlapped this correctness run.

## 2026-12-26 · Guard against lossy query conversions

- The [precision checks](NUMERICS.md) reproduced an integer bound
  falling below the requested lower endpoint, an extended target
  relaxing to the model score and a masked input exposing its hidden
  value. Reject these inputs before any native comparison.
- The model and answer digests matched on replays of both the 576
  sklearn and 2,304 XGBoost native queries. A separate 384-query
  generated matrix passed on 16 small models. No new speed results
  were inferred from these checks.

## 2026-12-26 · Restricting the available inputs

- The [fixed design](SUPPORT_PROTOCOL.md) used three new domains,
  a forest and a histogram booster on each. Removed one duplicate
  glass entry. Checked all 4,352 model and coordinate queries, including
  1,022,336 training-value probes. The [results](SUPPORT.md) retained
  328 feasible edits, 203 changed nearest values and 69 increases
  of at least 1% of a feature span. Only glass supplied enough distinct
  feasible rows under both models. All cross-domain criteria failed.
- A sufficient condition based on cell occupancy held on all 34
  booster features and one forest feature. Both shortcuts found all
  328 supported optima at these fixed targets even where the condition
  was inconclusive. Next, test whether other attainable probability
  thresholds yield a counterexample on the same fitted models.

## 2026-12-26 · All attainable stricter targets

- The [second plan](THRESHOLD_PROTOCOL.md) was fixed after observing
  the zero shortcut failures at the original targets. Varying target
  scores on those same six fits gave 58,889 critical scores over
  4,352 coordinate queries. [985 query and score pairs](THRESHOLDS.md)
  had a lost solution or a shortcut error. A fresh native call and a
  rational-distance oracle verified every exception.
- The observed-start and coverage implications held. Across the
  forests, 29 continuous successes had no supported counterpart and
  592 two-sided choices missed the supported minimum. The two-sided
  control had no errors on the histogram boosters. Adjacent probes
  were suboptimal at 22 booster targets. These are counts on reused
  models and critical score levels, not independent cases or user risks.

## 2026-12-26 · Reproduction checks

- Added a [standard-library check](verify_results.py) of public
  summary bytes, selected arithmetic, plan digests and model reuse.
  Its tests alter plans, counts and identities after loading to
  distinguish byte checks from consistency checks. It never downloads
  or refits a model.
- Added `make core-test` and `make test-all`. The latter includes
  the external controls requiring CPU PyTorch. A separate Linux build
  with GCC address and undefined-behavior sanitizers, libstdc++ assertions
  and leak detection disabled passed 74 generated tests in the classifier,
  evidence, contrast, display and support suites. This check concerns
  the exercised paths only.
