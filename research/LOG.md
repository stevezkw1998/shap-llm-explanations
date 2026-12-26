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
