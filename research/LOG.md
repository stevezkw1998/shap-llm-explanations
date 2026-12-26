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
