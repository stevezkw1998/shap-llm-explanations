# Input precision at the native query boundary

These are software tests for the optional [sklearn](SKLEARN.md)
and [XGBoost](XGBOOST.md) classifiers. The experiments use binary32
coordinate bounds and binary64 targets. The entry points now reject
queries that would change when converted to those formats.

## What went wrong

Three fixtures exposed problems before the input checks were tightened.

1. With a lower bound of `2**60 + 1` and an upper bound of `2**61`,
   both solvers could return `2**60`. Each side of the previous check
   went through binary64 first, losing the same low bit. The returned
   coordinate was below the requested interval.
2. A constant model gave exactly 0.5. On a platform with an extended
   NumPy long double, the next representable target above 0.5 became
   0.5 at the binary64 boundary. All four XGBoost kernels and the
   reference wrapper accepted that relaxed lower bound. Even a fresh
   native recheck with the relaxed threshold gives the wrong answer to
   the original question.
3. A masked sklearn input could pass a finite-array check and still
   expose the hidden numeric value to the C++ pointer. The entry
   point now requires an ordinary finite float32 array. It rejects
   masked edit arrays too. The separate XGBoost interface still
   supports explicit NaNs on fixed coordinates.

[The scalar checks](numeric_contract.py) compare integers as Python
integers against the converted number. Extended floating inputs must
have the same exact ratio as the binary64 conversion. Bounds must
additionally survive conversion to finite binary32 and remain in order.
The intended probability is the exact value of the supplied binary64
number, including for Python literals such as `0.6`. Booleans, time
deltas, strings and rational objects are outside the scalar contract.
This cannot recover precision already lost by a caller. Raw internal
helpers are not validation entry points.

## Verification

With the [pinned CPU dependencies](XGBOOST.md), run the following
commands inside `research/`.

```bash
make test xgb-test
python3 -B -m unittest discover -s xgb_tests -p 'test_mixed.py' -v
```

The second command isolates a generated 16-model matrix of 384
queries. It covers histogram and exact tree construction, seven
explicit intercept probabilities plus an estimated intercept, very
different coordinate scales, NaNs on fixed inputs, subnormals, the
largest finite input magnitude, and equality and adjacent binary64
targets. Each of the four compiled searches and the official batch
control matched independent split-neighbor selection, including the
official margins and probabilities of the tested profiles. These
fixtures are engineering checks, outside all real-data counts.

A fresh fit after the change gave the same model and answer digests
on the 576 sklearn and 2,304 XGBoost native queries. The original
experiments already used representable bounds and binary64 targets.
Their recorded timings predate this stricter validation. The repeat
was a correctness check during other CPU work, so its timings are
excluded. No claim covers unsafe deserialization, untrusted native
libraries or a changed floating-point environment.
