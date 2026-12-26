import unittest

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn_native import Prepared, solve
from sklearn_slice import compile_model, global_cuts, native


class NativeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(56923)
        self.X = rng.normal(size=(150, 4)).astype(np.float32)
        y = (self.X[:, 0] + self.X[:, 1] * 0.4 > 0).astype(int)
        self.models = [
            C(n_estimators=8, max_depth=5, random_state=42).fit(self.X, y)
            for C in (
                RandomForestClassifier,
                ExtraTreesClassifier,
                GradientBoostingClassifier,
            )
        ]

    def test_tree_exactness(self):
        for m in self.models:
            p = Prepared(m)
            for x in self.X[:4]:
                for j in range(4):
                    v = np.linspace(-3, 3, 301, dtype=np.float32)
                    g = native(m, x, j, v)
                    np.testing.assert_allclose(
                        p.predict(x, j, v), g, rtol=0, atol=1e-10
                    )
                    cut, z = p.compile(x, j)
                    py_cut, py_z = compile_model(m, x, j)
                    self.assertTrue(np.array_equal(cut, py_cut))
                    np.testing.assert_allclose(z, py_z, rtol=0, atol=1e-10)
                    np.testing.assert_allclose(
                        z[np.searchsorted(cut, v, side="right")], g, rtol=0, atol=1e-10
                    )
                    e = np.concatenate((cut, np.nextafter(cut, np.float32(-np.inf))))
                    if len(e):
                        np.testing.assert_allclose(
                            z[np.searchsorted(cut, e, side="right")],
                            native(m, x, j, e),
                            rtol=0,
                            atol=1e-10,
                        )
                    else:
                        self.assertEqual(len(z), 1)

    def test_solver(self):
        for m in self.models:
            p = Prepared(m)
            for x in self.X[:4]:
                for j in range(4):
                    up = m.predict_proba(x[None, :])[0, 1] < 0.5
                    t = 0.6 if up else 0.4
                    g = global_cuts(m, j)
                    lo, hi = self.X[:, j].min(), self.X[:, j].max()
                    rr = [
                        solve(p, x, j, lo, hi, t, up, k, g)
                        for k in ["compiled", "global", "reachable", "sklearn_low"]
                    ]
                    self.assertEqual(len(set(r[0] for r in rr)), 1)
                    for a, vs, ps, n in rr:
                        np.testing.assert_allclose(
                            ps, native(m, x, j, vs), rtol=0, atol=1e-10
                        )


if __name__ == "__main__":
    unittest.main()
