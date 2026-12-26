import unittest

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn_slice import (
    candidate,
    choose,
    compile_model,
    exact_baseline,
    first_right,
    global_cuts,
    native,
    reachable_cuts,
    segment_reps,
)


class ExactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(64)
        cls.X = rng.normal(size=(300, 3)).astype(np.float32)
        cls.y = ((cls.X[:, 0] + cls.X[:, 2] * 0.7) > 0).astype(int)
        cls.models = [
            c(n_estimators=12, max_depth=4, random_state=66).fit(cls.X, cls.y)
            for c in (
                RandomForestClassifier,
                ExtraTreesClassifier,
                GradientBoostingClassifier,
            )
        ]

    def test_float32_boundary(self):
        for t in [-0.3, 0.0, 0.5, 1.00000001, -1.00000001]:
            u = first_right(t)
            self.assertGreater(float(u), t)
            self.assertLessEqual(float(np.nextafter(u, np.float32(-np.inf))), t)

    def test_partition_same_boundary(self):
        v = segment_reps(
            np.array([-1.0, 1.0, 1.5], np.float32), 0.0, np.float32(-2), np.float32(2)
        )
        self.assertEqual(len(v), 4)
        self.assertEqual(v[1], 0)
        self.assertLess(v[0], -1)
        self.assertEqual(v[2], 1)

    def test_nearest_and_no_solution(self):
        v = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        p = np.array([0.8, 0.6, 0.2, 0.6, 0.7])
        self.assertEqual(choose(v, p, 0.0, 0.6, True), -1.0)
        self.assertIsNone(choose(v, p, 0.0, 1.0, True))

    def test_model_match_global_oracle(self):
        for m in self.models:
            for x in self.X[:5]:
                for j in range(3):
                    lo, hi = self.X[:, j].min(), self.X[:, j].max()
                    up = m.predict_proba(x[None, :])[0, 1] < 0.5
                    t = 0.6 if up else 0.4
                    a = candidate(m, x, j, lo, hi, t, up)
                    b = exact_baseline(m, x, j, global_cuts(m, j), lo, hi, t, up)
                    c = exact_baseline(m, x, j, reachable_cuts(m, x, j), lo, hi, t, up)
                    self.assertEqual(a[0], b[0])
                    self.assertEqual(a[0], c[0])
                    for vals, guess in ((a[1], a[2]), (b[1], b[2]), (c[1], c[2])):
                        np.testing.assert_allclose(
                            guess, native(m, x, j, vals), rtol=0, atol=1e-10
                        )

    def test_dense_grid(self):
        for m in self.models:
            x = self.X[0]
            v = np.linspace(-3, 3, 1000, dtype=np.float32)
            for j in range(3):
                cut, z = compile_model(m, x, j)
                np.testing.assert_allclose(
                    z[np.searchsorted(cut, v, side="right")],
                    native(m, x, j, v),
                    rtol=0,
                    atol=1e-10,
                )


if __name__ == "__main__":
    unittest.main()
