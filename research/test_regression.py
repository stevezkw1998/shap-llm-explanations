import unittest

import numpy as np
from regression import compile_forest, native, per_tree, query
from sklearn.ensemble import RandomForestRegressor


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(253)
        cls.X = rng.normal(size=(100, 4)).astype(np.float32)
        y = 3 * (cls.X[:, 0] > 0) + 2 * (cls.X[:, 1] > 0.5) + cls.X[:, 2]
        cls.m = RandomForestRegressor(
            n_estimators=9, max_depth=5, random_state=52, n_jobs=1
        ).fit(cls.X, y)

    def test_dense_grid(self):
        for x in self.X[:4]:
            for j in range(4):
                v = np.linspace(-3, 3, 401, dtype=np.float32)
                np.testing.assert_allclose(
                    query(compile_forest(self.m, x, j), v),
                    native(self.m, x, j, v),
                    rtol=0,
                    atol=1e-12,
                )

    def test_adjacent_threshold(self):
        for j in range(4):
            x = self.X[0]
            comp = compile_forest(self.m, x, j)
            b = comp[0].astype(np.float32)
            v = np.concatenate(
                [
                    b,
                    np.nextafter(b, np.float32(-np.inf)),
                    np.nextafter(b, np.float32(np.inf)),
                ]
            )
            np.testing.assert_allclose(
                query(comp, v), native(self.m, x, j, v), rtol=0, atol=1e-12
            )

    def test_original(self):
        for j in range(4):
            x = self.X[1]
            np.testing.assert_allclose(
                query(compile_forest(self.m, x, j), [x[j]]),
                self.m.predict(x.reshape(1, -1)),
                rtol=0,
                atol=1e-12,
            )

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            query(compile_forest(self.m, self.X[0], 0), [np.nan])

    def test_leaf_partition(self):
        for x in self.X[:3]:
            for j in range(4):
                for t in self.m.estimators_:
                    a = per_tree(t.tree_, x, j)
                    self.assertEqual(a[0][0], -np.inf)
                    self.assertEqual(a[-1][1], np.inf)
                    self.assertTrue(all(v[1] == w[0] for v, w in zip(a, a[1:])))


if __name__ == "__main__":
    unittest.main()
