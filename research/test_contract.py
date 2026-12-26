"""Adversarial boundary tests for supported sklearn classifiers."""

import unittest

import numpy as np
from oracle import exact_choice, native_points
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn_native import Prepared, solve
from sklearn_slice import first_right, global_cuts, nearest


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.array([0.0, 1.0], dtype=np.float32)
        cls.m = RandomForestClassifier(
            n_estimators=1, bootstrap=False, random_state=1, max_features=None
        ).fit([[0, 1], [1, 1], [2, 1], [3, 1]], [0, 0, 1, 1])
        cls.pm = Prepared(cls.m)

    def test_equality_and_neighbor(self):
        lo, hi = np.float32(0), np.float32(3)
        g = global_cuts(self.m, 0)
        self.assertEqual(g.tolist(), [float(first_right(1.5))])
        for x, t, up in (
            (self.x, 1.0, True),
            (np.array([3, 1], dtype=np.float32), 0.0, False),
        ):
            vv, pp = native_points(self.m, x, 0, lo, hi)
            a = exact_choice(vv, pp, x[0], t, up)
            self.assertEqual(a, float(first_right(1.5)) if up else 1.5)
            for mode in ("global", "reachable", "sklearn_low", "compiled"):
                v, _, _, n = solve(self.pm, x, 0, lo, hi, t, up, mode, g)
                self.assertEqual(v, a)
                self.assertEqual(n, 1)

    def test_constant_or_singleton(self):
        for j in (0, 1):
            g = global_cuts(self.m, j)
            self.assertIsNone(
                solve(self.pm, self.x, j, 1.0, 1.0, 0.6, True, "compiled", g)[0]
            )
            self.assertEqual(
                solve(self.pm, self.x, j, 1.0, 1.0, 0.4, False, "compiled", g)[0], 1.0
            )

    def test_rounding_collision(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        self.assertEqual(nearest(np.array([0, tiny], np.float32), 1.0), float(tiny))
        self.assertEqual(nearest(np.array([-1.0, 1.0], np.float32), 0.0), -1.0)

    def test_invalid_inputs(self):
        for x in (
            self.x.astype(float),
            np.array([np.nan, 1.0], np.float32),
            np.ones(1, np.float32),
            self.x[None, :],
        ):
            with self.assertRaises(ValueError):
                self.pm.compile(x, 0)
        for j in (-1, 2, True, 0.1):
            with self.assertRaises(ValueError):
                self.pm.cuts(self.x, j)
        for vs in ([], [np.inf], [[0]]):
            with self.assertRaises(ValueError):
                self.pm.predict(self.x, 0, vs)
        for bounds in [(2, 1), (0.1, 1), (1, np.inf)]:
            with self.assertRaises(ValueError):
                solve(self.pm, self.x, 0, *bounds, 0.6, True, "compiled", None)

    def test_unsupported_models(self):
        for m in (
            DecisionTreeClassifier(),
            RandomForestClassifier(n_estimators=1).fit([[0], [1], [2]], [0, 1, 2]),
            GradientBoostingClassifier(loss="exponential", n_estimators=1).fit(
                [[0], [1]], [0, 1]
            ),
        ):
            with self.assertRaises(ValueError):
                Prepared(m)
