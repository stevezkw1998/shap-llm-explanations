"""Independent controls on generated data. All real-source checks use the separate replay."""

import copy
import itertools
import math
import unittest
from fractions import Fraction

import numpy as np
import xgboost as xgb
from evidence_bridge import Companion, check_values
from evidence_data import CONFIG, grouped
from evidence_paths import path_values, tree_attribution
from evidence_stats import select
from observed_reference import direct_choice, reference
from observed_support import (
    Edit,
    NativeBatch,
    Profiles,
    Support,
    from_cells,
    occupied,
    winner,
)

from shap_local_v2 import load_v2_snapshot


class Game(unittest.TestCase):
    def test_empty(self):
        a = np.ones((3, 2), dtype=np.float32)
        b, c, end, n, r = tree_attribution({"leaf": -2.0}, a)
        self.assertEqual((b, n, r), (-2.0, 1, 0))
        self.assertFalse(c.any())
        np.testing.assert_equal(end, np.full(3, -2.0))

    def test_all_permutations(self):
        q = [0.2, 0.4, 0.6, 0.35]
        base, table = path_values(q)
        self.assertAlmostEqual(base, math.prod(q))
        # Marginals averaged over whole orders, independent of subset weights.
        for mask in range(16):
            acc = np.zeros(4)
            for order in itertools.permutations(range(4)):
                factors = q.copy()
                for j in order:
                    before = math.prod(factors)
                    factors[j] = float(bool(mask & (1 << j)))
                    acc[j] += math.prod(factors) - before
            np.testing.assert_allclose(table[mask], acc / 24, atol=1e-15, rtol=0)

    def test_repeated_split_is_one_player(self):
        tree = {
            "split": "f0",
            "split_condition": 1.0,
            "cover": 10.0,
            "yes": 1,
            "no": 2,
            "children": [
                {"nodeid": 1, "leaf": 3.0, "cover": 4.0},
                {
                    "nodeid": 2,
                    "split": "f0",
                    "split_condition": 2.0,
                    "cover": 6.0,
                    "yes": 3,
                    "no": 4,
                    "children": [
                        {"nodeid": 3, "leaf": -2.0, "cover": 1.0},
                        {"nodeid": 4, "leaf": 5.0, "cover": 5.0},
                    ],
                },
            ],
        }
        a = np.array([[0.0, 12.0], [1.0, 12.0], [2.0, 12.0]], np.float32)
        base, phi, end, count, repeated = tree_attribution(tree, a)
        self.assertAlmostEqual(base, 3.5)
        self.assertEqual((count, repeated), (3, 2))
        np.testing.assert_equal(end, [3.0, -2.0, 5.0])
        np.testing.assert_allclose(phi[:, 0], end - base)
        np.testing.assert_equal(phi[:, 1], [0.0, 0.0, 0.0])


class Discrete(unittest.TestCase):
    def test_duplicate_group_conflicts(self):
        x = np.array([[0.0], [3.0], [3.0], [-0.0], [1.0]], np.float32)
        y = np.array([1, 0, 1, 1, 0])
        kept, labels, report = grouped(x, y)
        np.testing.assert_equal(kept[:, 0], [0.0, 1.0])
        np.testing.assert_equal(labels, [1, 0])
        self.assertEqual((report["repeat_rows"], report["conflicting_groups"]), (2, 1))

    def test_unsupported_training_inputs(self):
        for x, j in (
            (np.ones((3, 2), np.float32), (1,)),
            (np.zeros((3, 2)), (1,)),
            (np.array([[1.0], [np.nan]], np.float32), (0,)),
            (np.arange(4, dtype=np.float32).reshape(2, 2), (1, 1)),
        ):
            with self.assertRaises(ValueError):
                Support(x, j)

    def test_unoccupied_winning_interval(self):
        x = np.array([0.0], np.float32)
        a = np.array([-10.0, 1.0, 10.0], np.float32)
        s = Support(a[:, None], (0,))
        first, last = occupied(a, np.array([-10.0, -5.0, 0.0, 1.0, 2.0], np.float32))
        possible = np.array([False, True, True, False, False])
        # Both feasible cells contain zero training values.
        self.assertIsNone(
            from_cells(s, x, 0, first, last, possible.astype(float), possible)
        )

    def test_nearest_with_ties_and_outside_bounds(self):
        a = np.array([-1.0, 1.0, 3.0], np.float32)
        s = Support(a[:, None], (0,))
        first, last = occupied(a, np.array([-1.0], np.float32))
        for v, expected in ((0.0, -1.0), (9.0, 3.0), (-5.0, -1.0), (1.125, 1.0)):
            e = from_cells(
                s,
                np.array([v], np.float32),
                0,
                first,
                last,
                np.array([0.8]),
                np.array([True]),
            )
            self.assertEqual(e.value, expected)
            self.assertEqual(e.distance, Fraction(abs(expected - v)) / 4)

    def test_exact_feature_priority(self):
        a = Edit(1, 2.0, 0.7, Fraction(1, 3))
        b = Edit(0, 1.0, 0.8, Fraction(1, 3))
        c = Edit(4, 1.0, 0.8, Fraction(1, 3) - Fraction(1, 2**200))
        self.assertEqual(winner({1: a, 0: b}), b)
        self.assertEqual(winner({0: b, 4: c}), c)
        self.assertIsNone(winner({0: None}))

    def test_direction_and_source_ties(self):
        self.assertEqual(
            select([-5.0, 5.0, 9.0], 0.1, [1, 2, 3], (0, 1)),
            {"abs_shap": 0, "opposing_shap": 0, "gain": 1},
        )
        self.assertEqual(
            select([-5.0, 5.0, 9.0], 0.8, [1, 2, 3], (0, 1))["opposing_shap"], 1
        )

    def test_binary64_threshold(self):
        a = np.array([-1.0, 1.0], np.float32)
        # float32(0.4) is just above the exact binary64 comparison level.
        self.assertIsNone(
            direct_choice(0, 0.0, a, np.array([0.4, 0.4], np.float32), 0.9, Fraction(2))
        )
        e = direct_choice(0, 0.0, a, np.array([0.6, 0.6], np.float32), 0.1, Fraction(2))
        self.assertEqual(e.value, -1.0)


class RealAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(56)
        cls.x = rng.normal(size=(400, 6)).astype("f")
        cls.test = rng.normal(size=(24, 6)).astype("f")
        y = cls.x[:, 0] ** 2 + cls.x[:, 1] * cls.x[:, 2] > 0.6
        cls.b = xgb.train(CONFIG, xgb.DMatrix(cls.x, label=y, nthread=1), 30)
        cls.c = Companion(cls.b, [f"c{i}" for i in range(6)], "outside")
        cls.values, cls.margin, cls.p = cls.c.predict(cls.test)
        cls.snap = cls.c.snapshot(cls.values[0], cls.margin[0], cls.test[0], "case0")

    def test_correct_ledger(self):
        phi, m, p, report = check_values(self.c, self.test, tuple(range(6)))
        self.assertLess(report["max_attribution_error"], 2e-5)
        self.assertGreater(report["repeated_feature_paths"], 0)
        np.testing.assert_equal(phi, self.values[:, :6])
        np.testing.assert_equal(m, self.margin)
        np.testing.assert_equal(p, self.p)

    def test_identity_tampering(self):
        for name, wrong in (
            ("reference_sha256", "f" * 64),
            ("row_id", "another"),
            ("model_sha256", "0" * 64),
            ("explainer", "another"),
            ("reference_semantics", "different"),
        ):
            edited = copy.deepcopy(self.snap)
            edited[name] = wrong
            load_v2_snapshot(edited)
            with self.assertRaises(ValueError):
                self.c.validate(
                    edited, self.values[0], self.margin[0], self.test[0], "case0"
                )

    def test_arithmetic_preserving_edits(self):
        for change in ("unit", "row", "swap", "policy"):
            edited = copy.deepcopy(self.snap)
            if change == "unit":
                edited["record"]["unit"] = "raw"
            elif change == "row":
                edited["observed_inputs"]["c1"] += 0.25
            elif change == "swap":
                items = edited["record"]["features"]
                self.assertNotEqual(items[0]["shap"], items[1]["shap"])
                items[0]["shap"], items[1]["shap"] = items[1]["shap"], items[0]["shap"]
            else:
                edited["native_additivity"]["relative_tolerance"] = 1e-6
            # All are internally self-consistent, but wrong for this fitted source.
            load_v2_snapshot(edited)
            with self.assertRaises(ValueError):
                self.c.validate(
                    edited, self.values[0], self.margin[0], self.test[0], "case0"
                )

    def test_profiles_and_grid(self):
        columns = tuple(range(6))
        support = Support(self.x, columns)
        f = Profiles(self.b, support)
        n = NativeBatch(self.b, support)
        g = NativeBatch(self.b, support, True)
        for row, p in zip(self.test, self.p, strict=True):
            truth, grid, _, count = reference(
                self.b, f.snapshot, self.x, columns, row, float(p)
            )
            self.assertEqual(count, 2400)
            self.assertEqual(truth, f.query(row, p))
            self.assertEqual(truth, n.query(row, p))
            self.assertEqual(grid, g.query(row, p))
