"""Generated edge fixtures for numerical correctness. These are not benchmark cases."""

from __future__ import annotations

import copy
import unittest
from fractions import Fraction

import numpy as np
import xgboost as xgb
from xgb_model import MODES, Snapshot, checked_model, global_cuts, official, pack
from xgb_reference import dump_splits, verify


def fit(x, y, rounds=8, **kwargs):
    args = dict(
        nthread=1,
        tree_method="hist",
        device="cpu",
        objective="binary:logistic",
        seed=812,
        max_depth=4,
    )
    args.update(kwargs)
    return xgb.train(args, xgb.DMatrix(x, label=y, nthread=1), rounds)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(811)
        cls.x = rng.normal(size=(350, 4)).astype(np.float32)
        cls.y = (cls.x[:, 0] + 0.6 * cls.x[:, 1] + 0.3 * cls.x[:, 2] > 0.4).astype(int)
        cls.x[rng.random(cls.x.shape) < 0.15] = np.nan
        cls.model = fit(cls.x, cls.y, rounds=48)
        cls.snapshot = Snapshot(cls.model)
        cls.splits = dump_splits(cls.model)
        cls.g = global_cuts(cls.model)

    def check(self, x, j, lo, hi, t, up):
        answers = {k: self.snapshot.solve(x, j, lo, hi, t, up, k) for k in MODES}
        answers["official"] = official(self.model, x, j, lo, hi, t, up, self.g[j])
        verify(self.model, self.snapshot, self.splits, x, j, lo, hi, t, up, answers)
        return answers

    def test_dump_and_missing_directions(self):
        for a, b in zip(self.splits, self.g, strict=True):
            np.testing.assert_array_equal(a, b)
        trees = checked_model(self.model)[0]
        directions = {
            v
            for t in trees
            for v, j in zip(t["default_left"], t["left_children"])
            if j >= 0
        }
        self.assertEqual(directions, {0, 1})
        for i, x in enumerate(self.x[:6]):
            row = x.copy()
            for j in range(4):
                row[(j + 1) % 4] = np.nan
                row[j] = float(i) - 2.0
                self.check(row, j, -2.0, 2.0, 0.6, True)
                self.check(row, j, -2.0, 2.0, 0.4, False)

    def test_target_equal_or_one_binary64_step_away(self):
        x = np.zeros(4, np.float32)
        p = float(self.model.inplace_predict(x[None, :])[0])
        for up in (True, False):
            for t in (p, np.nextafter(p, 0.0), np.nextafter(p, 1.0)):
                results = self.check(x, 0, -1.0, 1.0, t, up)
                self.assertTrue(all(results[name].rechecked for name in MODES))
                self.assertEqual(
                    results["ordered"].value == 0.0, p >= t if up else p <= t
                )

    def test_singleton_and_outside(self):
        x = np.array([4.0, -6.0, 0.0, 1.0], np.float32)
        self.assertEqual(self.check(x, 0, -1.0, -1.0, 0.0, True)["ordered"].value, -1.0)
        self.assertEqual(self.check(x, 1, -1.0, 1.0, 1.0, False)["walk"].value, -1.0)
        self.assertIsNone(self.check(x, 0, 0.0, 0.0, 1.0, True)["ordered"].value)

    def test_first_right_is_split(self):
        x = np.array([[-2.0], [-1.0], [0.0], [1.0]] * 20, np.float32)
        model = fit(x, (x[:, 0] >= 0).astype(int), rounds=1, max_depth=1)
        snap = Snapshot(model)
        left = np.nextafter(np.float32(0), np.float32(-np.inf))
        np.testing.assert_array_equal(
            dump_splits(model)[0], np.array([0.0], np.float32)
        )
        for mode in MODES:
            self.assertEqual(
                snap.solve(x[2], 0, -2.0, 1.0, 0.5, False, mode).value, float(left)
            )
            self.assertEqual(snap.solve(x[0], 0, -2.0, 1.0, 0.5, True, mode).value, 0.0)
        self.assertLess(model.inplace_predict(np.array([[left]], np.float32))[0], 0.5)
        self.assertGreater(model.inplace_predict(x[2:3])[0], 0.5)

    def test_constant_model_and_intercepts(self):
        x = np.ones((100, 2), np.float32)
        y = np.tile([0, 0, 0, 1], 25)
        for b in (0.12, 0.5, 0.91):
            model = fit(x, y, base_score=b)
            snap = Snapshot(model)
            starts, margin, p = snap.profile(x[0], 1, -1.0, 1.0)
            self.assertEqual(len(starts), 1)
            np.testing.assert_array_equal(p, model.inplace_predict(x[:1]))
            np.testing.assert_array_equal(
                margin, model.inplace_predict(x[:1], predict_type="margin")
            )
            for mode in MODES:
                self.assertIsNone(
                    snap.solve(x[0], 0, -1.0, 1.0, 0.99, True, mode).value
                )

    def test_guard_contract(self):
        x = np.zeros(4, np.float32)
        for bad in (
            x.astype(float),
            x[None, :],
            x[::2],
            np.zeros(8, np.float32)[::2],
            x[:3],
            np.array([np.nan, 1, 2, 3], np.float32),
            np.array([0, 1, np.inf, 3], np.float32),
        ):
            with self.assertRaises(ValueError):
                self.snapshot.solve(bad, 0, -1, 1, 0.5, True)
        for j in (True, -1, 4, 1.2):
            with self.assertRaises(ValueError):
                self.snapshot.profile(x, j, -1, 1)
        for lo, hi, t, up in [
            (0, -1, 0.6, True),
            (0.1, 1, 0.6, True),
            (0, np.inf, 0.4, False),
            (0, 1, np.nan, True),
            (0, 1, 1.1, True),
            (0, 1, 0.4, 1),
        ]:
            with self.assertRaises(ValueError):
                self.snapshot.solve(x, 0, lo, hi, t, up)
        with self.assertRaises(ValueError):
            self.snapshot.solve(x, 0, 0, 1, 0.5, True, "typo")

    def test_lossless_scalars(self):
        x = np.zeros(4, np.float32)
        for v in (
            2**60 + 1,
            np.uint64(2**60 + 1),
            10**410,
            np.timedelta64(0, "D"),
            1.0e200,
        ):
            with self.subTest(value=v), self.assertRaises(ValueError):
                self.snapshot.profile(x, 0, 0, v)
            with self.subTest(value=v), self.assertRaises(ValueError):
                self.snapshot.solve(x, 0, v, 2**61, 0, True)
            with self.subTest(value=v), self.assertRaises(ValueError):
                official(self.model, x, 0, v, 2**61, 0, True, self.g[0])
        self.assertEqual(
            self.snapshot.solve(
                x, 0, np.uint64(2**60), 2**61, np.float32(0), True
            ).value,
            float(2**60),
        )
        for t in (Fraction(1, 3), Fraction(2**70 + 1, 2**70), np.bool_(True)):
            with self.subTest(target=t), self.assertRaises(ValueError):
                self.snapshot.solve(x, 0, 0, 1, t, True)

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > 52, "binary64 long double")
    def test_extended_target_next_to_native_score(self):
        x = np.ones((100, 1), np.float32)
        m = fit(x, np.tile([0, 1], 50), rounds=1)
        snap = Snapshot(m)
        self.assertEqual(float(m.inplace_predict(x[:1])[0]), 0.5)
        t = np.nextafter(np.longdouble(0.5), np.longdouble(1))
        self.assertGreater(t, 0.5)
        self.assertEqual(float(t), 0.5)
        for mode in MODES:
            with self.assertRaises(ValueError):
                snap.solve(x[0], 0, 0, 2, t, True, mode)
            self.assertEqual(
                snap.solve(x[0], 0, 0, 2, np.longdouble(0.5), True, mode).value, 1.0
            )
        with self.assertRaises(ValueError):
            official(m, x[0], 0, 0, 2, t, True, global_cuts(m)[0])

    def test_reject_model_variants(self):
        for args in (
            dict(booster="dart"),
            dict(num_parallel_tree=2),
            dict(objective="reg:squarederror"),
            dict(objective="multi:softprob", num_class=3),
        ):
            with self.assertRaises(ValueError):
                Snapshot(fit(self.x, self.y, **args))
        model = fit(self.x, self.y)
        model.set_attr(best_iteration="1")
        with self.assertRaises(ValueError):
            Snapshot(model)
        model = fit(self.x, self.y)
        model.feature_names = ["a", "b", "c", "d"]
        with self.assertRaises(ValueError):
            Snapshot(model)
        model = fit(self.x, self.y)
        model.feature_types = ["c", "float", "float", "float"]
        with self.assertRaises(ValueError):
            Snapshot(model)

    def test_reject_broken_topology(self):
        trees, w, _, _ = checked_model(self.model)
        for field, value in [
            ("split_type", 1),
            ("left_children", 0),
            ("right_children", 10**7),
            ("split_indices", w),
            ("default_left", -1),
            ("split_conditions", np.nan),
        ]:
            corrupt = copy.deepcopy(trees[:1])
            corrupt[0][field][0] = value
            with self.assertRaises(ValueError):
                pack(corrupt, w)

    def test_repeated_features_and_irregular_ranges(self):
        rng = np.random.default_rng(812)
        for _ in range(50):
            row = rng.normal(size=4).astype(np.float32)
            j = int(rng.integers(4))
            lo, hi = sorted(rng.normal(size=2).astype(np.float32))
            self.check(row, j, lo, hi, float(rng.uniform()), bool(rng.integers(2)))
