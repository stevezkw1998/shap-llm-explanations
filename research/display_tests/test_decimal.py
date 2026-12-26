"""Generated controls for the decimal study. No data download."""

import unittest
from decimal import Decimal, localcontext

import numpy as np
import xgboost as xgb
from display_reference import allowed, sweep
from display_replay import clean_indices
from display_values import (
    assess,
    first_at_least,
    nearest_decimal,
    parse,
    project,
    renderings,
    token,
)
from xgb_model import Snapshot


class DecimalValues(unittest.TestCase):
    def test_magnitude_and_sign(self):
        self.assertEqual(
            [token(i) for i in (-123, -1, 0, 100)], ["-1.23", "-0.01", "0.00", "1.00"]
        )
        for i in (-3276800, -13001, -1, 0, 1, 1909900, 3276800):
            v = parse(token(i))
            self.assertEqual(v, nearest_decimal(token(i)))
            self.assertEqual(first_at_least(v), i)
            self.assertEqual(first_at_least(v, strict=True), i + 1)
        for k in (True, 3276801, -3276801, 1.25):
            with self.assertRaises(ValueError):
                token(k)

    def test_binary64_double_round_is_detectable(self):
        with localcontext() as ctx:
            ctx.prec = 120
            mid = Decimal(1) + Decimal(2) ** -24
            above = mid + Decimal(2) ** -80
        self.assertEqual(parse(str(above)), 1.0)
        self.assertEqual(nearest_decimal(str(mid)), 1.0)
        self.assertEqual(
            nearest_decimal(str(above)),
            float(np.nextafter(np.float32(1), np.float32(2))),
        )

    def test_standard_format_round_trip(self):
        for v in [
            np.float32(-0.09999997),
            np.float32(19099),
            np.float32(1e-45),
            np.float32(0),
        ]:
            z = renderings(v)
            for fmt in ("sig9", "sig17", "numpy32"):
                self.assertEqual(parse(z[fmt]), float(v))
                self.assertEqual(nearest_decimal(z[fmt]), float(v))

    def test_empty_and_single_point(self):
        self.assertEqual(len(allowed(np.float32(0.001), np.float32(0.004))[1]), 0)
        start, a = allowed(np.float32(0.17), np.float32(0.17))
        self.assertEqual(start, 17)
        self.assertEqual(len(a), 1)
        with self.assertRaises(ValueError):
            allowed(-32768.0, 1.0)

    def test_excludes_prior_features_and_within_test_duplicates(self):
        x = np.array([[0.0, 1.0], [1.0, 2.0]], np.float32)
        y = np.array(
            [[-0.0, 1.0], [4.0, 1.0], [4.0, 1.0], [8.0, 1.0], [9.0, 1.0]], np.float32
        )
        np.testing.assert_equal(clean_indices(x, y, [3]), [1, 4])


class Islands:
    """Two qualifying score regions. The nearest contains no hundredth."""

    width = 1
    starts = np.array([-0.10, 0.001, 0.002, 0.054, 0.079], dtype=np.float32)
    probabilities = np.array([0.2, 0.7, 0.1, 0.75, 0.3], dtype=np.float32)

    def profile(self, *args):
        return self.starts, None, self.probabilities

    def inplace_predict(self, rows):
        return self.probabilities[
            np.searchsorted(self.starts, rows[:, 0], side="right") - 1
        ]


class Projection(unittest.TestCase):
    def test_two_probes_can_abstain_despite_an_answer(self):
        m = Islands()
        x = np.array([0.0], np.float32)
        lo, hi = np.float32(-0.1), np.float32(0.1)
        args = x, 0, lo, hi, 0.6, True
        continuous = float(np.float32(0.001))
        checks, adj = assess(m, *args, continuous)
        self.assertFalse(checks["fixed2"]["valid"])
        self.assertIsNone(adj)
        result = project(m, m, *args)
        self.assertEqual(result.index, 6)
        self.assertEqual(result, sweep(m, x, 0, allowed(lo, hi), 0.6, True, batch=3)[0])

    def test_global_tie_over_tiny_chunks(self):
        class Tie:
            def inplace_predict(self, rows):
                return (np.abs(rows[:, 0]) >= np.float32(0.02)).astype(np.float32)

        x = np.array([0.0], np.float32)
        chosen, count = sweep(Tie(), x, 0, allowed(-0.1, 0.1), 0.6, True, batch=1)
        self.assertEqual(chosen.index, -2)
        self.assertGreater(count, 0)

    def test_cpu_nearest_and_empty(self):
        train = np.linspace(-1, 1, 301, dtype=np.float32)[:, None]
        y = (np.logical_and(train[:, 0] > 0.123, train[:, 0] < 0.774)).astype(np.int32)
        m = xgb.train(
            {"nthread": 1, "max_depth": 3, "objective": "binary:logistic", "seed": 24},
            xgb.DMatrix(train, label=y, nthread=1),
            20,
        )
        s = Snapshot(m)
        for p, q in ((-0.5, 1.0), (-0.5, 0.01), (0.11, 0.13), (0.3, 0.5)):
            lo, hi = np.float32(p), np.float32(q)
            for v in (-0.234, 0.4, 2.0):
                x = np.array([v], np.float32)
                for target, up in ((0.6, True), (0.4, False)):
                    result = project(s, m, x, 0, lo, hi, target, up)
                    self.assertEqual(
                        result, sweep(m, x, 0, allowed(lo, hi), target, up, batch=11)[0]
                    )
