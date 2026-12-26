"""Small support fixtures, with no external inputs or predictive claims."""

import unittest
from itertools import combinations, product

import numpy as np
from oracle import exact_choice
from sklearn_slice import ticks
from support_data import distinct
from support_geometry import cells, certificate, compare, halves, probes, select_native
from support_replay import Study, fit, verify
from support_stats import FAMILIES, decisions


def vector(a):
    return np.asarray(a, np.float32)


class Geometry(unittest.TestCase):
    def test_duplicates_and_conflicts(self):
        self.assertEqual(
            distinct(vector([[1], [1], [2], [2], [3]]), [0, 0, 0, 1, 1]), ([0, 4], 1)
        )

    def test_clipping_and_missing_cells(self):
        a = vector([0, 4, 5])
        changes = vector([-1, 0, 1, 3, 6])
        np.testing.assert_array_equal(cells(a, changes), vector([0, 1, 3]))
        self.assertEqual(
            certificate(a, changes),
            dict(cells=3, empty_cells=1, covered=False, starts_observed=False),
        )
        self.assertEqual(halves(-2, a), [(0.0, 5.0), None, (0.0, 5.0)])
        self.assertEqual(halves(7, a), [(0.0, 5.0), (0.0, 5.0), None])
        self.assertTrue(certificate(a, vector([3, 5]))["covered"])
        self.assertFalse(certificate(a, vector([3, 5]))["starts_observed"])
        self.assertTrue(certificate(a, vector([4, 5]))["starts_observed"])
        with self.assertRaises(ValueError):
            certificate(vector([0, 0]), vector([]))

    def test_one_answer_can_miss_the_other_side(self):
        # A lower solution starts just below 4.0. The nearest supported
        # candidate on that side is zero, farther from 4 than the value 5.
        a = vector([0, 4, 5])
        below = float(np.nextafter(np.float32(4), np.float32(0)))
        q = probes(a, [below, below, 5.0])
        p = vector([1, 0, 1])
        self.assertEqual(select_native(q["adjacent"], a, p, 4.0, 0.6, True), 0.0)
        self.assertEqual(select_native(q["two_sides"], a, p, 4.0, 0.6, True), 5.0)
        self.assertEqual(exact_choice(a, p, 4.0, 0.6, True), 5.0)

    def test_uncovered_can_be_feasible_only_inside_a_gap(self):
        a = vector([0, 3])
        starts = vector([0, 1, 2])
        cert = certificate(a, starts)
        self.assertFalse(cert["covered"])
        v = vector([0, 1, 2, 3])
        p = vector([0, 1, 0, 0])
        self.assertEqual(exact_choice(v, p, 0.0, 0.6, True), 1.0)
        self.assertIsNone(select_native(a, v, p, 0.0, 0.6, True))
        with self.assertRaises(ValueError):
            compare(
                0.0,
                1.0,
                None,
                dict(covered=True, starts_observed=True),
                None,
                None,
                ticks(3.0),
            )

    def test_material_threshold(self):
        c = dict(covered=False, starts_observed=False)
        self.assertTrue(
            compare(0.0, 1.0, 2.0, c, 2.0, 2.0, ticks(100.0))["extra_one_percent"]
        )
        self.assertFalse(
            compare(0.0, 1.0, 2.0, c, 2.0, 2.0, ticks(101.0))["extra_one_percent"]
        )

    def test_enumerated_small_domains(self):
        # Exhaust small ordered domains independently of fitted models.
        v = vector(range(6))
        n = 0
        for m in range(5):
            for inner in combinations(range(1, 5), m):
                a = vector((0, *inner, 5))
                for k in range(4):
                    for subset in combinations(range(1, 6), k):
                        cuts = vector(subset)
                        cert = certificate(a, cuts)
                        if not cert["covered"]:
                            continue
                        for bits in product([0, 1], repeat=k + 1):
                            p = vector(bits)[np.searchsorted(cuts, v, side="right")]
                            for x in v[p == 0]:
                                choices = [
                                    select_native(vals, v, p, x, 0.6, True)
                                    for vals in [v, v[v <= x], v[v >= x]]
                                ]
                                side = select_native(
                                    probes(a, choices)["two_sides"], v, p, x, 0.6, True
                                )
                                ref = select_native(a, v, p, x, 0.6, True)
                                self.assertEqual(side, ref)
                                if (
                                    cert["starts_observed"]
                                    and choices[0] is not None
                                    and choices[0] > float(x)
                                ):
                                    self.assertEqual(choices[0], ref)
                                n += 1
        self.assertGreater(n, 1000)

    def test_small_native_fit(self):
        rng = np.random.default_rng(94104)
        train = rng.integers(-5, 6, (72, 3)).astype(np.float32)
        y = (train[:, 0] + train[:, 1] > 0).astype(np.int32)
        for family in FAMILIES:
            study = Study(family, fit(family, train, y), train)
            for x in (vector([-6, 0, 3]), vector([0, 0, -4]), vector([8, -2, -1])):
                t, up = (
                    (0.6, True) if study.native(x[None, :])[0] < 0.5 else (0.4, False)
                )
                for j in range(3):
                    verify(
                        study,
                        x,
                        j,
                        t,
                        up,
                        study.continuous(x, j, t, up),
                        study.constrained(x, j, t, up),
                    )

    def test_gates_require_both_families(self):
        def score(n):
            metric = {"n": n, "denominator": 100}
            return {
                "scores": {
                    "rows_with_answer": 20,
                    "material_cost": metric,
                    "formats": {
                        k: {"changed": metric, "invalid": metric}
                        for k in ("sig6", "sig9", "numpy32")
                    },
                    "controls": {
                        k: {"wrong_nearest": metric} for k in ("adjacent", "two_sides")
                    },
                }
            }

        d = {
            name: {"forest": score(10), "xgb": score(9)}
            for name in ("glass", "raisin", "vehicle")
        }
        self.assertFalse(decisions(d)["support_cost"]["passed"])
        self.assertTrue(decisions(d)["over_adjacent"]["passed"])
        d["glass"]["xgb"] = score(10)
        d["raisin"]["xgb"] = score(10)
        self.assertTrue(decisions(d)["support_cost"]["passed"])
        d["raisin"]["xgb"]["scores"]["rows_with_answer"] = 19
        self.assertFalse(decisions(d)["support_cost"]["passed"])
