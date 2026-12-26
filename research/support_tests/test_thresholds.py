"""Finite witness and threshold-reduction checks on generated fixtures."""

import unittest

import numpy as np
from oracle import exact_choice
from support_geometry import probes, select_native
from threshold_sweep import Ranking, flags, large_change


class Scores(unittest.TestCase):
    def test_distance_threshold_is_rational(self):
        self.assertTrue(large_change(0.0, 0.1))
        self.assertFalse(large_change(0.0, np.nextafter(0.1, 0.0)))
        self.assertFalse(large_change(0.5, 0.6))
        self.assertTrue(large_change(0.0, 1.0))

    def test_isolated_cell_failure(self):
        p = {0.0: 0.0, 1.0: 1.0, 2.0: 0.0, 3.0: 0.0, 4.0: 1.0}
        r = Ranking(list(p), [0.0, 3.0, 4.0], 0.0, p)
        result = r.answer(0.5, True)
        self.assertEqual(result, (1.0, 4.0, None, None))
        self.assertEqual(flags(result), (False, True, False, True, False))
        # Only a supported domain spanning the full tested range is admissible.
        p.pop(4.0)
        r = Ranking(list(p), [0.0, 3.0], 0.0, p)
        self.assertEqual(r.answer(1.0, True), (1.0, None, None, None))

    def test_score_levels_and_neighbors_against_oracle(self):
        rng = np.random.default_rng(94105)
        v = np.arange(-4, 5, dtype=np.float32)
        for _ in range(40):
            p = rng.choice([0.0, 0.1, 0.25, 0.5, 0.875, 1.0], size=len(v))
            a = np.unique(np.r_[v[0], rng.choice(v, 4), v[-1]]).astype(np.float32)
            x = float(rng.integers(-6, 7))
            ranking = Ranking(v, a, x, dict(zip(v.tolist(), p.tolist(), strict=True)))
            for up in (False, True):
                for level in np.unique(p):
                    for t in (
                        level,
                        np.nextafter(level, 0.0),
                        np.nextafter(level, 1.0),
                    ):
                        if x in v and (
                            (p[v == x][0] >= t) if up else (p[v == x][0] <= t)
                        ):
                            continue

                        def ref(s):
                            return select_native(s, v, p, x, t, up)

                        cont = exact_choice(v, p, x, t, up)
                        ctrls = probes(a, [cont, ref(v[v <= x]), ref(v[v >= x])])
                        expected = (
                            cont,
                            ref(a),
                            ref(ctrls["adjacent"]),
                            ref(ctrls["two_sides"]),
                        )
                        self.assertEqual(ranking.answer(t, up), expected)
                        same = p[p >= t] if up else p[p <= t]
                        if len(same):
                            tightest = same.min() if up else same.max()
                            self.assertEqual(ranking.answer(tightest, up), expected)
