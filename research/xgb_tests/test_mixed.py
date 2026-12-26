"""Deterministic engineering fixtures. No real-data or timing claims."""

import unittest

import numpy as np
import xgboost as xgb
from xgb_model import MODES, Snapshot, global_cuts, official
from xgb_reference import dump_splits, verify


def make_model(seed, method, bias):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(192, 4)).astype(np.float32)
    y = ((z[:, 0] * z[:, 1] + z[:, 2]) > 0.4 * z[:, 3]).astype(np.float32)
    scale = np.array([1.0, 2.0**-52, 2.0**48, 0.125], np.float32)
    x = z * scale
    x[rng.random(x.shape) < 0.2] = np.nan
    cfg = dict(
        nthread=1,
        objective="binary:logistic",
        tree_method=method,
        device="cpu",
        seed=seed,
        max_depth=2 + seed % 4,
        eta=0.3,
        min_child_weight=0,
        subsample=0.85,
    )
    if bias is not None:
        cfg["base_score"] = bias
    m = xgb.train(cfg, xgb.DMatrix(x, label=y, nthread=1), num_boost_round=7 + seed % 5)
    return m, x, scale


class MixedScale(unittest.TestCase):
    def test_generated_model_matrix(self):
        # Float32 split neighbors and exact ties are also checked in test_xgb.
        tiny = np.nextafter(np.float32(0.0), np.float32(1.0))
        largest = np.finfo(np.float32).max
        count = 0
        empty = 0
        for method in ("hist", "exact"):
            for i, bias in enumerate(
                (None, 0.001, 0.03, 0.123456791, 0.5, 0.78, 0.975, 0.999)
            ):
                m, x, scale = make_model(1781 + i, method, bias)
                snapshot = Snapshot(m)
                splits = dump_splits(m)
                cached = global_cuts(m)
                for j in range(4):
                    np.testing.assert_array_equal(splits[j], cached[j])
                    for k, origin in enumerate(
                        (tiny, -tiny, largest if j % 2 else -largest)
                    ):
                        row = x[3 * j + k].copy()
                        row[j] = origin
                        row[(j + 1) % 4] = np.nan
                        span = float(scale[j]) * 2
                        lo, hi = -span, span
                        if k == 1:
                            lo, hi = -float(tiny), float(tiny)
                        point = row.copy()
                        point[j] = np.clip(float(row[j]), lo, hi)
                        center = float(m.inplace_predict(point[None, :])[0])
                        for up in (False, True):
                            t = (
                                center,
                                float(np.nextafter(center, float(up))),
                                0.6 if up else 0.4,
                            )[k]
                            with self.subTest(
                                method=method, bias=bias, j=j, k=k, up=up
                            ):
                                answers = {
                                    name: snapshot.solve(row, j, lo, hi, t, up, name)
                                    for name in MODES
                                }
                                answers["official"] = official(
                                    m, row, j, lo, hi, t, up, cached[j]
                                )
                                result = verify(
                                    m, snapshot, splits, row, j, lo, hi, t, up, answers
                                )
                                if k < 2:
                                    self.assertTrue(
                                        all(answers[name].rechecked for name in MODES)
                                    )
                                empty += result["selected"] is None
                                count += 1
        self.assertEqual(count, 384)
        self.assertTrue(0 < empty < count)
