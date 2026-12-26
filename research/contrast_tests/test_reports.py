"""Generated reports for validation of the full local CLI and readback."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xgboost as xgb
from contrast_replay import challenge, metrics, summarize
from evidence_card import MAX_BYTES, SCHEMA, Study, canonical, decode, main, match
from evidence_data import CONFIG, Data, digest

from shap_local_v2 import load_v2_snapshot


def fixture(columns=(0, 1, 2)):
    rng = np.random.default_rng(1702)
    train = rng.normal(size=(250, 3)).astype("f")
    y = (train[:, 0] > 0).astype(np.int32)
    test = np.array([[-2.0, 3.0, 1.0], [0.5, -1.0, 2.0]], np.float32)
    yt = np.array([0, 1], np.int32)
    data = Data(
        "trial",
        ("width", "length", "mass"),
        "positive",
        train,
        y,
        test,
        yt,
        columns,
        {"train_sha256": digest(train, y), "evaluation_sha256": digest(test, yt)},
    )
    b = xgb.train(
        {**CONFIG, "max_depth": 1},
        xgb.DMatrix(train, label=y, nthread=1),
        num_boost_round=25,
    )
    return Study(data, b)


class Reports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = fixture()
        cls.present = cls.study.candidate(0)
        cls.ref = cls.study.direct(0)[0]

    def test_query_round_trip(self):
        self.assertEqual(self.present["nearest"]["feature"], "width")
        self.assertEqual(self.present["question"]["relation"], "ge")
        self.assertEqual(self.present["contrast"]["status"], "shared_reference_delta")
        self.assertEqual(self.present["fixed_net_change"], 0.0)
        self.assertEqual(self.study.verify(0, self.present), self.present["text"])
        self.assertGreaterEqual(self.present["nearest"]["probability"], 0.6)
        self.assertLessEqual(self.study.candidate(1)["nearest"]["probability"], 0.4)

    def test_all_mutations(self):
        rejected = challenge(self.present, self.ref)
        self.assertIn("preserve_sum_swap", rejected)
        self.assertIn("edited_probability", rejected)
        self.assertIn("appended_prose", rejected)
        self.assertNotIn("invented_answer", rejected)

    def test_empty_answer(self):
        empty = fixture((1, 2))
        candidate = empty.candidate(0)
        self.assertIsNone(candidate["nearest"])
        self.assertIsNone(candidate["edited"])
        self.assertIsNone(candidate["contrast"])
        self.assertIn("invented_answer", challenge(candidate, empty.direct(0)[0]))
        self.assertIn("No single edit", empty.verify(0, candidate))

    def test_equal_sum_does_not_bind_features(self):
        altered = copy.deepcopy(self.ref)
        f = altered["original"]["record"]["features"]
        f[0]["shap"], f[1]["shap"] = f[1]["shap"], f[0]["shap"]
        load_v2_snapshot(altered["original"])
        with self.assertRaises(ValueError):
            self.study.verify(0, altered)

    def test_wrong_case_and_changed_model(self):
        with self.assertRaises(ValueError):
            self.study.verify(1, self.present)
        with self.assertRaises(ValueError):
            self.study.candidate(-1)
        other = fixture()
        other.model.set_attr(post_prepare="changed")
        with self.assertRaises(ValueError):
            other.verify(0, self.present)

    def test_json_round_trip(self):
        decoded = decode(json.dumps(self.present, indent=2).encode())
        match(decoded, self.ref)
        for altered in (
            {**decoded, "causal": 0},
            {**decoded, "extra": ""},
            {**decoded, "text": "unchecked"},
        ):
            with self.assertRaises(ValueError):
                match(altered, self.ref)

    def test_cli_success_and_rejection(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Study, "open", return_value=self.study),
        ):
            f = Path(root) / "local.json"
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["make", "steel", "0"]), 0)
            doc = json.loads(output.getvalue())
            f.write_text(canonical(doc))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["check", "steel", "0", str(f)]), 0)
            self.assertEqual(output.getvalue().strip(), self.ref["text"])
            doc["text"] += " More text."
            f.write_text(canonical(doc))
            with (
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main(["check", "steel", "0", str(f)]), 1)
            self.assertEqual(output.getvalue(), "")


class Decoder(unittest.TestCase):
    def test_invalid_json_data(self):
        for bad in ("NaN", "Infinity", "-Infinity", "1e9999", '{"x":0, "x":1}'):
            text = '{"schema":"' + SCHEMA + '","z":' + bad + "}"
            with self.assertRaises(ValueError):
                decode(text.encode())
        with self.assertRaises(ValueError):
            decode(b" " * (MAX_BYTES + 1))
        with self.assertRaises(ValueError):
            decode(b"[]")


class Effect(unittest.TestCase):
    def test_cancellation(self):
        phi = np.array([[0.0, 0.0, 0.0], [2.0, 0.75, -0.75]])
        margin = np.array([-1.0, 1.0])
        stumps = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        m = metrics(phi, margin, phi, margin, stumps, 0, 1, 0)
        self.assertEqual(m["net_ratio"], 0.0)
        self.assertTrue(m["both_signs"])
        self.assertAlmostEqual(m["fixed_abs_share"], 1.5 / 3.5)
        self.assertFalse(m["material"])
        self.assertEqual(summarize([m])["fixed_opposite_signs"], 1)
        self.assertEqual(summarize([]), {"feasible": 0})

    def test_stump_rejection_and_inclusive_threshold(self):
        phi = np.array([[0.0, 0.0], [0.9, 0.1]])
        margin = np.array([0.0, 1.0])
        self.assertTrue(
            metrics(phi, margin, phi, margin, np.zeros_like(phi), 0, 1, 0)["material"]
        )
        with self.assertRaises(ValueError):
            metrics(phi, margin, phi, margin, phi, 0, 1, 0)
