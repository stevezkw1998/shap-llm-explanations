"""Offline controls built from invented fixtures. No source data is bundled."""

import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import external_fax as fax
import external_fifa as fifa
import external_replay as replay
import external_ttm as ttm
import numpy as np
import torch
from sources import checked_file


class Inputs(unittest.TestCase):
    def test_corrupt_cache_is_never_repaired_silently(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture"
            p.write_bytes(b"abc")
            expected = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(checked_file(p, "", 3, expected), b"abc")
            p.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                checked_file(p, "", 3, expected, download=True)
            self.assertEqual(p.read_bytes(), b"abd")

    def test_manifest_safety(self):
        spec = {
            "repo": "test/test",
            "revision": "a" * 40,
            "files": [["../oops.txt", 1, "a" * 64]],
        }
        with patch.dict(replay.MANIFEST, {"fixture": spec}):
            with self.assertRaises(ValueError):
                replay.materialize("fixture")

    def test_summary_contract(self):
        replay.compare({"v": [1, 2.0]}, {"v": [1, 2.0 + 1e-14]})
        for bad in (
            {"v": [2, 2.0]},
            {"v": [True, 2.0]},
            {"v": [1, 3.0]},
            {"v": [1]},
            {},
        ):
            with self.assertRaises(ValueError):
                replay.compare(bad, {"v": [1, 2.0]})


class FIFA(unittest.TestCase):
    def test_compact_rejects_unparsed_fragments(self):
        text = "Width (7) increases the predicted value."
        self.assertEqual(fifa.parse_compact(text, ["Width"])[0]["sign"], "+")
        for bad in (
            "",
            text + " Another claim.",
            text + " " + text,
            text.replace("Width", "Shape"),
        ):
            self.assertIsNone(fifa.parse_compact(bad, ["Width"]))

    def test_template_fields(self):
        sentence = (
            "For the instance 12345, the model predicted not to get a man of the match award: "
            "Width (7) is the second most important feature and has a negative influence on the prediction."
        )
        parsed = fifa.parse_template(sentence, "talktomodel", ["Width"])
        self.assertEqual((parsed["pred"], parsed["source_index"]), (0, 12345))
        self.assertEqual(
            parsed["claims"], [{"feature": "Width", "rank": 2, "sign": "-"}]
        )
        self.assertIsNone(
            fifa.parse_template(sentence + " More.", "talktomodel", ["Width"])
        )
        with self.assertRaises(ValueError):
            fifa.parse_template(sentence, "unseen", ["Width"])

    def test_class_orientation(self):
        self.assertEqual(fifa.pred("Not predicted to get a Man of the Match award"), 0)
        self.assertEqual(fifa.pred("Predicted to get a Man of the Match award"), 1)
        with self.assertRaises(ValueError):
            fifa.pred("Probably not")

    def test_explicit_span_is_not_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "judgments.tsv"
            header = "id\tfeature\tmetric\tclaim\tspan\n"
            line = "B01\tWidth\tsign\t+\tincreases\n"
            args = (
                [{"id": "B01", "text": "Width increases."}],
                {"B01": 0},
                ["Width"],
                [{"Width": -0.5}],
                [{"Width": 7}],
            )
            path.write_text(header + line)
            self.assertEqual(fifa.score_annotations(path, *args)["sign"]["matched"], 0)
            for bad in (
                line + line,
                line.replace("increases", "decreases"),
                line.replace("sign", "guess"),
                line.replace("+", "?"),
            ):
                path.write_text(header + bad)
                with self.assertRaises(ValueError):
                    fifa.score_annotations(path, *args)


class TTM(unittest.TestCase):
    def test_schema_delexicalization(self):
        self.assertEqual(ttm.delex("Loan amount over 912", "german"), "feat over num")
        self.assertEqual(ttm.delex("Glucose over 912", "diabetes"), "feat over num")
        self.assertNotEqual(ttm.delex("Glucose over 912", "german"), "feat over num")

    def test_order_and_context(self):
        self.assertEqual(
            ttm.route(
                "diabetes", "filter id 1042 and change age decrease 8 and predict [E]"
            ),
            ("filter:id and change:num and predict", [], False),
        )
        self.assertTrue(
            ttm.route("diabetes", "previousoperation and explain features [E]")[2]
        )
        self.assertTrue(
            ttm.route("german", "filter missingfield 42 and predict [E]")[1]
        )
        self.assertTrue(ttm.route("german", "change age wave 11 and label")[1])


class FAX(unittest.TestCase):
    def test_strict_archive_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reject.zip"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("../outside", "no")
            with self.assertRaises(AssertionError):
                fax.check_zip(p, 1000)

    def test_bad_observation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.npz"
            for x in (
                np.zeros((2, 103)),
                np.full((1, 104), np.nan),
                np.full((1, 104), 22),
            ):
                np.savez(p, obs=x)
                with self.assertRaises(AssertionError):
                    fax.load_episode(p)

    def test_independent_forward(self):
        torch.set_num_threads(1)
        seed = torch.Generator().manual_seed(9)
        x = np.zeros((3, 104), np.float32)
        x[1, :63] = np.arange(63) % 21
        x[2, 79] = 3
        w = {
            k: torch.randn(shape, generator=seed) * 0.05
            for k, shape in fax.expected_shapes().items()
        }
        args = (w, torch.zeros(1367), torch.ones(1367), x)
        np.testing.assert_allclose(
            fax.pred(*args), fax.np_forward(*args), atol=1e-5, rtol=0
        )

    def test_budgets_are_per_policy(self):
        rows = [
            {"policy": p, "episode": 1, "t": j, "changed": j == 1}
            for p in fax.policy_names
            for j in range(2)
        ]
        chosen = fax.select(rows, [0.0] * len(rows), 0.50)
        self.assertEqual(chosen, [0, 2, 4])
        self.assertEqual(fax.metric(rows, chosen)["wrong_actions"], 3)
        self.assertIsNone(fax.metric(rows, range(len(rows)))["error_unqueried"])


if __name__ == "__main__":
    unittest.main()
