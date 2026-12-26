import copy
import json
import unittest
from pathlib import Path
from shap_narrative import audit, explain, load_record, make_claims

RECORD = json.loads((Path(__file__).parents[1] / "examples/record.json").read_text())


class NarrativeTests(unittest.TestCase):
    def test_example_is_auditable(self):
        result = explain(RECORD)
        self.assertTrue(result["audit"]["valid"])
        self.assertEqual(result["audit"]["coverage"], 1)
        self.assertIn("not causal", result["narrative"])

    def test_sign_value_rank_scale_and_hallucination(self):
        for key, val in [("direction", "decrease"), ("value", 0.1), ("rank", 2),
                         ("unit", "probability"), ("feature", "invented")]:
            with self.subTest(key=key):
                claims = make_claims(RECORD)
                claims[0][key] = val
                self.assertFalse(audit(RECORD, claims)["valid"])

    def test_missing_duplicate(self):
        claims = make_claims(RECORD)
        self.assertFalse(audit(RECORD, claims[:-1])["valid"])
        self.assertFalse(audit(RECORD, claims + [claims[0]])["valid"])

    def test_unsupported_causal(self):
        claims = make_claims(RECORD)
        claims[0]["kind"] = "causal"
        self.assertFalse(audit(RECORD, claims)["valid"])

    def test_additivity(self):
        rec = copy.deepcopy(RECORD)
        rec["prediction"] = 0.6
        with self.assertRaisesRegex(ValueError, "additivity"):
            load_record(rec)

    def test_duplicate_nonfinite(self):
        rec = copy.deepcopy(RECORD)
        rec["features"].append(rec["features"][0])
        with self.assertRaises(ValueError):
            load_record(rec)
        rec = copy.deepcopy(RECORD)
        rec["features"][0]["shap"] = float("nan")
        with self.assertRaises(ValueError):
            load_record(rec)

    def test_ties(self):
        rec = {"base": 0, "prediction": 0, "unit": "raw",
               "features": [{"name": "a", "shap": 1}, {"name": "b", "shap": -1}]}
        claims = make_claims(rec)
        self.assertEqual([c["rank"] for c in claims], [1,1])
        self.assertTrue(audit(rec, claims)["valid"])

    def test_invalid_probability(self):
        rec = {"base": 0, "prediction": 2, "unit": "probability",
               "features": [{"name": "a", "shap": 2}]}
        with self.assertRaises(ValueError):
            load_record(rec)


if __name__ == "__main__":
    unittest.main()
