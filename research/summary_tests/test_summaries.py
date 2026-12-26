"""Only the standard library is needed to check public summary integrity."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import verify_results as audit


class SummaryChecks(unittest.TestCase):
    def test_standalone_without_site(self):
        p = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(audit.ROOT / "verify_results.py")],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("No training", p.stdout)
        self.assertIn("513/845", p.stdout)
        self.assertIn("430/4,352", p.stdout)

    def test_changed_or_extra_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            shutil.copytree(audit.ROOT / "results", dest / "results")
            changed = dest / "results" / "support.json"
            with changed.open("ab") as f:
                f.write(b" ")
            with self.assertRaisesRegex(ValueError, "support SHA-256"):
                audit.load(dest)
            (dest / "results" / "unexpected.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Summary file set"):
                audit.load(dest)

    def test_plan_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            shutil.copytree(audit.ROOT / "results", dest / "results")
            (dest / "XGB_PROTOCOL.md").write_bytes(b"Edited plan")
            with self.assertRaisesRegex(ValueError, "XGB_PROTOCOL"):
                audit.load(dest)

    def test_cross_study_checks(self):
        # Change values after byte verification so that the arithmetic
        # comparisons have to detect the inconsistencies themselves.
        r = audit.load()
        r["xgb"]["totals"]["queries"] -= 1
        with self.assertRaisesRegex(ValueError, "XGBoost queries"):
            audit.basic(r)
        r["display_boundaries"]["domains"]["rice"]["formats"]["sig6"]["failed"] += 1
        with self.assertRaisesRegex(ValueError, "rice sig6 errors"):
            audit.display(r)
        r["contrast_study"]["datasets"]["steel"]["source"]["model_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "steel fitted model"):
            audit.attribution(r)
        r["thresholds"]["domains"]["vehicle"]["forest"]["scores"][
            "fixed_supported"
        ] += 1
        with self.assertRaisesRegex(ValueError, "vehicle fixed supported"):
            audit.support(r)
        r["external_fax"]["aggregate"]["checks"]["numpy_argmax_agree"] -= 1
        with self.assertRaisesRegex(ValueError, "FAX actions"):
            audit.external(r)
