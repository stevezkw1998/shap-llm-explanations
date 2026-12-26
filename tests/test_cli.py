import json, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).parents[1]

class CLI(unittest.TestCase):
    def runcli(self,*args): return subprocess.run([sys.executable,'-B',str(ROOT/'shap_narrative.py'),*map(str,args)],cwd=ROOT,capture_output=True,text=True)
    def test_prior_explain_and_audit(self):
        ok=self.runcli('explain','examples/record.json');self.assertEqual(ok.returncode,0);self.assertTrue(json.loads(ok.stdout)['audit']['valid'])
        bad=self.runcli('audit','examples/record.json','examples/bad_claims.json');self.assertEqual(bad.returncode,1);self.assertFalse(json.loads(bad.stdout)['valid'])
    def test_new_success_paths(self):
        for cmd,example,status in [('contrast','examples/contrast_shared_reference.json','shared_reference_delta'),('drift','examples/drift_complete.json','exact_replay')]:
            r=self.runcli(cmd,example);self.assertEqual(r.returncode,0,r.stderr);obj=json.loads(r.stdout);self.assertEqual(obj['status'],status);self.assertIn('narrative',obj)
    def test_incomplete_and_arithmetic_only(self):
        for cmd,example,status in [('contrast','examples/contrast_changed_reference.json','arithmetic_only'),('drift','examples/drift_incomplete.json','incomplete_replay')]:
            r=self.runcli(cmd,example);self.assertEqual(r.returncode,1,r.stderr);self.assertEqual(json.loads(r.stdout)['status'],status)
    def test_duplicate_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'duplicate.json';p.write_text('{"schema_version": 1, "schema_version": 1}')
            for cmd in ('contrast','drift'):
                r=self.runcli(cmd,p);self.assertEqual(r.returncode,2);self.assertIn('duplicate JSON field',r.stderr)
    def test_drift_schema_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.json';doc=json.loads((ROOT/'examples/drift_complete.json').read_text());doc['new']['contract']['unit']='probability';p.write_text(json.dumps(doc)); r=self.runcli('drift',p);self.assertEqual(r.returncode,2);self.assertIn('incomparable',r.stderr)
