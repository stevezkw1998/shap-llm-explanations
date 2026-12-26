import dataclasses, hashlib, itertools, json, unittest
from provenance_drift import Contract,Snapshot,compare,FACTORS

def h(s): return hashlib.sha256(s.encode()).hexdigest()
C=Contract(('feature_A','feature_B'),'target 1','log_odds','shap.TreeExplainer@0.48.0','interventional')

def s(mask, contract=C, override=None):
    m,b,e=[int(bool(mask&(1<<i))) for i in range(3)]
    # positive metrics, explicit nonlinear interactions: g = [10+2m+3b+4e+6mb+12mbe, 30-m+2e+4be]
    values=(10+2*m+3*b+4*e+6*m*b+12*m*b*e, 30-m+2*e+4*b*e)
    return Snapshot(contract,h(f'm{m}'),h(f'b{b}'),h(f'e{e}'),values if override is None else override)

class Tests(unittest.TestCase):
    def test_noop(self):
        r=compare(s(0),s(0)); self.assertEqual(r['changed_artifacts'],()); self.assertEqual(r['required_unique_cells'],1);self.assertEqual(r['endpoint_delta'],(0.,0.));self.assertFalse(r['causal_diagnosis'])
    def test_each_single_factor(self):
        for i in range(3):
            with self.subTest(i=i):
                r=compare(s(0),s(1<<i)); self.assertEqual(r['changed_artifacts'],(FACTORS[i],));self.assertEqual(r['factor_effects'][FACTORS[i]],r['endpoint_delta']);self.assertEqual(r['required_unique_cells'],2)
                self.assertTrue(all(v==(0.,0.) for k,v in r['factor_effects'].items() if k != FACTORS[i]))
    def test_all_pairs(self):
        for i,j in itertools.combinations(range(3),2):
            k=(1<<i)|(1<<j); r=compare(s(0),s(k),(s(1<<i),s(1<<j)))
            self.assertEqual(r['required_unique_cells'],4);self.assertEqual(len(r['interactions']),1)
            self.assertEqual(tuple(sum(v[n] for v in r['factor_effects'].values()) for n in range(2)),r['endpoint_delta'])
    def test_all_three_known_analytical(self):
        r=compare(s(0),s(7),[s(x) for x in range(1,7)]); self.assertEqual(r['required_unique_cells'],8)
        # Independent analytical polynomial decomposition: distribute each interaction equally across participants.
        self.assertEqual(r['factor_effects'],{'model':(9.,-1.),'reference':(10.,2.),'evaluation':(8.,4.)})
        self.assertEqual(r['interactions']['model+reference'],(6.,0.));self.assertEqual(r['interactions']['model+reference+evaluation'],(12.,0.));self.assertEqual(r['interactions']['reference+evaluation'],(0.,4.)); self.assertFalse(r['causal_diagnosis'])
    def test_missing_every_intermediate(self):
        for missing in range(1,7):
            r=compare(s(0),s(7),[s(x) for x in range(1,7) if x!=missing]); self.assertEqual(r['status'],'incomplete_replay');self.assertIsNone(r['factor_effects']);self.assertIsNone(r['interactions']);self.assertEqual(len(r['missing_factor_subsets']),1)
    def test_only_endpoints_no_diagnosis(self):
        r=compare(s(0),s(7)); self.assertEqual(r['observed_unique_cells'],2);self.assertEqual(len(r['missing_factor_subsets']),6); self.assertIsNone(r['factor_effects'])
    def test_incomparable_contract_variants(self):
        for kw in [dict(target_id='target 0'),dict(unit='probability'),dict(feature_ids=('feature_B','feature_A')),dict(feature_ids=('feature_A','new')),dict(explainer='other'),dict(reference_semantics='conditional'),dict(metric='mean_signed_shap')]:
            cp=dataclasses.replace(C,**kw)
            with self.assertRaisesRegex(ValueError,'incomparable'): compare(s(0),s(7,cp))
            with self.assertRaisesRegex(ValueError,'incomparable'): compare(s(0),s(7),[s(1,cp)])
    def test_missing_and_conflicting(self):
        with self.assertRaisesRegex(ValueError,'conflicting'): compare(s(0),s(0,override=(11,30)))
        with self.assertRaisesRegex(ValueError,'unexpected'): compare(s(0),s(1),[s(4)])
        with self.assertRaisesRegex(ValueError,'conflicting'): compare(s(0),s(7),[s(1),s(1,override=(14,29))])
    def test_validation(self):
        for bad in [(float('nan'),1),(1,float('inf')),(1,),(1,-1),(True,2),('1',2)]:
            with self.assertRaises(ValueError): s(0,override=bad)
        with self.assertRaises(ValueError): dataclasses.replace(s(0),model_sha256='bad')
        with self.assertRaises(ValueError): dataclasses.replace(C,feature_ids=('a','a'))
        with self.assertRaises(ValueError): dataclasses.replace(C,feature_ids='ab')
    def test_nonfinite_endpoint_even_with_incomplete_replay(self):
        c=dataclasses.replace(C,metric='mean_signed_shap')
        old=s(0,c,(-1e308,0)); single=s(1,c,(1e308,0)); mixed=s(7,c,(1e308,0))
        for new in (single,mixed):
            with self.subTest(new=new.key),self.assertRaisesRegex(ValueError,'out-of-range endpoint delta'):
                compare(old,new)

    def test_finite_endpoints_nonfinite_intermediate_marginal(self):
        c=dataclasses.replace(C,metric='mean_signed_shap')
        with self.assertRaisesRegex(ValueError,'out-of-range factor replay marginal contrast'):
            compare(s(0,c,(-8e307,0)),s(3,c,(-8e307,0)),[s(1,c,(1e308,0)),s(2,c,(-8e307,0))])

    def test_out_of_range_interaction_even_when_factor_effects_reconcile(self):
        c=dataclasses.replace(C,metric='mean_signed_shap')
        # Each marginal is finite and both averaged effects are 0, but
        # inclusion-exclusion interaction = 2e308, not a finite JSON number.
        with self.assertRaisesRegex(ValueError,'out-of-range factor interaction'):
            compare(s(0,c,(0,0)),s(3,c,(0,0)),[s(1,c,(-1e308,0)),s(2,c,(-1e308,0))])

    def test_large_finite_average_avoids_unnecessary_sum_overflow(self):
        c=dataclasses.replace(C,metric='mean_signed_shap')
        # 1e308 repeated twice is too big for an unscaled sum, but average is finite.
        result=compare(s(0,c,(0,0)),s(3,c,(1e308,0)),[s(1,c,(1e308,0)),s(2,c,(0,0))])
        self.assertEqual(result['factor_effects']['model'],(1e308,0.0))
        self.assertEqual(result['factor_effects']['reference'],(0.0,0.0))
        self.assertEqual(result['endpoint_delta'],(1e308,0.0))
        json.dumps(result,allow_nan=False)
        limited=compare(s(0,c,(0,0)),s(3,c,(1e308,0)))
        self.assertEqual(limited['status'],'incomplete_replay');json.dumps(limited,allow_nan=False)

    def test_input_overflow_and_decimal_strings_rejected(self):
        for value in (10**1000,'0.5'):
            with self.assertRaisesRegex(ValueError,'finite numeric metric vector'):
                s(0,override=(value,0))

    def test_invariant_reordered_input_replay(self):
        r=compare(s(0),s(7),[s(x) for x in range(1,7)]); self.assertEqual(r,compare(s(0),s(7),[s(x) for x in reversed(range(1,7))]))
if __name__=='__main__': unittest.main()
