import copy, hashlib, itertools, json, math, unittest
from contrastive_delta import contrast, contrast_document, render_contrast


def h(s): return hashlib.sha256(s.encode()).hexdigest()


def fixture(values=(0,0), inputs=None, *, base=0, target='scalar', unit='raw', model='f(x,y)=xy', reference='(0,0)', explainer='exact two-feature Shapley v1'):
    return {'target_id':target,'model_sha256':h(model),'reference_sha256':h(reference),'explainer':explainer,'reference_semantics':'single-background interventional game', 'observed_inputs':None if inputs is None else dict(zip(('x','y'),inputs)), 'record':{'base':base,'prediction':base+math.fsum(values),'unit':unit,'features':[{'name':k,'shap':v} for k,v in zip(('x','y'),values)]}}


def independent_exact_shap(point,background):
    """Raw model f(x,y)=xy, exact coalition game evaluated by enumeration."""
    model=lambda x:x[0]*x[1]
    def value(subset): return model(tuple(point[i] if i in subset else background[i] for i in range(2)))
    out=[0.,0.]
    for order in itertools.permutations(range(2)):
        subset=set()
        for i in order:
            out[i]+=(value(subset|{i})-value(subset))/2
            subset.add(i)
    return tuple(out),model(background),model(point)


class ContrastTests(unittest.TestCase):
    def test_interaction_control_actual_model(self):
        # Only x input changes. Both shared-reference SHAP values change.
        A=(0,1); B=(1,1); bg=(0,0)
        av,ab,ay=independent_exact_shap(A,bg); bv,bb,by=independent_exact_shap(B,bg)
        a=fixture(av,A,base=ab);b=fixture(bv,B,base=bb)
        self.assertEqual(a['record']['prediction'],ay); self.assertEqual(b['record']['prediction'],by)
        r=contrast(a,b); self.assertEqual(r['status'],'shared_reference_delta');self.assertEqual(r['prediction_delta'],1)
        self.assertEqual(r['largest_absolute_shifts'],['x','y']);self.assertEqual(r['reconciliation_residual'],0)
        rows={f['feature']:f for f in r['feature_deltas']};self.assertEqual(rows['x']['attribution_delta'],.5);self.assertEqual(rows['y']['attribution_delta'],.5)
        self.assertTrue(rows['x']['input_value_changed']);self.assertFalse(rows['y']['input_value_changed']); self.assertEqual(rows['x']['delta_rank'],1);self.assertEqual(rows['y']['delta_rank'],1)
        self.assertEqual(independent_exact_shap(B,A)[0],(1.0,0.0));self.assertNotEqual(independent_exact_shap(B,A)[0],tuple(f['attribution_delta'] for f in r['feature_deltas']))
        text=render_contrast(r);self.assertIn('"y" attribution rose (delta +0.5 raw), recorded input value unchanged',text);self.assertIn('Not a paired-reference',text); self.assertFalse(r['causal'])
    def test_swap_and_noop(self):
        a=fixture((1,-1));b=fixture((-.5,2));x=contrast(a,b);y=contrast(b,a)
        self.assertAlmostEqual(x['prediction_delta'],-y['prediction_delta'])
        self.assertEqual({f['feature']:f['attribution_delta'] for f in x['feature_deltas']},{f['feature']:-f['attribution_delta'] for f in y['feature_deltas']})
        z=contrast(a,a);self.assertEqual(z['prediction_delta'],0);self.assertTrue(all(f['attribution_direction']=='unchanged' for f in z['feature_deltas']));self.assertEqual(z['strongest_positive_shifts'],[]);self.assertEqual(z['strongest_negative_shifts'],[])
    def test_decimal_tie(self):
        a=fixture((.2,.1));b=fixture((.3,.2));r=contrast(a,b);self.assertEqual(r['largest_absolute_shifts'],['x','y']);self.assertEqual([f['delta_rank'] for f in r['feature_deltas']],[1,1]);self.assertEqual(r['strongest_positive_shifts'],['x','y'])
    def test_context_changed_arithmetic_only(self):
        for kw in (dict(reference='other',base=-1),dict(model='new'),dict(explainer='new')):
            a=fixture((.5,.5));b=fixture((1,1),**kw);r=contrast(a,b)
            self.assertEqual(r['status'],'arithmetic_only');self.assertTrue(r['changed_context_fields']);self.assertAlmostEqual(r['prediction_delta'],r['base_delta']+r['all_delta_sum']);self.assertIn('arithmetic differences only',render_contrast(r)); self.assertFalse(r['causal'])
    def test_identical_context_changed_base_abstains(self):
        r=contrast(fixture((1,1)),fixture((1,1),base=1)); self.assertEqual(r['status'],'incompatible');self.assertNotIn('feature_deltas',r)
    def test_different_target_unit_features(self):
        a=fixture((.2,.1));
        for b in (fixture((.2,.1),target='other'),fixture((.2,.1),unit='probability')):
            self.assertEqual(contrast(a,b)['status'],'incompatible')
        b=copy.deepcopy(a);b['record']['features'][0]['name']='different'
        self.assertEqual(contrast(a,b)['status'],'incompatible')
    def test_missing_inputs_unknown_and_reordered_features(self):
        a=fixture((1,-1));b=fixture((-.5,2),inputs=(1,3));b['record']['features'].reverse();r=contrast(a,b)
        self.assertEqual(r['status'],'shared_reference_delta');self.assertTrue(all(f['input_value_changed'] is None for f in r['feature_deltas']))
    def test_feature_order_hazard_and_duplicate_refusal(self):
        # Constructed values exhibiting the independently observed positional
        # misalignment hazard. A reversed feature axis must align by unique IDs.
        a=fixture();b=fixture();names=('cooling','load','speed');av=(14,2,0);bv=(13,3,8)
        a['record']['features']=[{'name':k,'shap':v} for k,v in zip(names,av)];a['record']['prediction']=sum(av)
        b['record']['features']=[{'name':k,'shap':v} for k,v in reversed(list(zip(names,bv)))];b['record']['prediction']=sum(bv)
        naive=dict(zip(names,[v['shap']-u for v,u in zip(b['record']['features'],av)]))
        self.assertEqual(naive,{'cooling':-6,'load':1,'speed':13})
        result=contrast(a,b); self.assertEqual({f['feature']:f['attribution_delta'] for f in result['feature_deltas']},{'cooling':-1,'load':1,'speed':8})
        dup=copy.deepcopy(b);dup['record']['features'][0]['name']='cooling'
        with self.assertRaises(ValueError):contrast(a,dup)
        missing=copy.deepcopy(b);missing['record']['prediction']-=missing['record']['features'].pop()['shap']
        self.assertEqual(contrast(a,missing)['status'],'incompatible')

    def test_input_value_type_and_numeric_equivalence(self):
        r=contrast(fixture((1,1),inputs=(True,1)),fixture((1,1),inputs=(1,1.0)));d={f['feature']:f for f in r['feature_deltas']};self.assertTrue(d['x']['input_value_changed']);self.assertFalse(d['y']['input_value_changed'])
    def test_invalid_numeric_and_input_fields(self):
        for mut in ('bad_hash','unknown_key','nan','nonadditive','bad_input','bad_input_fields'):
            a=fixture((1,1),inputs=(0,1));b=copy.deepcopy(a)
            if mut=='bad_hash': b['model_sha256']='x'
            elif mut=='unknown_key': b['extra']=1
            elif mut=='nan': b['record']['features'][0]['shap']=float('nan')
            elif mut=='nonadditive': b['record']['prediction']=9
            elif mut=='bad_input': b['observed_inputs']['x']=[1]
            elif mut=='bad_input_fields': b['observed_inputs'].pop('y')
            with self.subTest(mut=mut),self.assertRaises(ValueError): contrast(a,b)
    def test_schema_version_strict(self):
        a=fixture();b=fixture();self.assertEqual(contrast_document({'old':a,'new':b,'schema_version':1})['schema_version'],1)
        for bad in ('1',True,2,None):
            with self.assertRaises(ValueError):contrast_document({'old':a,'new':b,'schema_version':bad})

    def test_extreme_numeric_delta_refuses_or_serializes(self):
        a=fixture((-1e308,0));b=fixture((1e308,0))
        with self.assertRaisesRegex(ValueError,'not representable as finite JSON number'):contrast(a,b)
        result=contrast(fixture((0,0)),b);self.assertEqual(result['prediction_delta'],1e308);json.dumps(result,allow_nan=False)

    def test_numeric_input_string_refused(self):
        a=fixture();b=fixture();b['record']['features'][0]['shap']='0.0'
        with self.assertRaises(ValueError):contrast(a,b)
