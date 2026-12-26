import unittest, copy, sys, math
from pathlib import Path
from types import SimpleNamespace
from shap_adapter import from_shap_explanation
from examples.validate_grouped_shap import validate_grouped_sum

def snapshot(feature_ids,vals,**extra):
    ns=SimpleNamespace(feature_names=feature_ids,values=[vals],base_values=[0.])
    opts=dict(native_prediction=math.fsum(vals),feature_ids=feature_ids,
              model_sha256='a'*64,reference_sha256='b'*64,explainer='exact',
              reference_semantics='single reference',row_id='row',target_id='output',unit='raw')
    opts.update(extra)
    return from_shap_explanation(ns,**opts).to_local_v2_snapshot()

class TestGroup(unittest.TestCase):
    def setUp(self):
        self.source=snapshot(['x','y','z','w'],[3.,2.,1.,-2.])
        self.good=snapshot(['y','w'],[5.,-1.])
        self.mapping={'x':'y','z':'w'}
    def test_valid_implicit_identity(self):
        self.assertEqual(validate_grouped_sum(self.source,self.good,self.mapping),{'y':5.,'w':-1.})
        self.assertEqual(validate_grouped_sum(self.source,self.good,{'x':'y','y':'y','z':'w','w':'w'}),{'y':5.,'w':-1.})
    def test_permuted_groups(self):
        self.assertEqual(validate_grouped_sum(self.source,snapshot(['w','y'],[-1.,5.]),self.mapping),{'y':5.,'w':-1.})
    def test_cancelling_loss(self):
        with self.assertRaisesRegex(ValueError,'group contribution mismatch'):
            validate_grouped_sum(self.source,snapshot(['y','w'],[3.,1.]),self.mapping)
    def test_context(self):
        for field,value in [('row_id','other'),('model_sha256','c'*64),('reference_sha256','d'*64),('explainer','new'),('reference_semantics','changed'),('target_id','another')]:
            mutated=copy.deepcopy(self.good);mutated[field]=value
            if field=='target_id':mutated['output_ids']=[value]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_grouped_sum(self.source,mutated,self.mapping)
    def test_group_contract(self):
        for mapping in ({'x':'y','z':'w','unknown':'y'},{'x':'y'}, {'x':'y','z':False}, None):
            with self.subTest(mapping=mapping),self.assertRaises(ValueError):
                validate_grouped_sum(self.source,self.good,mapping)
        for grouped in (snapshot(['y'],[4.]),snapshot(['y','w','extra'],[5.,-1.,0.])):
            with self.assertRaises(ValueError):
                validate_grouped_sum(self.source,grouped,self.mapping)
    def test_duplicate_group_ids(self):
        bad=copy.deepcopy(self.good);bad['feature_ids']=['y','y'];bad['record']['features'][1]['name']='y'
        with self.assertRaises(ValueError):validate_grouped_sum(self.source,bad,self.mapping)
    def test_one_hop_map_and_explicit_new_groups(self):
        source=snapshot(['a','b','c'],[2.,3.,4.])
        valid=snapshot(['b','c'],[2.,7.])
        self.assertEqual(validate_grouped_sum(source,valid,{'a':'b','b':'c'}),{'b':2.,'c':7.})
    def test_offsetting_small_within_tolerance(self):
        valid=snapshot(['y','w'],[5.+5e-13,-1.-5e-13])
        self.assertEqual(validate_grouped_sum(self.source,valid,self.mapping),{'y':5.,'w':-1.})
    def test_foreign_axis_rejected(self):
        bad=copy.deepcopy(self.good);bad['output_ids']=['output','other'];bad['output_index']=0
        with self.assertRaisesRegex(ValueError,'context'):
            validate_grouped_sum(self.source,bad,self.mapping)
    def test_group_sum_overflow_refuses(self):
        source=snapshot(['a','b','c','d'],[1e308,-1e308,1e308,-1e308])
        grouped=snapshot(['positive','negative'],[1e308,-1e308])
        with self.assertRaisesRegex(ValueError,'group contribution sum'):
            validate_grouped_sum(source,grouped,{'a':'positive','b':'negative',
                                               'c':'positive','d':'negative'})
    def test_changed_numeric_policy(self):
        bad=copy.deepcopy(self.good);bad['native_additivity']['absolute_tolerance']=2e-5
        with self.assertRaisesRegex(ValueError,'numeric policy'):
            validate_grouped_sum(self.source,bad,self.mapping)
    def test_same_native_different_base(self):
        bad=copy.deepcopy(self.good)
        bad['record']['base']=1.;bad['record']['features'][0]['shap']=4.
        with self.assertRaisesRegex(ValueError,'baseline'):
            validate_grouped_sum(self.source,bad,self.mapping)

if __name__=='__main__':unittest.main()
