import unittest,copy,json,sys,math
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import permutations
from replay import source_aggregation,read_data,expected,context,ridge_provider,mutations,reject_gate,NAMES,H,verify_checkpoint
from tsfm_adapter import adapt,close,normalize_upstream_record
D=Path(__file__).parent
class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y=read_data(D/'appliances.zip')
        cls.ps,cls.aggregate=source_aggregation(D/'source/chronos-2-subseries.py')
        # Functions assigned to class are descriptors, bypass with staticmethod.
        cls.ps=staticmethod(cls.ps).__func__; cls.aggregate=staticmethod(cls.aggregate).__func__
    def setUp(self):
        ps,aggregate=source_aggregation(D/'source/chronos-2-subseries.py')
        y=self.y;start=y.index[0].normalize();o=start+pd.Timedelta(days=70)
        provider,sha,fit_end,kind=ridge_provider(y,start,ps)
        self.exp=expected(o,sha,fit_end,kind,context(y,o))
        coalition={tuple(s):provider(o,tuple(s)) for s in ps(range(3))}
        shap,base=aggregate(coalition,NAMES,H)
        self.native=provider(o,(0,1,2));self.base=provider(o,())
        self.e={'date':self.exp['origin'],'forecast_times':list(self.exp['forecast_times']),
                'context':copy.deepcopy(self.exp),'prediction':self.native[:],'base':base,
                'predictions':coalition,'shap_values':shap}
    def test_valid_native_and_independent_permutation_rank(self):
        rows=adapt(self.e,self.exp,self.native,self.base)
        assert len(rows)==H
        for h,row in enumerate(rows):
            values=np.zeros(3)
            for order in permutations(range(3)):
                s=()
                for i in order:
                    t=tuple(sorted(s+(i,))); values[i]+=self.e['predictions'][t][h]-self.e['predictions'][s][h];s=t
            values/=6
            d={c['feature']:c for c in row['local_v2']['claims']}
            for i,n in enumerate(NAMES):
                self.assertTrue(close(d[n]['value'],float(values[i])))
                self.assertEqual(d[n]['direction'],'increase' if values[i]>0 else 'decrease' if values[i]<0 else 'zero')
                self.assertEqual(d[n]['rank'],1+sum(abs(v)>abs(values[i]) for v in values))
            self.assertEqual(row['forecast_timestamp'],self.exp['forecast_times'][h])
            self.assertEqual(row['physical_unit'],'Wh per hour')
            self.assertNotIn('predictions',json.dumps(row))
    def test_reject_unpinned_checkpoint_identifier(self):
        # Validation must fail before attempting Chronos import or inference.
        with self.assertRaisesRegex(ValueError,'checkpoint differs'):
            verify_checkpoint(Path('does_not_exist'),'0'*64)
    def test_native_numpy_schema_and_no_data_copy(self):
        native={'date':self.exp['origin'].replace('T',' '),
                'prediction':np.asarray(self.native),'base':np.asarray(self.base),
                'predictions':{k:np.asarray(v) for k,v in self.e['predictions'].items()},
                'shap_values':{k:np.asarray(v) for k,v in self.e['shap_values'].items()},
                'ground_truth':'must never emit','context_df':'must never emit','future_df':'must never emit'}
        x=normalize_upstream_record(native,copy.deepcopy(self.exp),self.exp['forecast_times'])
        self.assertNotIn('ground_truth',x);self.assertNotIn('context_df',x);self.assertNotIn('future_df',x)
        self.assertEqual(len(adapt(x,self.exp,self.native,self.base)),H)
    def test_full_tail_perturbation_counterexample(self):
        # Exact pinned upstream expression, applied to independently authored synthetic series.
        # Change ONLY post-origin values. Correct pre-mask past mean invariant.
        df=pd.DataFrame({'target':np.arange(100,dtype=float)})
        alternate=df.copy();alternate.loc[40:,'target']+=1000
        f=lambda x:float(np.mean(x['target'].iloc[-10:]))
        safe=lambda x:float(np.mean(x.loc[:39,'target'].iloc[-10:]))
        self.assertEqual(f(alternate)-f(df),1000)
        self.assertEqual(safe(alternate),safe(df))
    def test_all_mutations(self):
        for name,bad,exp in mutations(self.e,self.exp):
            with self.subTest(name=name):self.assertTrue(reject_gate(bad,exp,self.native,self.base))
    def test_future_tail_fallback_source_level_risk(self):
        # Actual public dataset independent contrast; issue does NOT show this branch was used in KIT results.
        o=pd.Timestamp(self.exp['origin'])
        historical=float(context(self.y,o).mean());tail=float(self.y.iloc[-72:].mean())
        self.assertNotEqual(historical,tail)
        self.assertGreater(self.y.index[-1],o)
        e=copy.deepcopy(self.e); ex=copy.deepcopy(self.exp)
        ex['source_target_max_timestamp']=self.y.index[-1].isoformat()
        e['context']['source_target_max_timestamp']=ex['source_target_max_timestamp']
        with self.assertRaisesRegex(ValueError,'future target source'):
            adapt(e,ex,self.native,self.base)
    def test_incomplete_horizon(self):
        self.e['shap_values'][NAMES[0]].pop()
        with self.assertRaisesRegex(ValueError,'horizon vector'):
            adapt(self.e,self.exp,self.native,self.base)
    def test_nonfinite(self):
        self.e['predictions'][(1,)][0]=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            adapt(self.e,self.exp,self.native,self.base)
    def test_unknowable_as_of_even_with_numeric_pass(self):
        e=copy.deepcopy(self.e);x=copy.deepcopy(self.exp)
        e['context']['groups'][2]['availability']='future_observed_weather'
        x['groups'][2]['availability']='future_observed_weather'
        with self.assertRaises(ValueError):adapt(e,x,self.native,self.base)
    def test_false_source_metadata_is_limitation(self):
        # The verifier cannot authenticate externally asserted availability/record identity.
        # Changing both independent contexts in a semantically valid way cannot be detected
        # solely from arithmetic. This must be explicit in documented scope.
        e=copy.deepcopy(self.e);x=copy.deepcopy(self.exp)
        x['model_sha256']='1'*64;e['context']['model_sha256']='1'*64
        self.assertEqual(len(adapt(e,x,self.native,self.base)),H)
    def test_forecast_statistic(self):
        e=copy.deepcopy(self.e);x=copy.deepcopy(self.exp)
        x['forecast_statistic']='quantile_0.5';e['context']['forecast_statistic']=x['forecast_statistic']
        with self.assertRaisesRegex(ValueError,'forecast statistic'):
            adapt(e,x,self.native,self.base)
    def test_pretraining_cutoff_unknowable(self):
        e=copy.deepcopy(self.e);x=copy.deepcopy(self.exp)
        x['training_scope']='pretrained_no_local_fit_unverified_training_cutoff';x['fit_max_timestamp']=None;e['context']=copy.deepcopy(x)
        self.assertEqual(len(adapt(e,x,self.native,self.base)),H)
        x['fit_max_timestamp']=x['origin'];e['context']=copy.deepcopy(x)
        with self.assertRaisesRegex(ValueError,'pretraining chronology'):
            adapt(e,x,self.native,self.base)
    def test_future_fit(self):
        e=copy.deepcopy(self.e);x=copy.deepcopy(self.exp)
        x['fit_max_timestamp']=x['forecast_times'][-1];e['context']['fit_max_timestamp']=x['fit_max_timestamp']
        with self.assertRaisesRegex(ValueError,'training'):
            adapt(e,x,self.native,self.base)
if __name__=='__main__':unittest.main()
