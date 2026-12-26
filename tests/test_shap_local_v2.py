import copy,json,math,unittest
from decimal import Decimal
from shap_adapter import from_shap_explanation
from shap_local_v2 import from_adapted,load_v2_snapshot,describe_v2,compare_v2
from contrastive_delta import contrast
from shap_narrative import load_record
from test_shap_adapter import ex,args

def make(native=.600001,**kw):
    opts=args(native_prediction=native,abs_tol=2e-5,rel_tol=0)
    opts.update(kw)
    return from_shap_explanation(ex(),**opts)

def refresh(s):
    rec=s["record"]; re=rec["base"]+math.fsum(f["shap"] for f in rec["features"])
    s["native_additivity"]["reconstructed"]=re
    s["native_additivity"]["residual_native_minus_reconstructed"]=rec["prediction"]-re
    return s

class V2Tests(unittest.TestCase):
    def test_v1_unchanged_v2_explicit(self):
        a=make()
        with self.assertRaises(ValueError):a.to_record()
        s=a.to_local_v2_snapshot();self.assertEqual(s["schema_version"],2)
        self.assertEqual(s["record"]["prediction"],.600001)
        self.assertNotEqual(s["record"]["prediction"],s["native_additivity"]["reconstructed"])
        self.assertEqual(load_v2_snapshot(s),{"a":.2,"b":.3})
        d=describe_v2(json.loads(json.dumps(s,allow_nan=False)))
        self.assertEqual(d["native_prediction"],.600001)
        self.assertIn("native minus reconstructed",d["narrative"])
        good=make(native=.6)
        self.assertTrue(load_record(good.to_record()))
        with self.assertRaises(ValueError):compare_v2(s,good.to_contrast_snapshot())
        with self.assertRaises(ValueError):contrast(good.to_contrast_snapshot(),s)
        with self.assertRaises(ValueError):load_record(s)
    def test_native_residual_preserved_comparison(self):
        a=make().to_local_v2_snapshot()
        b=from_shap_explanation(ex(values=[[.4,.2]]),**args(native_prediction=.700002,abs_tol=2e-5,rel_tol=0,row_id="row-B")).to_local_v2_snapshot()
        d=compare_v2(a,b)
        self.assertEqual(d["status"],"shared_reference_delta")
        self.assertEqual(d["old_native_prediction"],.600001)
        self.assertEqual(d["new_native_prediction"],.700002)
        residual=Decimal(d["decimal_numeric_residual_component_exact"])
        self.assertNotEqual(residual,0)
        lhs=Decimal(d["native_prediction_delta_decimal"])
        rhs=Decimal(d["base_delta_decimal"])+Decimal(d["attribution_delta_sum_decimal"])+residual
        self.assertEqual(lhs,rhs)
    def test_tolerance_policy_and_context(self):
        a=make().to_local_v2_snapshot()
        b=make(abs_tol=1e-5).to_local_v2_snapshot()
        self.assertEqual(compare_v2(a,b)["status"],"incompatible")
        self.assertIn("native_additivity_policy",compare_v2(a,b)["incompatible_fields"])
        c=make(reference_sha256="d"*64).to_local_v2_snapshot()
        self.assertEqual(compare_v2(a,c)["status"],"arithmetic_only")
        self.assertIn("reference_sha256",compare_v2(a,c)["changed_context_fields"])
        d=copy.deepcopy(a);d["record"]["base"]+=.1;d["record"]["prediction"]+=.1;refresh(d)
        self.assertIn("base",compare_v2(a,d)["incompatible_fields"])
    def test_residual_tampering_and_error_above_tolerance(self):
        a=make().to_local_v2_snapshot()
        bad=copy.deepcopy(a);bad["native_additivity"]["residual_native_minus_reconstructed"]=0.
        with self.assertRaises(ValueError):load_v2_snapshot(bad)
        bad=copy.deepcopy(a);bad["record"]["prediction"]+=.001;refresh(bad)
        with self.assertRaisesRegex(ValueError,"bounded tolerance"):load_v2_snapshot(bad)
        for t in (.1,float("inf"),float("nan"),True):
            bad=copy.deepcopy(a);bad["native_additivity"]["relative_tolerance"]=t
            with self.assertRaises(ValueError):load_v2_snapshot(bad)
    def test_absolute_zero_and_relative(self):
        # Near zero: relative tolerance alone does not license arbitrary absolute error.
        small=from_shap_explanation(ex(values=[[0,0]],base_values=[0]),**args(native_prediction=1e-8,unit="raw",abs_tol=1e-8,rel_tol=0))
        self.assertEqual(load_v2_snapshot(small.to_local_v2_snapshot()),{"a":0.,"b":0.})
        with self.assertRaises(ValueError):
            from_shap_explanation(ex(values=[[0,0]],base_values=[0]),**args(native_prediction=1e-8,unit="raw",abs_tol=0,rel_tol=2e-5))
        large=from_shap_explanation(ex(values=[[1e4,0]],base_values=[0]),**args(native_prediction=10000.1,unit="raw",rel_tol=2e-5,abs_tol=0))
        self.assertEqual(load_v2_snapshot(large.to_local_v2_snapshot())["a"],1e4)
        with self.assertRaises(ValueError):
            from_shap_explanation(ex(values=[[1e4,0]],base_values=[0]),**args(native_prediction=10001,unit="raw",rel_tol=2e-5,abs_tol=0))
    def test_nonfinite_overflow_and_precision(self):
        a=make().to_local_v2_snapshot()
        for x in (float("inf"),float("nan"),10**1000,True):
            bad=copy.deepcopy(a);bad["record"]["prediction"]=x
            with self.assertRaises(ValueError):load_v2_snapshot(bad)
        bad=copy.deepcopy(a);bad["record"]["prediction"]=2**60+1
        with self.assertRaisesRegex(ValueError,"lossy"):load_v2_snapshot(bad)
        bad=copy.deepcopy(a);bad["record"]["features"]=[{"name":"a","shap":1e308},{"name":"b","shap":1e308}]
        with self.assertRaises(ValueError):load_v2_snapshot(bad)
        a=from_shap_explanation(ex(values=[[1e308,0]],base_values=[0]),**args(native_prediction=1e308,unit="raw")).to_local_v2_snapshot()
        b=from_shap_explanation(ex(values=[[-1e308,0]],base_values=[0]),**args(native_prediction=-1e308,unit="raw")).to_local_v2_snapshot()
        with self.assertRaises(ValueError):compare_v2(a,b)
    def test_complete_features_and_axis(self):
        a=from_shap_explanation(ex(values=[[.6,0]],base_values=[0]),**args(native_prediction=.6)).to_local_v2_snapshot()
        bad=copy.deepcopy(a);bad["record"]["features"].pop();refresh(bad)
        with self.assertRaisesRegex(ValueError,"complete ordered"):load_v2_snapshot(bad)
        bad=copy.deepcopy(a);bad["record"]["features"][1]["name"]="a"
        with self.assertRaisesRegex(ValueError,"duplicate"):load_v2_snapshot(bad)
        bad=copy.deepcopy(a);bad["record"]["features"].reverse()
        with self.assertRaises(ValueError):load_v2_snapshot(bad)
        b=from_shap_explanation(ex(values=[[0,.6]],base_values=[0],feature_names=["b","a"]),**args(native_prediction=.6,feature_ids=["b","a"])).to_local_v2_snapshot()
        self.assertEqual(compare_v2(a,b)["status"],"shared_reference_delta")
        self.assertEqual([v["attribution_delta"] for v in compare_v2(a,b)["feature_deltas"]],[0.,0.])
        bad=copy.deepcopy(a);bad["output_ids"]=["different"]
        with self.assertRaises(ValueError):load_v2_snapshot(bad)
        bad=copy.deepcopy(a);bad["output_index"]=0;bad["output_ids"]=["class:no","class:yes"]
        with self.assertRaises(ValueError):load_v2_snapshot(bad)
    def test_direct_v2_observed_inputs_require_exact_json_numbers(self):
        a=make().to_local_v2_snapshot()
        for v in (2**60+1,10**1000,float("nan"),float("inf")):
            bad=copy.deepcopy(a);bad["observed_inputs"]={"a":v,"b":None}
            with self.subTest(v=v),self.assertRaises(ValueError):load_v2_snapshot(bad)
        good=copy.deepcopy(a);good["observed_inputs"]={"a":2**60,"b":None}
        self.assertEqual(load_v2_snapshot(good),{"a":.2,"b":.3})

    def test_no_silent_drop_of_native_prediction_or_schema(self):
        a=make().to_local_v2_snapshot()
        bad=copy.deepcopy(a);bad["schema_version"]=1
        with self.assertRaises(ValueError):load_v2_snapshot(bad)
        bad=copy.deepcopy(a);bad["record"].pop("prediction")
        with self.assertRaises(ValueError):load_v2_snapshot(bad)

if __name__=="__main__":unittest.main()
