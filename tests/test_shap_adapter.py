import copy
import json
import unittest
from types import SimpleNamespace
from fractions import Fraction
from dataclasses import replace

from shap_adapter import from_shap_explanation, aggregate_drift_snapshot
from shap_narrative import explain
from contrastive_delta import contrast
from provenance_drift import compare_document

def ex(values=None,base_values=None,feature_names=None,data=None,output_names=None):
    return SimpleNamespace(values=[[.2,.3]] if values is None else values,
                           base_values=[.1] if base_values is None else base_values,
                           feature_names=["a","b"] if feature_names is None else feature_names,
                           data=data, output_names=output_names)

def args(**kwargs):
    result=dict(native_prediction=.6,feature_ids=["a","b"],model_sha256="a"*64,
                reference_sha256="b"*64,explainer="shap-test:1; method=exact",
                reference_semantics="interventional",row_id="row-A",
                target_id="class:yes",unit="log_odds")
    result.update(kwargs)
    return result

class AdapterTests(unittest.TestCase):
    def test_batch_scalar_v1_and_json(self):
        r=from_shap_explanation(ex(),**args())
        self.assertTrue(r.v1_compatible)
        self.assertEqual(r.to_record()["prediction"],.6)
        self.assertTrue(explain(r.to_record())["audit"]["valid"])
        self.assertIsNone(r.to_contrast_snapshot()["observed_inputs"])
        json.dumps(r.receipt(),allow_nan=False)
        self.assertEqual(r.receipt()["native_prediction"],.6)
        self.assertEqual(r.receipt()["output_ids"],["class:yes"])
    def test_unbatched(self):
        r=from_shap_explanation(ex(values=[.2,.3],base_values=.1),**args(batched=False))
        self.assertEqual(r.attributions,(.2,.3))
        with self.assertRaises(ValueError):from_shap_explanation(ex(values=[.2,.3],base_values=.1),**args())
    def test_reorder_reject_or_explicit_align(self):
        z=ex(values=[[.3,.2]], feature_names=["b","a"],data=[[3,2]])
        with self.assertRaisesRegex(ValueError,"feature order"):from_shap_explanation(z,**args())
        r=from_shap_explanation(z,**args(order_policy="align",include_inputs=True))
        self.assertEqual(r.attributions,(.2,.3))
        self.assertEqual(r.to_contrast_snapshot()["observed_inputs"],{"a":2,"b":3})
    def test_missing_duplicate_feature_names(self):
        for names in (["a","a"],["a"],["c","a"],[]):
            with self.subTest(names=names),self.assertRaises(ValueError):
                from_shap_explanation(ex(feature_names=names),**args())
        z=ex();z.feature_names=None
        with self.assertRaises(ValueError):from_shap_explanation(z,**args())
    def test_multi_output_needs_binding(self):
        z=ex(values=[[[.7,.2],[-.7,.3]]],base_values=[[.4,.1]],output_names=["Output 0","Output 1"])
        with self.assertRaises(ValueError):from_shap_explanation(z,**args())
        ids=["class:no","class:yes"]
        r=from_shap_explanation(z,**args(output_index=1,output_ids=ids))
        self.assertEqual(r.attributions,(.2,.3))
        self.assertEqual(r.base,.1)
        with self.assertRaises(ValueError):from_shap_explanation(z,**args(output_index=0,output_ids=ids))
        with self.assertRaises(ValueError):from_shap_explanation(z,**args(output_index=1,output_ids=["class:yes","class:no"]))
        with self.assertRaises(ValueError):from_shap_explanation(z,**args(output_index=1,output_ids=["class:yes"]*2))
    def test_unbatched_multi_output(self):
        z=ex(values=[[.7,.2],[-.7,.3]],base_values=[.4,.1],output_names=["class:no","class:yes"])
        r=from_shap_explanation(z,**args(batched=False,output_index=1,output_ids=["class:no","class:yes"]))
        self.assertTrue(r.v1_compatible)
    def test_named_outputs_bind_explicitly(self):
        z=ex(values=[[[.7,.2],[-.7,.3]]],base_values=[[.4,.1]],output_names=["negative","positive"])
        a=args(output_index=1,output_ids=["class:no","class:yes"])
        with self.assertRaises(ValueError):from_shap_explanation(z,**a)
        r=from_shap_explanation(z,**a,expected_output_names=["negative","positive"])
        self.assertEqual(r.source_output_names,("negative","positive"))
        with self.assertRaises(ValueError):from_shap_explanation(z,**a,expected_output_names=["positive","negative"])
    def test_invalid_named_output_axis(self):
        z=ex(values=[[[.7,.2],[-.7,.3]]],base_values=[[.4,.1]],output_names=["one"])
        with self.assertRaises(ValueError):from_shap_explanation(z,**args(output_index=1,output_ids=["class:no","class:yes"]))
    def test_bad_shapes(self):
        for z in [ex(values=[[.2,.3],[.2,.3]]),ex(values=[[.2]]),
                  ex(base_values=[[.1]]),ex(values=[[[.2],[.3]]])]:
            with self.subTest(z=z),self.assertRaises(ValueError):from_shap_explanation(z,**args())
        z=ex(values=[[[1,.2],[0,.3]]],base_values=[.4,.1])
        with self.assertRaises(ValueError):from_shap_explanation(z,**args(output_index=1,output_ids=["class:no","class:yes"]))
    def test_bad_independent_prediction_and_nonfinites(self):
        for pred in (.61,float("nan"),float("inf"),True,[.6],".6",2**60+1):
            with self.subTest(pred=pred),self.assertRaises(ValueError):from_shap_explanation(ex(),**args(native_prediction=pred))
        for bad in (float("nan"),float("inf"),True,None):
            with self.assertRaises(ValueError):from_shap_explanation(ex(values=[[bad,.3]]),**args())
            with self.assertRaises(ValueError):from_shap_explanation(ex(base_values=[bad]),**args())
    def test_probability_and_bounded_tolerance(self):
        with self.assertRaises(ValueError):from_shap_explanation(ex(values=[[.7,.3]],base_values=[.1]),**args(native_prediction=1.1,unit="probability"))
        with self.assertRaises(ValueError):from_shap_explanation(ex(),**args(abs_tol=.1))
        with self.assertRaises(ValueError):from_shap_explanation(ex(),**args(rel_tol=-1))
        r=from_shap_explanation(ex(),**args(native_prediction=.600001,abs_tol=2e-5,rel_tol=0))
        self.assertFalse(r.v1_compatible)
        self.assertEqual(r.prediction,.600001)
        self.assertEqual(r.receipt()["native_prediction"],.600001)
        self.assertNotEqual(r.prediction,r.reconstructed)
        with self.assertRaisesRegex(ValueError,"unchanged v1"):r.to_record()
        with self.assertRaisesRegex(ValueError,"unchanged v1"):r.to_contrast_snapshot()
    def test_omitted_inputs_and_explicit_missing_policy(self):
        z=ex(data=[[float("nan"),"category"]])
        self.assertIsNone(from_shap_explanation(z,**args()).observed_inputs)
        with self.assertRaises(ValueError):from_shap_explanation(z,**args(include_inputs=True))
        r=from_shap_explanation(z,**args(include_inputs=True,missing_policy="null"))
        self.assertEqual(r.to_contrast_snapshot()["observed_inputs"],{"a":None,"b":"category"})
        with self.assertRaises(ValueError):from_shap_explanation(ex(data=[[float("inf"),0]]),**args(include_inputs=True,missing_policy="null"))
        with self.assertRaises(ValueError):from_shap_explanation(ex(data=None),**args(include_inputs=True))
    def test_observed_numeric_inputs_require_exact_representation(self):
        for v in (Fraction(1,3), Fraction(1,3)+Fraction(1,10**40), 2**60+1):
            with self.subTest(v=v), self.assertRaisesRegex(ValueError, "lossy"):
                from_shap_explanation(ex(data=[[v,0]]), **args(include_inputs=True))
        r=from_shap_explanation(ex(data=[[Fraction(1,2),2**60]]), **args(include_inputs=True))
        self.assertEqual(r.observed_inputs, (.5,2**60))
        self.assertEqual(from_shap_explanation(ex(data=[[float("nan"),0]]),
                         **args(include_inputs=True,missing_policy="null")).observed_inputs,(None,0))

    def test_numeric_receipt_replacement_rejects_booleans(self):
        a=from_shap_explanation(ex(values=[[.5,.5]],base_values=[0]),**args(native_prediction=1))
        self.assertEqual((a.reconstructed,a.residual),(1.,0.))
        for changes in ({"reconstructed":True},{"residual":False},{"reconstructed":True,"residual":False}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):replace(a,**changes)
        ok=replace(a,reconstructed=1,residual=0)
        self.assertIs(type(ok.reconstructed),float)
        self.assertIs(type(ok.residual),float)

    def test_cross_axis_compares_fail_closed_and_canonical_identity(self):
        a=from_shap_explanation(ex(values=[[[.7,.2],[-.7,.3]]],base_values=[[.4,.1]]),
                                **args(output_index=1,output_ids=["class:no","class:yes"]))
        b=from_shap_explanation(ex(values=[[[.2,.7],[.3,-.7]]],base_values=[[.1,.4]]),
                                **args(output_index=0,output_ids=["class:yes","class:no"],row_id="row-B"))
        self.assertEqual(a.attributions,b.attributions)
        sa=aggregate_drift_snapshot([a],evaluation_sha256="d"*64)
        sb=aggregate_drift_snapshot([b],evaluation_sha256="d"*64)
        self.assertNotEqual(sa["contract"]["explainer"],sb["contract"]["explainer"])
        identity=json.loads(sa["contract"]["explainer"].removeprefix("shap-adapter-contract:"))
        self.assertEqual(identity["output_ids"],["class:no","class:yes"])
        self.assertEqual(identity["output_index"],1)
        self.assertEqual(identity["adapter_numeric_policy"]["absolute_tolerance"],1e-8)
        self.assertEqual(identity["purpose"],"aggregate_drift")
        with self.assertRaisesRegex(ValueError,"incomparable"):
            compare_document({"schema_version":1,"old":sa,"new":sb,"replay":[]})
        c=contrast(a.to_contrast_snapshot(),b.to_contrast_snapshot())
        self.assertEqual(c["status"],"arithmetic_only")
        self.assertIn("explainer",c["changed_context_fields"])
        # Ordered full axis IDs matter even if target index stays fixed.
        c=replace(a,output_ids=("class:different-other","class:yes"),row_id="row-C")
        changed_other=aggregate_drift_snapshot([c],evaluation_sha256="d"*64)
        with self.assertRaisesRegex(ValueError,"incomparable"):
            compare_document({"schema_version":1,"old":sa,"new":changed_other,"replay":[]})
        # Distinct authorized policies must not silently compare across aggregates.
        changed_policy=aggregate_drift_snapshot([replace(a,abs_tol=2e-5)],evaluation_sha256="d"*64)
        with self.assertRaisesRegex(ValueError,"incomparable"):
            compare_document({"schema_version":1,"old":sa,"new":changed_policy,"replay":[]})
        self.assertEqual(contrast(a.to_contrast_snapshot(),
            replace(a,abs_tol=2e-5).to_contrast_snapshot())["status"],"arithmetic_only")
        # Caller strings are nested/escaped rather than concatenated as ambiguous delimiters.
        raw='arbitrary: text | adapter-v1 atol=2e-5 ; "quotes"'
        encoded=aggregate_drift_snapshot([replace(a,explainer=raw)],evaluation_sha256="d"*64)
        self.assertEqual(json.loads(encoded["contract"]["explainer"].removeprefix("shap-adapter-contract:"))["explainer"],raw)

    def test_missing_provenance(self):
        for changes in ({"model_sha256":"bad"},{"reference_sha256":""},{"explainer":""},
                        {"row_id":""},{"target_id":None},{"reference_semantics":""},
                        {"feature_ids":["a","a"]},{"unit":"prob"},{"unit":[]}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):from_shap_explanation(ex(),**args(**changes))
    def test_ref_change_arithmetic_only_and_feature_alignment(self):
        a=from_shap_explanation(ex(),**args())
        b=from_shap_explanation(ex(values=[[.3,.4]],feature_names=["b","a"],base_values=[.2]),
                                **args(native_prediction=.9,reference_sha256="c"*64,row_id="row-B",order_policy="align"))
        self.assertEqual(contrast(a.to_contrast_snapshot(),b.to_contrast_snapshot())["status"],"arithmetic_only")
        c=from_shap_explanation(ex(values=[[.3,.4]],feature_names=["b","a"],base_values=[.1]),
                                **args(native_prediction=.8,row_id="row-B",order_policy="align"))
        self.assertEqual(contrast(a.to_contrast_snapshot(),c.to_contrast_snapshot())["status"],"shared_reference_delta")
    def test_drift_homogeneous_contract_and_complete_replay(self):
        a=from_shap_explanation(ex(),**args())
        b=from_shap_explanation(ex(values=[[.4,-.2]],base_values=[.1]),**args(native_prediction=.3,row_id="row-B"))
        old=aggregate_drift_snapshot([a,b],evaluation_sha256="d"*64)
        self.assertAlmostEqual(old["values"][0],.3)
        self.assertAlmostEqual(old["values"][1],.25)
        new=aggregate_drift_snapshot([replace(a,model_sha256="e"*64),replace(b,model_sha256="e"*64)],evaluation_sha256="d"*64)
        self.assertEqual(compare_document({"schema_version":1,"old":old,"new":new,"replay":[]})["status"],"exact_replay")
        with self.assertRaises(ValueError):aggregate_drift_snapshot([a,a],evaluation_sha256="d"*64)
        with self.assertRaises(ValueError):aggregate_drift_snapshot([a,replace(b,reference_sha256="c"*64)],evaluation_sha256="d"*64)
        with self.assertRaises(ValueError):aggregate_drift_snapshot([a,replace(b,abs_tol=2e-5)],evaluation_sha256="d"*64)
        with self.assertRaises(ValueError):aggregate_drift_snapshot([],evaluation_sha256="d"*64)
        with self.assertRaises(ValueError):replace(b,prediction=99)

if __name__=="__main__":unittest.main()
