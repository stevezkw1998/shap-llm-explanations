"""Standard-library-only synthetic smoke. No model, data download, API, or GPU."""
import json,math,copy
from contrastive_generate import control_cases,answer,tool_answer,equal,mutate
from contrastive_plan import api_gold,tool
from score import grade
cases=control_cases()
assert len(cases)==6
n=0
for c in cases:
 g=answer(c);assert equal(g,tool_answer(c))
 k=api_gold(c);assert equal(k,tool(c))
 z=dict(k,explanation="Synthetic smoke control."); assert grade({"text":json.dumps(z)},k,"contrastive")["objective_pass"]
 for label,m in mutate(g):
  assert not equal(g,m); n+=1
# Exact two-player product model example with independent 2-order permutation averaging.
f=lambda x,y:x*y
def two_shap(x,y,a,b):
 return ((f(x,b)-f(a,b)+f(x,y)-f(a,y))/2,(f(a,y)-f(a,b)+f(x,y)-f(x,b))/2)
A=(0,1);B=(1,1)
sa=two_shap(*A,0,0);sb=two_shap(*B,0,0);delta=tuple(y-x for x,y in zip(sa,sb));pr=two_shap(*B,*A)
assert delta==(.5,.5) and pr==(1.,0.) and f(*B)-f(*A)==1
gold={"intent":"shared_delta","deltas":{"x":.5,"y":.5}}
assert grade({"text":json.dumps(gold)},gold,"semantic")["objective_pass"]
assert not grade({"text":json.dumps({"intent":"paired_A_reference","deltas":{"x":1,"y":0}})},gold,"semantic")["objective_pass"]
print(f"PASS: six synthetic contracts, {n} mutation rejections, product-interaction estimands, objective scorer")

# No-network runner guards: validate source requests, reject fields that could
# invalidate the conservative estimate, and refuse invalid budget values.
from api_runner import validate_plan,validate_budget,max_estimate,D
from pathlib import Path
sample=json.loads((Path(__file__).parent/"sample_prompts.json").read_text())
jobs=validate_plan(sample);assert jobs and all(max_estimate(x[3])>D(0) for x in jobs)
for mutate_plan in (lambda p:p[0]["requests"][next(iter(p[0]["requests"]))].update({"tools":[]}),lambda p:p[0]["requests"][next(iter(p[0]["requests"]))]["input"].append({"role":"user","content":"second"}),lambda p:p[0]["requests"][next(iter(p[0]["requests"]))].update({"max_output_tokens":True}),lambda p:p[0]["requests"][next(iter(p[0]["requests"]))]["input"][0].update({"content":"x"*16385}),lambda p:p.append(copy.deepcopy(p[0]))):
 bad=copy.deepcopy(sample);mutate_plan(bad)
 try:validate_plan(bad)
 except ValueError:pass
 else:raise AssertionError("unsafe request schema accepted")
for bad in (D("NaN"),D("Infinity"),D("-1"),D(0),D("1.01")):
 assert not validate_budget(bad,D(".1"))
assert validate_budget(D(".2"),D(".1")) and not validate_budget(D(".05"),D(".1"))
print("PASS: one-message request allowlist, duplicate/extra fields/caps rejected; finite budget guard; no API invocation")
