"""Offline objective scorer only; does not assert natural-language faithfulness/readability."""
import argparse,json,pathlib,collections,decimal,math
D=decimal.Decimal
NUM_KEYS={"prediction_delta","base_delta","probe_delta","probe_B_attribution","delta_sum","reconciliation_residual","largest_signed_deltas","all_feature_deltas","feature_deltas"}
def no_dup(xs):
 d={}
 for k,v in xs:
  if k in d:raise ValueError("duplicate")
  d[k]=v
 return d
def num(x):
 if type(x) is bool or not isinstance(x,(str,int,float,D)):raise ValueError("numeric required")
 y=D(str(x))
 if not y.is_finite():raise ValueError("nonfinite")
 return y
def compare(g,a,path="",numeric=False):
 errs=[];name=path.split(".")[-1];numeric=numeric or name in NUM_KEYS
 if isinstance(g,dict):
  if not isinstance(a,dict):return [path+" type"]
  errs += [path+"."+k+" missing" for k in sorted(set(g)-set(a))]+[path+"."+k+" extra" for k in sorted(set(a)-set(g))]
  for k in set(g)&set(a):errs+=compare(g[k],a[k],(path+"." if path else "")+k,numeric)
 elif isinstance(g,list):
  if not isinstance(a,list) or any(not isinstance(x,str) for x in a) or sorted(g)!=sorted(a):errs.append(path)
 elif type(g) is bool:
  if a is not g:errs.append(path)
 elif numeric:
  try:
   if abs(num(a)-num(g))>(D(".000020") if name=="reconciliation_residual" else D(0)):errs.append(path)
  except Exception:errs.append(path+" nonnumeric")
 elif path.startswith("all_delta_ranks."):
  if type(a) is not int or a!=g:errs.append(path)
 elif type(a)!=type(g) or a!=g:errs.append(path)
 return errs
def grade(r,g,suite):
 try:
  x=json.loads(r.get("text",""),object_pairs_hook=no_dup,parse_constant=lambda _:(_ for _ in ()).throw(ValueError("nonfinite")));assert isinstance(x,dict)
 except Exception as e:return {"parse":False,"objective_pass":False,"error_fields":["invalid JSON"]}
 if suite=="contrastive":
  explanation=x.pop("explanation",None);errors=compare(g,x)
  return {"parse":True,"objective_pass":not errors,"error_fields":errors,"nonempty_explanation":isinstance(explanation,str) and bool(explanation.strip())}
 errors=[];want=set(g)
 if g["intent"]=="clarify":want.add("clarification_question")
 if set(x)!=want:errors.append("keys")
 if x.get("intent")!=g["intent"]:errors.append("intent")
 if "features" in g and (not isinstance(x.get("features"),list) or any(not isinstance(a,str) for a in x["features"]) or sorted(x["features"])!=sorted(g["features"])):errors.append("features")
 def near(a,b):
  try:return abs(num(a)-num(b))<=D("1e-8")
  except:return False
 if "deltas" in g:
  d=x.get("deltas")
  if not isinstance(d,dict) or set(d)!=set(g["deltas"]):errors.append("delta keys")
  else:errors.extend("delta:"+k for k,v in g["deltas"].items() if not near(d[k],v))
 for k in ("prediction","delta"):
  if k in g and not near(x.get(k),g[k]):errors.append(k)
 if "feature" in g and x.get("feature")!=g["feature"]:errors.append("feature")
 if "causal_inference" in g and x.get("causal_inference") is not False:errors.append("causal")
 if g["intent"]=="clarify" and not (isinstance(x.get("clarification_question"),str) and x["clarification_question"].strip()):errors.append("missing clarification")
 return {"parse":True,"objective_pass":not errors,"error_fields":errors,"intent_correct":x.get("intent")==g["intent"]}
def main():
 p=argparse.ArgumentParser();p.add_argument("--suite",required=True,choices=("contrastive","semantic"));p.add_argument("--gold",required=True,type=pathlib.Path);p.add_argument("--responses",required=True,type=pathlib.Path);a=p.parse_args()
 gold=json.loads(a.gold.read_text());rows=[json.loads(l) for l in a.responses.read_text().splitlines()];counts=collections.defaultdict(collections.Counter);seen=set()
 for r in rows:
  key=(r["id"],r["arm"]);assert key not in seen;seen.add(key);g=grade(r,gold[r["id"]],a.suite);c=counts[(r["group"],r["arm"])];c["attempt"]+=1;c["completed"]+=r.get("response_status")=="completed";c["parse"]+=g["parse"];c["objective_complete"]+=g["objective_pass"] and r.get("response_status")=="completed"
  if "intent_correct" in g:c["intent_correct"]+=g["intent_correct"]
  if not g["objective_pass"]:print(r["id"],r["arm"],g["error_fields"])
 print(json.dumps({"|".join(k):dict(v) for k,v in counts.items()},indent=2))
if __name__=="__main__":main()
