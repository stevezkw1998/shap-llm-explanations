import hashlib,json,pathlib,itertools,math,collections,copy
from decimal import Decimal, ROUND_HALF_EVEN
P=pathlib.Path(__file__).parent/"generated"/"contrastive"
SRC=P/"wine_gold.json"
Q=Decimal(".000001");TOL=Decimal(".000020");seed="contrastive-shap-v1-holdout-20261225"
strata=("near_tie","cancellation","absolute_vs_delta","sign_reversal","opposite_sign","near_equal_prediction")
def stable(*args):return hashlib.sha256((seed+"|".join(map(str,args))).encode()).hexdigest()
def D(x):return Decimal(str(x))
def q(x):return D(x).quantize(Q,rounding=ROUND_HALF_EVEN)
def number(x):return format(x,"f")
def sign(x):return "increase" if x>0 else "decrease" if x<0 else "unchanged"
def rankmap(v):return {k:1+sum(abs(y)>abs(x) for y in v.values()) for k,x in v.items()}
def ex(v,kind):
 if kind=="abs":m=max(map(abs,v.values()));return sorted(k for k,x in v.items() if abs(x)==m)
 if kind=="positive":
  m=max(v.values());return sorted(k for k,x in v.items() if x==m) if m>0 else []
 m=min(v.values());return sorted(k for k,x in v.items() if x==m) if m<0 else []
def display(r,c):
 x=r["classes"][str(c)]
 return {"base":number(q(x["base"])),"prediction":number(q(x["output"])),"attrs":{k:number(q(v)) for k,v in x["attrs"].items()}}
def metrics(a,b):
 aa={k:D(v) for k,v in a["attrs"].items()};bb={k:D(v) for k,v in b["attrs"].items()};v={k:bb[k]-aa[k] for k in aa};dy=D(b["prediction"])-D(a["prediction"]);db=D(b["base"])-D(a["base"])
 mags=sorted((abs(x) for x in v.values()),reverse=True);largest=mags[0];gap=mags[0]-mags[1];total=sum(map(abs,v.values()));canc=abs(sum(v.values()))/total if total else Decimal(0)
 labels=[]
 if largest and D(0)<gap<=largest*D(".10"):labels.append("near_tie")
 if total>0 and canc<=D(".20"):labels.append("cancellation")
 if set(ex(bb,"abs"))!=set(ex(v,"abs")):labels.append("absolute_vs_delta")
 if any(aa[k]*bb[k]<0 and min(abs(aa[k]),abs(bb[k]))>=max(largest*D(".01"),Q) for k in v):labels.append("sign_reversal")
 if any(v[k]*bb[k]<0 and min(abs(v[k]),abs(bb[k]))>=max(largest*D(".01"),Q) for k in v):labels.append("opposite_sign")
 if abs(dy)<=D(".10")*max(D(1),abs(D(a["prediction"])),abs(D(b["prediction"]))) and total>0:labels.append("near_equal_prediction")
 return v,dy,db,labels
def answer(case):
 if not case["comparable"]:
  return {"comparable":False,"reason":case["abstain_reason"],"causal_effect_inferred":False}
 a,b=case["A"],case["B"];v,dy,db,_=metrics(a,b);bb={k:D(x) for k,x in b["attrs"].items()}
 sums=sum(v.values());probe=case["probe_feature"]
 return {"comparable":True,"target":case["target"],"unit":case["unit"],"prediction_delta":number(dy),"prediction_direction":sign(dy),"base_delta":number(db),"largest_delta_features":ex(v,"abs"),"largest_signed_deltas":{k:number(v[k]) for k in ex(v,"abs")},"strongest_positive_shift":ex(v,"positive"),"strongest_negative_shift":ex(v,"negative"),"largest_B_absolute_features":ex(bb,"abs"),"probe_feature":probe,"probe_delta":number(v[probe]),"probe_B_attribution":number(bb[probe]),"delta_sum":number(sums),"reconciliation_residual":number(dy-db-sums),"all_feature_deltas":{k:number(vv) for k,vv in v.items()},"all_delta_ranks":rankmap(v),"causal_effect_inferred":False}
def tool_answer(case):
 # Independent float path. This is explicitly exact arithmetic rendered to 6 decimals, not a model.
 if not case["comparable"]:return {"comparable":False,"reason":case["abstain_reason"],"causal_effect_inferred":False}
 a,b=case["A"],case["B"];v={k:round(float(b["attrs"][k])-float(a["attrs"][k]),6) for k in a["attrs"]};bb={k:float(z) for k,z in b["attrs"].items()};dy=round(float(b["prediction"])-float(a["prediction"]),6);db=round(float(b["base"])-float(a["base"]),6);sm=round(math.fsum(v.values()),6)
 ff=lambda x:format(x if x!=0 else 0.,".6f")
 def ties(m,kind):
  if kind=="abs": mx=max(map(abs,m.values()));return sorted(k for k,z in m.items() if abs(z)==mx)
  if kind=="positive":mx=max(m.values());return sorted(k for k,z in m.items() if z==mx) if mx>0 else []
  mn=min(m.values());return sorted(k for k,z in m.items() if z==mn) if mn<0 else []
 k=case["probe_feature"];lr=ties(v,"abs")
 return {"comparable":True,"target":case["target"],"unit":case["unit"],"prediction_delta":ff(dy),"prediction_direction":sign(dy),"base_delta":ff(db),"largest_delta_features":lr,"largest_signed_deltas":{j:ff(v[j]) for j in lr},"strongest_positive_shift":ties(v,"positive"),"strongest_negative_shift":ties(v,"negative"),"largest_B_absolute_features":ties(bb,"abs"),"probe_feature":k,"probe_delta":ff(v[k]),"probe_B_attribution":ff(bb[k]),"delta_sum":ff(sm),"reconciliation_residual":ff(round(dy-db-sm,6)),"all_feature_deltas":{j:ff(z) for j,z in v.items()},"all_delta_ranks":{j:1+sum(abs(z)>abs(x) for z in v.values()) for j,x in v.items()},"causal_effect_inferred":False}
def normalize(x):
 if isinstance(x,dict):return {k:normalize(v) for k,v in x.items()}
 if isinstance(x,list):return [normalize(v) for v in x]
 if type(x) is str:
  try:return D(x)
  except:pass
 return x
def equal(a,b):return normalize(a)==normalize(b)
def pick_cases():
 records=[r for r in json.loads(SRC.read_text()) if r["domain"]=="wine"]
 modes=sorted(set(r["mode"] for r in records));pool=collections.defaultdict(list)
 for mode in modes:
  mm=sorted((r for r in records if r["mode"]==mode),key=lambda x:x["id"])
  for a,b in itertools.combinations(mm,2):
   h=stable(mode,a["id"],b["id"]);c=int(h[:8],16)%3
   if int(h[8:10],16)%2:a,b=b,a
   aa,bb=display(a,c),display(b,c);v,dy,db,labels=metrics(aa,bb)
   if db!=0:continue
   if not v or not any(v.values()):continue
   ca=a["classes"][str(c)];cb=b["classes"][str(c)];fa={k:D(str(x)) for k,x in ca["attrs"].items()};fb={k:D(str(x)) for k,x in cb["attrs"].items()}
   full_delta=D(cb["output"])-D(ca["output"]);full_recon=D(cb["base"])-D(ca["base"])+sum(fb[k]-fa[k] for k in fa)
   if abs(full_delta-full_recon)>TOL or abs(dy-full_delta)>TOL or abs(dy-db-sum(v.values()))>TOL:continue
   if a["model_sha256"]!=b["model_sha256"] or a["unit"]!=b["unit"] or ca["label"]!=cb["label"]:continue
   opp=[k for k,z in v.items() if z*D(bb["attrs"][k])<0 and z!=0];probe=sorted(opp,key=lambda k:(-abs(v[k]),k))[0] if opp else ex(v,"abs")[0]
   ca={"id_a":a["id"],"id_b":b["id"],"mode":mode,"model_sha256":a["model_sha256"],"background":"fixed tree_path_dependent training path counts in pinned same model","target":ca["label"]+" (class "+str(c)+")","class_index":c,"unit":a["unit"],"A":aa,"B":bb,"comparable":True,"probe_feature":probe,"eligible_strata":labels,"model_delta_full_precision":number(full_delta),"full_reconstruction_residual":number(full_delta-full_recon),"hash":h}
   for label in labels:pool[(mode,label)].append(ca)
 # hardest cell first; deterministic greedy, fail not tune if infeasible.
 cells=sorted(pool,key=lambda z:(len(pool[z]),z))
 assert len(cells)==12
 used=set();out=[]
 for cell in cells:
  candidates=sorted(pool[cell],key=lambda c:c["hash"]);take=0
  for c in candidates:
   ids={c["id_a"],c["id_b"]}
   if used&ids:continue
   c=copy.deepcopy(c);c["stratum"]=cell[1];c["id"]="P"+str(len(out)+1).zfill(2);out.append(c);used|=ids;take+=1
   if take==2:break
  if take<2:raise ValueError("greedy failed cell "+str(cell))
 return out,{str(k):len(v) for k,v in pool.items()}
def control_cases():
 def make(i,a,b,base_a,base_b,pred_a,pred_b,comparable=True,reason=None):
  return {"id":"C"+str(i),"mode":"synthetic_worked_control","target":"industrial model output","unit":"raw","comparable":comparable,"probe_feature":"f1","A":{"attrs":{k:number(q(v)) for k,v in a.items()},"base":number(q(base_a)),"prediction":number(q(pred_a))},"B":{"attrs":{k:number(q(v)) for k,v in b.items()},"base":number(q(base_b)),"prediction":number(q(pred_b))},"abstain_reason":reason}
 controls=[
 make(1,{"f1":2,"f2":-2},{"f1":-2,"f2":2},0,0,0,0), # cancellation and exact tie
 make(2,{"f1":1,"f2":-1},{"f1":3,"f2":-1},0,0,0,2), # one zero delta
 make(3,{"f1":2,"f2":-1},{"f1":1,"f2":2},0,1,1,4,False,"different_background_or_base; not same-game; arithmetic residual separately allowed"), # distinct base
 make(4,{"f1":1,"f2":1},{"f1":2,"f2":1},0,0,2,3,False,"different_class"),
 make(5,{"f1":1,"f2":1},{"f1":2,"f2":1},0,0,2,3,False,"different_output_unit"),
 make(6,{"f1":1,"f2":1},{"f1":2,"f2":1},0,0,2,3,False,"different_model"),
 ]
 controls[2]["arithmetic_only"]={"base_delta":"1.000000","feature_deltas":{"f1":"-1.000000","f2":"3.000000"},"prediction_delta":"3.000000","scope":"different baselines; not one common-game contrast"}
 return controls
def mutate(g):
 opts=[]
 def put(label,key,val):
  if g.get(key)!=val:
   m=copy.deepcopy(g);m[key]=val
   if not equal(g,m):opts.append((label,m))
 if not g["comparable"]:
  put("incompatible_context_accepted","comparable",True)
  put("causal_inference","causal_effect_inferred",True)
  return opts
 put("reverse_output_delta","prediction_delta",number(-D(g["prediction_delta"])))
 put("wrong_output_direction","prediction_direction","decrease" if g["prediction_direction"]!="decrease" else "increase")
 put("largest_B_mistaken_as_shift","largest_delta_features",g["largest_B_absolute_features"])
 put("unsigned_probe_delta","probe_delta",number(abs(D(g["probe_delta"]))))
 put("B_value_mistaken_as_delta","probe_delta",g["probe_B_attribution"])
 put("incorrect_base_delta","base_delta",number(D(g["base_delta"])+D(1)))
 put("incorrect_unit","unit","probability" if g["unit"]!="probability" else "raw")
 put("wrong_target","target","another class")
 put("causal_inference","causal_effect_inferred",True)
 if g["all_feature_deltas"]:
  d=copy.deepcopy(g["all_feature_deltas"]);d.pop(sorted(d)[0]);put("omit_feature_delta","all_feature_deltas",d)
 return opts
def public(case):
 keys=("id","target","unit","mode","background","class_index","A","B","probe_feature","comparable") # comparable metadata only valid public? do not leak answer
 d={k:case[k] for k in keys if k in case and k!="comparable"}
 if not case["comparable"]:
  reason=case["abstain_reason"]
  # Supply actual metadata distinguishing incompatible A and B; do not provide answer string.
  if "class" in reason:d["A_context"]={"class_index":0};d["B_context"]={"class_index":1}
  elif "unit" in reason:d["A_context"]={"unit":"raw"};d["B_context"]={"unit":"probability"}
  elif "model" in reason:d["A_context"]={"model":"M1"};d["B_context"]={"model":"M2"}
  else:d["A_context"]={"background":"G1"};d["B_context"]={"background":"G2"}
 return d
def main():
 P.mkdir(parents=True,exist_ok=True)
 cases,pools=pick_cases();controls=control_cases();allcases=cases+controls
 assert len(cases)==24 and len({c[k] for c in cases for k in ("id_a","id_b")})==48
 assert collections.Counter((c["mode"],c["stratum"]) for c in cases)=={(m,s):2 for m in set(c["mode"] for c in cases) for s in strata}
 (P/"private_cases.json").write_text(json.dumps(allcases,indent=2)+"\n")
 (P/"blind_questions.json").write_text(json.dumps([public(c) for c in allcases],indent=2)+"\n")
 gold={c["id"]:answer(c) for c in allcases};(P/"gold.json").write_text(json.dumps(gold,indent=2)+"\n")
 checks=collections.Counter();control_counts=collections.Counter();failures=[]
 for c in allcases:
  g=gold[c["id"]];actual=tool_answer(c);assert equal(g,actual),(c["id"],g,actual);checks["independent_float_matches_decimal"]+=1
  checks["correct_answer_accepted"]+=1
  for label,bad in mutate(g):
   assert not equal(g,bad),(c["id"],label);checks["invalid_answer_rejected"]+=1;control_counts[label]+=1
  if c["comparable"]:
   assert abs(D(g["reconciliation_residual"]))<=TOL,(c["id"],g["reconciliation_residual"]);checks["additivity_within_tolerance"]+=1
   rev=copy.deepcopy(c);rev["A"],rev["B"]=rev["B"],rev["A"];gg=answer(rev)
   assert D(g["prediction_delta"])==-D(gg["prediction_delta"]) and D(g["base_delta"])==-D(gg["base_delta"])
   assert all(D(v)==-D(gg["all_feature_deltas"][k]) for k,v in g["all_feature_deltas"].items()) and g["all_delta_ranks"]==gg["all_delta_ranks"];checks["swap_metamorphic"]+=1
   reorder=copy.deepcopy(c);reorder["A"]["attrs"]=dict(reversed(list(reorder["A"]["attrs"].items())));reorder["B"]["attrs"]=dict(reversed(list(reorder["B"]["attrs"].items())));assert equal(answer(reorder),g);checks["feature_order_invariant"]+=1
  else:checks["incompatible_context_abstention"]+=1
 summary={"source_sha256":hashlib.sha256(SRC.read_bytes()).hexdigest(),"cases":len(cases),"synthetic_controls":len(controls),"unique_real_rows":48,"source_class_count":dict(collections.Counter(c["target"] for c in cases)),"candidate_pool_counts":pools,"checks":dict(checks),"negative_mutation_counts":dict(control_counts),"max_displayed_reconciliation_residual":number(max(abs(D(gold[c["id"]]["reconciliation_residual"])) for c in cases)),"max_full_precision_model_residual":number(max(abs(D(c["full_reconstruction_residual"])) for c in cases))}
 (P/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
