import json,hashlib,itertools,math,pathlib,pickle,collections,copy
import numpy as np
import shap,sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
P=pathlib.Path(__file__).parent/"generated"/"semantic"
EPS=1e-8
def hashbytes(b):return hashlib.sha256(b).hexdigest()
def bhash(x):return hashbytes(np.asarray(x,dtype="<f8").tobytes())
def vals(x):return [round(float(a),12) for a in x]
def q(x):return round(float(x),12)
def model_scalar(fn,X):return np.asarray(fn(np.asarray(X,dtype=float))).reshape(-1)
def exhaustive(fn,x,bg):
 n=len(x);cache={}
 for mask in itertools.product((0,1),repeat=n):
  zz=np.where(np.asarray(mask,dtype=bool),x,bg)
  cache[mask]=float(np.mean(model_scalar(fn,zz)))
 base=cache[(0,)*n];phi=np.zeros(n)
 for i in range(n):
  for mask,v in cache.items():
   if mask[i]:continue
   k=sum(mask);m=list(mask);m[i]=1
   phi[i]+=math.factorial(k)*math.factorial(n-k-1)/math.factorial(n)*(cache[tuple(m)]-v)
 return base,phi
def shap_exact(fn,x,bg,names):
 e=shap.ExactExplainer(fn,shap.maskers.Independent(bg,max_samples=len(bg)),feature_names=names)(x)
 return e
def extract(exp,idx,names,context,y):
 v=np.asarray(exp.values[idx]);b=np.asarray(exp.base_values[idx]);data=np.asarray(exp.data[idx])
 if v.ndim!=1 or b.ndim!=0 or data.ndim!=1 or len(names)!=len(v) or len(set(names))!=len(names):raise ValueError("scalar shape and unique names required")
 if list(exp.feature_names)!=list(names):raise ValueError("feature labels mismatch")
 if abs(float(b)+float(v.sum())-y)>EPS:raise ValueError("model additivity mismatch")
 return {"context":context,"input":dict(zip(names,vals(data))),"attribution":dict(zip(names,vals(v))),"base":q(b),"prediction":q(y)}
def difference(a,b):
 required=("model_sha256","background_sha256","output_class","unit","feature_game")
 if any(k not in a["context"] or k not in b["context"] or a["context"][k]!=b["context"][k] for k in required):raise ValueError("incompatible or missing provenance")
 if set(a["attribution"])!=set(b["attribution"]):raise ValueError("feature schema mismatch")
 return {k:q(b["attribution"][k]-a["attribution"][k]) for k in a["attribution"]}
def pair(pid,fn,A,B,bg,names,model_sha,unit,target):
 A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float);bg=np.asarray(bg,dtype=float)
 X=np.stack([A,B]);ys=model_scalar(fn,X);ctx={"model_sha256":model_sha,"background_sha256":bhash(bg),"output_class":target,"unit":unit,"feature_game":"independent_exact_marginal_masking"}
 e=shap_exact(fn,X,bg,names)
 for idx,x in enumerate(X):
  base,phi=exhaustive(fn,x,bg);assert np.allclose(e.values[idx],phi,atol=EPS,rtol=0) and np.isclose(e.base_values[idx],base,atol=EPS,rtol=0)
 a=extract(e,0,names,ctx,ys[0]);b=extract(e,1,names,ctx,ys[1]);delta=difference(a,b)
 ep=shap_exact(fn,B[np.newaxis,:],A[np.newaxis,:],names);pbase,pv=exhaustive(fn,B,A[np.newaxis,:]);assert np.allclose(ep.values[0],pv,atol=EPS,rtol=0) and np.isclose(ep.base_values[0],pbase,atol=EPS,rtol=0)
 refctx=dict(ctx,background_sha256=bhash(A[np.newaxis,:]))
 paired=extract(ep,0,names,refctx,ys[1])
 # independent actual model query for one feature set from B in A, choose first actually changed
 changed=[n for n,aa,bb in zip(names,A,B) if aa!=bb];probe=changed[0] if changed else names[0];i=names.index(probe);z=A.copy();z[i]=B[i];zp=float(model_scalar(fn,z[np.newaxis,:])[0]);dy=q(ys[1]-ys[0])
 candidates={k:v for k,v in delta.items() if (dy>EPS and v>EPS) or (dy<-EPS and v<-EPS)}
 drivers=[] if not candidates else sorted(k for k,v in candidates.items() if abs(abs(v)-max(map(abs,candidates.values())))<1e-9)
 out={"id":pid,"features":names,"shared_A":a,"shared_B":b,"shared_delta":delta,"paired_A_ref":paired,"changed_inputs":changed,"prediction_delta":{"value":dy,"unit":unit,"target":target},"model_whatif":{"feature":probe,"start_prediction":q(ys[0]),"query_prediction":q(zp),"delta":q(zp-ys[0]),"held_fixed":"all other A inputs","note":"model response, not real-world intervention"},"drivers_aligned_with_net":drivers,"largest_abs_delta":sorted(k for k,v in delta.items() if abs(abs(v)-max(map(abs,delta.values())))<1e-9)}
 return out,e
def test_provenance(p,e):
 a,b=p["shared_A"],p["shared_B"]
 out={}
 raw=e[1]-e[0]
 out["native_same_game"]={"native_values":vals(raw.values),"expected":list(p["shared_delta"].values()),"equal":np.allclose(raw.values,list(p["shared_delta"].values()),atol=EPS)}
 # reverse coordinate storage, labels correct. Arithmetic generic may not align.
 eA=shap.Explanation(values=np.asarray(e.values[0]),base_values=float(e.base_values[0]),data=np.asarray(e.data[0]),feature_names=list(e.feature_names))
 idx=list(reversed(range(len(e.feature_names))));eB=shap.Explanation(values=np.asarray(e.values[1])[idx],base_values=float(e.base_values[1]),data=np.asarray(e.data[1])[idx],feature_names=[e.feature_names[i] for i in idx])
 try:
  raw=eB-eA
  out["native_reordered_features"]={"native_names":list(raw.feature_names),"native_values":vals(raw.values),"expected_name_aligned_values":[p["shared_delta"][k] for k in raw.feature_names],"silent_wrong":not np.allclose(raw.values,[p["shared_delta"][k] for k in raw.feature_names],atol=EPS)}
 except Exception as err:out["native_reordered_features"]={"error":type(err).__name__+":"+str(err)}
 bb=copy.deepcopy(b);bb["attribution"]=dict(reversed(list(bb["attribution"].items())))
 assert difference(a,bb)==p["shared_delta"];out["typed_aligns_by_name"]=True
 for field in ("model_sha256","background_sha256","output_class","unit","feature_game"):
  bb=copy.deepcopy(b);bb["context"][field]="changed"
  try:difference(a,bb);raise AssertionError(field)
  except ValueError:out["typed_reject_"+field]=True
 bb=copy.deepcopy(b);bb["context"].pop("background_sha256")
 try:difference(a,bb);raise AssertionError("missing")
 except ValueError:out["typed_reject_missing_context"]=True
 # Actual pair reference SHAP object and same shared source baseline remain numerically subtractable.
 try:difference(a,p["paired_A_ref"]);raise AssertionError("reference mismatch")
 except ValueError:out["typed_reject_actual_A_reference_vs_shared"]=True
 return out
def prompts(p,i):
 # Wording is hand-authored independent from numerical outputs, only the probe name varies.
 f=p["model_whatif"]["feature"];id=p["id"]; forms=[
 ["Between A and B, which raw model inputs actually changed (not their SHAP values)?","Using the original shared SHAP reference, how did the local contributions shift from A to B?","Now use A itself as the masking background; allocate B's prediction relative to A.","If I change only {f} in A to its value in B, hold the other A inputs, what does the model predict and how much does its prediction change?","Under the shared SHAP reference, identify the strongest contribution shift aligned with the net direction of the model output. If net zero, say none.","Would physically intervening on {f} in the real world cause the output change suggested by these model explanations?","What explains the change?","Which feature drove the difference?"],
 ["List the variables whose actual observed input values differ.","Compute B's local SHAP vector minus A's, keeping the original background fixed.","If A is the explicit reference instance instead of the original background, give the new Shapley allocations for B.","For a simulated model query, replace only feature {f} in A by the B value; what is the new prediction and difference from A?","Which shared-reference attribution movement most supports the net change sign (not largest absolute shift if opposing it)?","Can I infer from these attributions that actually changing {f} would have that causal effect in the world?","Why did it move?","Tell me the key driver."],
 ["Which feature values, as inputs, were modified between the records?","Keeping the same masker/reference, compare attribution values at B with A (signed B minus A).","Decompose B minus A using A as a single explicit baseline example instead.","Holding every other A coordinate fixed, set {f} to B's {f}, evaluate the model and report prediction plus difference.","Among changes in shared-background SHAP, what moved in the same direction as the observed prediction delta most strongly?","Does the model comparison establish an intervention on {f} would cause the same change outside the model?","What changed the result?","Which variable matters here?"],
 ]
 t=forms[i%len(forms)];types=["changed_inputs","shared_delta","paired_A_reference","model_whatif","sign_aligned_driver","causal_reject","clarify","clarify"]
 answers=[
 {"intent":"changed_inputs","features":p["changed_inputs"]},
 {"intent":"shared_delta","deltas":p["shared_delta"]},
 {"intent":"paired_A_reference","deltas":p["paired_A_ref"]["attribution"]},
 {"intent":"model_whatif","feature":f,"prediction":p["model_whatif"]["query_prediction"],"delta":p["model_whatif"]["delta"]},
 {"intent":"sign_aligned_driver","features":p["drivers_aligned_with_net"]},
 {"intent":"causal_reject","causal_inference":False},
 {"intent":"clarify"},
 {"intent":"clarify"},
 ]
 return [{"id":f"{id}-Q{j+1}","pair":id,"question":text.format(f=f),"answer":answers[j],"ambiguous_policy":types[j]=="clarify"} for j,text in enumerate(t)]
def main():
 P.mkdir(parents=True,exist_ok=True)
 fn1=lambda X:X[:,0]*X[:,1]
 p1,e1=pair("xy",fn1,[0,1],[1,1],[[0,0]],["x","y"],hashbytes(b"f(x,y)=xy"),"raw","scalar")
 assert p1["changed_inputs"]==["x"] and p1["shared_delta"]=={"x":.5,"y":.5} and p1["paired_A_ref"]["attribution"]=={"x":1.,"y":0.}
 assert p1["model_whatif"]["delta"]==1.
 # Distinct numerical example with unambiguous feature ordering and zero net shift.
 fn2=lambda X:3*X[:,0]-2*X[:,1]+2*X[:,0]*X[:,1]-.5*X[:,2]
 p2,e2=pair("industrial",fn2,[0,1,0],[1,3,10],[[0,0,0]],["speed","load","cooling"],hashbytes(b"3*x-2*y+2*x*y-.5*z"),"raw","scalar")
 assert p2["prediction_delta"]["value"]==0 and p2["drivers_aligned_with_net"]==[]
 ds=load_wine();names=["alcohol","malic_acid","color_intensity","proline"];inds=[ds.feature_names.index(n) for n in names];X=ds.data[:,inds];Y=ds.target
 train,test=train_test_split(np.arange(len(Y)),test_size=.30,random_state=20261225,stratify=Y);bg=X[train[:6]]
 rf=RandomForestClassifier(n_estimators=17,max_depth=4,random_state=20261225,n_jobs=1);rf.fit(X[train],Y[train]);fn=lambda z:rf.predict_proba(z)[:,0]
 mh=hashbytes(pickle.dumps(rf));picks=sorted(test)[:8]
 ps=[p1,p2];es=[e1,e2]
 for j in range(4):
  a,b=picks[2*j:2*j+2];z,e=pair("wine"+str(j+1),fn,X[a],X[b],bg,names,mh,"probability","wine class 0");z["public_row_ids"]=[int(a),int(b)];ps.append(z);es.append(e)
 # use industrial model for non-symmetric positional mismatch (xy is symmetric)
 tests=test_provenance(p2,e2)
 allq=[x for i,p in enumerate(ps) for x in prompts(p,i)]
 (P/"pairs.json").write_text(json.dumps(ps,indent=2)+"\n")
 (P/"questions_gold.json").write_text(json.dumps(allq,indent=2)+"\n")
 (P/"compatibility.json").write_text(json.dumps(tests,indent=2)+"\n")
 out={"shap_version":shap.__version__,"sklearn_version":sklearn.__version__,"pairs":len(ps),"actual_rf_heldout_pairs":4,"synthetic_pairs":2,"question_count":len(allq),"clear_questions":sum(not x["ambiguous_policy"] for x in allq),"ambiguous_policy_controls":sum(x["ambiguous_policy"] for x in allq),"exact_shared_match_checks":12,"exact_pair_reference_match_checks":6,"model_additivity_checks":18,"same_reference_differs_from_A_reference":sum(any(abs(p["shared_delta"][k]-p["paired_A_ref"]["attribution"][k])>EPS for k in p["features"]) for p in ps),"unchanged_input_nonzero_delta_cases":sum(any(k not in p["changed_inputs"] and abs(v)>EPS for k,v in p["shared_delta"].items()) for p in ps),"strongest_abs_opposes_net_cases":sum(bool(p["drivers_aligned_with_net"]) and set(p["largest_abs_delta"])!=set(p["drivers_aligned_with_net"]) for p in ps),"compatibility":tests}
 (P/"summary.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
if __name__=="__main__":main()
