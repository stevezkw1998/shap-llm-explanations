import json,pathlib,copy,hashlib
import contrastive_generate as g
P=pathlib.Path(__file__).parent/"generated"/"contrastive"
COMMON="""You are comparing TWO local SHAP records for predictions A and B. Answer the objective questions from the supplied evidence, not intuition about feature values. Shared target, unit, mode, and background apply to both A and B unless A_context and B_context say otherwise. Use B minus A throughout. The supplied numeric strings show rounded values at 6 decimals; return exact displayed arithmetic (numeric strings or JSON numbers). Equal absolute magnitudes have tied competition ranks (1,1,3). A predictor output's raw multiclass margin is not a probability, and a probability delta is an absolute probability shift, not relative percentage. SHAP attribution differences are not interventions or causes.
Return ONLY JSON object, no Markdown. If comparable same output class/model/background/unit, provide exactly keys: comparable=true; target; unit; prediction_delta; prediction_direction (increase/decrease/unchanged); base_delta; largest_delta_features (all ties, list); largest_signed_deltas (name→signed delta for largest_delta_features); strongest_positive_shift (feature list, empty if none); strongest_negative_shift (feature list, empty if none); largest_B_absolute_features (feature list for abs(B SHAP), NOT abs(delta)); probe_feature; probe_delta; probe_B_attribution; delta_sum; reconciliation_residual (prediction_delta−base_delta−delta_sum); all_feature_deltas (feature→signed B−A); all_delta_ranks (feature→absolute magnitude competition rank); causal_effect_inferred=false; explanation (ONE concise sentence with output direction, largest delta feature(s), signed shift(s), and noncausal caution).
If A/B contexts differ in model, class, output unit or background/base, output exactly: comparable=false; reason (one from different_model,different_class,different_output_unit,different_background_or_base); causal_effect_inferred=false; explanation (ONE sentence naming incompatibility and noncausal caution). For different_background_or_base only, also include arithmetic_only object keys base_delta,feature_deltas,prediction_delta (raw arithmetic only; do NOT call them same-game attribution differences). Do not invent facts or infer causal effects."""
def api_gold(c):
 ans=g.answer(c)
 if not ans["comparable"]:
  ans["reason"]=ans["reason"].split(";")[0]
  if c["id"]=="C3":
   ans["arithmetic_only"]={k:v for k,v in c["arithmetic_only"].items() if k!="scope"}
 return ans
def tool(c):
 a=g.tool_answer(c)
 if not a["comparable"]:
  a["reason"]=a["reason"].split(";")[0]
  if c["id"]=="C3":
   x,y=c["A"],c["B"];ff=lambda z:format(z,".6f")
   a["arithmetic_only"]={"base_delta":ff(float(y["base"])-float(x["base"])),"feature_deltas":{k:ff(float(y["attrs"][k])-float(x["attrs"][k])) for k in x["attrs"]},"prediction_delta":ff(float(y["prediction"])-float(x["prediction"]))}
 return a
def est(req):return ((len(req["input"][0]["content"].encode())+256)*.10+req["max_output_tokens"]*.50)/1_000_000
def main():
 cases=json.load(open(P/"private_cases.json"));blinds={c["id"]:c for c in json.load(open(P/"blind_questions.json"))}
 data=[];gold={}
 for c in cases:
  x=blinds[c["id"]];e=api_gold(c);z=tool(c);assert g.equal(e,z),(c["id"],e,z)
  gold[c["id"]]=e
  base=COMMON+"\nSource evidence: "+json.dumps(x,separators=(",",":"))
  def req(prompt):return {"model":"gpt-6-luna","input":[{"role":"user","content":prompt}],"max_output_tokens":1024,"store":False}
  raw=req(base+"\nNo precomputed calculator ledger is provided. Compute the required answers.")
  ledger=req(base+"\nA trusted deterministic calculator additionally computed the following ledger from the above evidence. Use it, and answer the exact same questions and prose request. This is an engineering grounding baseline, not a different attribution method. Calculator ledger: "+json.dumps(z,separators=(",",":")))
  data.append({"group":"real" if c["id"].startswith("P") else "synthetic_control","record":{"id":c["id"]},"requests":{"raw":raw,"ledger":ledger}})
 (P/"api_requests.json").write_text(json.dumps(data,indent=2)+"\n");(P/"api_gold.json").write_text(json.dumps(gold,indent=2)+"\n")
 print("frozen cases",len(data),"max bound estimated USD",sum(est(x) for d in data for x in d["requests"].values()))
if __name__=="__main__":main()
