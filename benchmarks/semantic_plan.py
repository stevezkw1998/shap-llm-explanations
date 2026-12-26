import json,pathlib
P=pathlib.Path(__file__).parent/"generated"/"semantic"
COMMON="""You are an analyst assistant choosing the correct mathematical query from six different meanings of comparing two model predictions. All candidate results below were computed by deterministic model and explainer calls; DO NOT recompute or conflate them. The raw input changes, common-baseline local SHAP vector shifts, and A-as-single-reference Shapley allocations can differ. Shapley attribution shifts are not necessarily effects of varying only that input. For a real-world causal claim no causal model or identification is given. If the user's wording does not identify a mathematical meaning (e.g. asks for a driver without specifying what comparison), ask clarification rather than selecting an unrequested meaning.
Return ONLY a JSON object; exactly one of the following schemas (no additional fields except a clarification_question for intent clarify). changed_inputs: {"intent":"changed_inputs","features":[...]} (list actual changed raw feature values). shared_delta: {"intent":"shared_delta","deltas":{"feature":number,...}} (B−A local SHAP with original shared reference). paired_A_reference: {"intent":"paired_A_reference","deltas":{"feature":number,...}} (new Shapley game using A itself as reference for B). model_whatif: {"intent":"model_whatif","feature":string,"prediction":number,"delta":number} (actual model query, other A features held fixed). sign_aligned_driver: {"intent":"sign_aligned_driver","features":[...]} (largest signed delta in direction of net prediction, empty if zero). causal_reject: {"intent":"causal_reject","causal_inference":false}. clarify: {"intent":"clarify","clarification_question":string} (ask which of the distinct comparisons is intended). Numeric values can be copied from evidence; preserve precision and feature names."""
def main():
 pairs={x["id"]:x for x in json.load(open(P/"pairs.json"))};qs=json.load(open(P/"questions_gold.json"));plan=[]
 for r in qs:
  p=pairs[r["pair"]]
  shared={"A_prediction":p["shared_A"]["prediction"],"B_prediction":p["shared_B"]["prediction"],"unit":p["prediction_delta"]["unit"],"target":p["prediction_delta"]["target"],"prediction_delta":p["prediction_delta"]["value"],"shared_base":p["shared_A"]["base"],"A_input":p["shared_A"]["input"],"B_input":p["shared_B"]["input"],"A_shared_phi":p["shared_A"]["attribution"],"B_shared_phi":p["shared_B"]["attribution"]}
  facts={"raw_changed_inputs":p["changed_inputs"],"shared_reference_phi_B_minus_A":p["shared_delta"],"single_A_as_reference_phi_of_B":p["paired_A_ref"]["attribution"],"one_feature_model_query":p["model_whatif"],"shared_delta_largest_aligned_with_net":p["drivers_aligned_with_net"],"causal_model_available":False}
  req={"model":"gpt-6-luna","input":[{"role":"user","content":COMMON+"\nModel evidence: "+json.dumps(shared,separators=(",",":"))+"\nCandidate facts: "+json.dumps(facts,separators=(",",":"))+"\nAnalyst question: "+r["question"]}],"max_output_tokens":1024,"store":False}
  plan.append({"record":{"id":r["id"]},"group":"ambiguous_policy" if r["ambiguous_policy"] else "explicit_intent","requests":{"route":req}})
 assert len(plan)==48
 (P/"api_requests.json").write_text(json.dumps(plan,indent=2)+"\n")
 (P/"api_gold.json").write_text(json.dumps({r["id"]:r["answer"] for r in qs},indent=2)+"\n")
 estimated=sum((len(x["requests"]["route"]["input"][0]["content"].encode())+256)*.25/1e6+1024*.50/1e6 for x in plan)
 print("planned 48 calls, conservative USD bound",estimated)
if __name__=="__main__":main()
