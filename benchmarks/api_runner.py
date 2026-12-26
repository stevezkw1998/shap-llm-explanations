"""Optional real API replay. Dry run by default; explicit confirmation and cap required.
Never stores keys, provider request IDs, or raw response envelopes. No automatic retries."""
import argparse,json,os,pathlib,urllib.request,urllib.error,time,decimal,hashlib
D=decimal.Decimal
URL="https://api.openai.com/v1/responses"
MODEL="gpt-6-luna"
MAX_JOBS=120
MAX_PROMPT_BYTES=16384
REQUEST_KEYS={"model","input","max_output_tokens","store"}
def validate_plan(plan,cap=None):
 # Only the generated one-message benchmark request schema is supported.
 # Extra messages, tools, service tiers, or unknown parameters could invalidate
 # the cost reserve and are deliberately refused before key access.
 if cap is not None and (type(cap) is not int or cap not in (1024,4096)):raise ValueError("invalid cap override")
 if not isinstance(plan,list) or not 1<=len(plan)<=MAX_JOBS:raise ValueError("plan must have 1–120 rows")
 jobs=[]; seen=set()
 for row in plan:
  if not isinstance(row,dict) or set(row)!={"group","record","requests"}:raise ValueError("invalid plan row fields")
  if not isinstance(row["group"],str) or not row["group"]:raise ValueError("invalid group")
  record=row["record"]
  if not isinstance(record,dict) or set(record)!={"id"} or not isinstance(record["id"],str) or not record["id"]:raise ValueError("invalid record id")
  reqs=row["requests"]
  if not isinstance(reqs,dict) or set(reqs) not in ({"raw","ledger"},{"route"}):raise ValueError("unexpected request arms")
  for arm,body in reqs.items():
   if not isinstance(body,dict) or set(body)!=REQUEST_KEYS:raise ValueError("unsupported request fields")
   if body["model"]!=MODEL or body["store"] is not False:raise ValueError("unexpected model or response storage")
   inp=body["input"]
   if not isinstance(inp,list) or len(inp)!=1 or not isinstance(inp[0],dict) or set(inp[0])!={"role","content"} or inp[0]["role"]!="user" or not isinstance(inp[0]["content"],str) or not inp[0]["content"]:raise ValueError("one nonempty plain-text user message required")
   if len(inp[0]["content"].encode("utf-8"))>MAX_PROMPT_BYTES:raise ValueError("prompt exceeds bounded short-context byte length")
   if type(body["max_output_tokens"]) is not int or not 1<=body["max_output_tokens"]<=4096:raise ValueError("invalid cap")
   if cap is not None:body=dict(body,max_output_tokens=cap)
   ident=(row["group"],record["id"],arm)
   if ident in seen:raise ValueError("duplicate benchmark job")
   seen.add(ident);jobs.append((*ident,body))
 if len(jobs)>MAX_JOBS:raise ValueError("plan exceeds 120 requests")
 return jobs

def unique_json(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError("duplicate JSON field")
  d[k]=v
 return d

def validate_budget(budget,bound):
 return budget.is_finite() and D(0)<budget<=D(1) and bound<=budget

class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
def max_estimate(body):
 # Worst short-context input rate (12h cache write), UTF-8 byte count + overhead allowance.
 n=len(body["input"][0]["content"].encode())+256
 return (D(n)*D(".25")+D(body["max_output_tokens"])*D(".50"))/D(1_000_000)
def actual_price(u):
 d=u.get("input_tokens_details",{});cached=d.get("cached_tokens",0);writes=d.get("cache_write_tokens",0);wd=d.get("cache_write_tokens_details",{})
 w30=wd.get("ttl_30m_tokens",0);w12=wd.get("ttl_12h_tokens",0)
 if any(type(n) is not int or n<0 for n in (u.get("input_tokens"),u.get("output_tokens"),cached,writes,w30,w12)):raise ValueError("invalid usage counts")
 if w30+w12!=writes:raise ValueError("unknown cache accounting")
 ordinary=u["input_tokens"]-cached-writes
 if ordinary<0:raise ValueError("input accounting")
 return (D(ordinary)*D(".10")+D(cached)*D(".01")+D(w30)*D(".125")+D(w12)*D(".25")+D(u["output_tokens"])*D(".50"))/D(1_000_000)
def send(body,key):
 t=time.monotonic()
 req=urllib.request.Request(URL,data=json.dumps(body).encode(),headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"},method="POST")
 # Disallow redirects; never expose HTTP error body or exception text which might include headers.
 with urllib.request.build_opener(NoRedirect).open(req,timeout=120) as response:
  raw=response.read();j=json.loads(raw)
 if j.get("model")!=MODEL:raise ValueError("unexpected model")
 u=j.get("usage")
 if not isinstance(u,dict):raise ValueError("missing usage")
 if type(u.get("output_tokens")) is not int or u["output_tokens"]>body["max_output_tokens"]:raise ValueError("unexpected output usage")
 text="".join(c.get("text","") for item in j.get("output",[]) if item.get("type")=="message" for c in item.get("content",[]) if c.get("type")=="output_text")
 return {"model":MODEL,"response_status":j.get("status"),"usage":u,"elapsed_seconds":round(time.monotonic()-t,3),"text":text,"estimated_cost_usd":str(actual_price(u)),"response_content_sha256":hashlib.sha256(text.encode()).hexdigest()}
def main():
 p=argparse.ArgumentParser();p.add_argument("--plan",required=True,type=pathlib.Path);p.add_argument("--output",type=pathlib.Path);p.add_argument("--cap",type=int,choices=(1024,4096));p.add_argument("--execute",action="store_true");p.add_argument("--budget-usd",type=D,default=D(0));a=p.parse_args()
 try:jobs=validate_plan(json.loads(a.plan.read_text(),object_pairs_hook=unique_json),a.cap)
 except (ValueError,TypeError,OSError) as e:raise SystemExit("Invalid benchmark plan: "+str(e)) from None
 bound=sum((max_estimate(body) for _,_,_,body in jobs),D(0))
 print("calls:",len(jobs),"conservative estimate USD:",str(bound),"mode:","EXECUTE" if a.execute else "DRY RUN (no requests or key access)")
 if not a.execute:return
 if not validate_budget(a.budget_usd,bound):raise SystemExit("Execution requires explicit positive --budget-usd <= 1, covering conservative estimate.")
 if a.output is None or a.output.exists():raise SystemExit("Provide a new --output path (no implicit overwrite/resume).")
 generated=pathlib.Path(__file__).resolve().parent/"generated"
 if not a.output.resolve().is_relative_to(generated):raise SystemExit("Output must be a new path inside gitignored benchmarks/generated/.")
 key=os.getenv("OPENAI_API_KEY")
 if not key:raise SystemExit("Existing OPENAI_API_KEY required; do not paste a key into source or CLI.")
 spent=D(0)
 with a.output.open("x") as f:
  for group,id,arm,body in jobs:
   reserve=max_estimate(body)
   if spent+reserve>a.budget_usd:raise SystemExit("Budget reserve reached.")
   try:r=send(body,key)
   except Exception as e:
    # A failed/unknown request may be billable. Reserve conservatively and stop permanently.
    r={"error":type(e).__name__,"status":getattr(e,"code",None),"reserved_estimate_usd":str(reserve)}
    f.write(json.dumps({"group":group,"id":id,"arm":arm,**r})+"\n");f.flush()
    raise SystemExit("Request failed; no retry. Inspect local sanitized result.")
   spent+=D(r["estimated_cost_usd"]);f.write(json.dumps({"group":group,"id":id,"arm":arm,**r},ensure_ascii=False)+"\n");f.flush()
   print(id,arm,r["response_status"],"estimated USD total",str(spent))
   if spent>a.budget_usd:raise SystemExit("Reported usage exceeded budget estimate; stopped. No further calls.")
if __name__=="__main__":main()
