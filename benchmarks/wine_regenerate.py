"""Regenerate only the public Wine Quality red holdout, no other datasets/downloads."""
import argparse,io,zipfile,hashlib,json,pathlib,pickle
import numpy as np,pandas as pd,shap
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier,DMatrix
ROOT=pathlib.Path(__file__).parent
OUT=ROOT/"generated"/"contrastive"
def digest(b):return hashlib.sha256(b).hexdigest()
def check(a,b,name):
 if not np.allclose(a,b,rtol=2e-5,atol=2e-5):raise ValueError(name)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--wine-archive",required=True,type=pathlib.Path);a=ap.parse_args()
 m=json.loads((ROOT/"wine_holdout_indices.json").read_text());archive=a.wine_archive.read_bytes()
 if digest(archive)!=m["archive_sha256"]:raise ValueError("Archive SHA256 differs from frozen public UCI archive; do not silently change benchmark.")
 with zipfile.ZipFile(io.BytesIO(archive)) as z:d=pd.read_csv(io.BytesIO(z.read("winequality-red.csv")),sep=";")
 X=d.drop(columns="quality");X.columns=[str(c).replace("[","_").replace("]","_").replace("<","_") for c in X.columns]
 y=np.asarray(np.where(d.quality<=5,0,np.where(d.quality==6,1,2)));labels=["quality_le_5","quality_6","quality_ge_7"]
 train,test=train_test_split(np.arange(len(X)),test_size=.2,stratify=y,random_state=412);picks=np.asarray(m["holdout_indices"])
 assert len(train)==m["expected_train_n"] and len(test)==m["expected_test_n"] and len(set(picks))==64 and not set(picks)&set(train) and set(picks)<=set(test)
 Xtr=X.iloc[train];Xq=X.iloc[picks].copy()
 xgb=XGBClassifier(n_estimators=48,max_depth=3,random_state=412,n_jobs=1,objective="multi:softprob",num_class=3).fit(Xtr,y[train])
 rf=RandomForestClassifier(n_estimators=48,max_depth=5,random_state=412,n_jobs=1).fit(Xtr,y[train])
 xb=xgb.get_booster();m=DMatrix(Xq);mg=xb.predict(m,output_margin=True);prob=xgb.predict_proba(Xq);native=xb.predict(m,pred_contribs=True)
 exp=shap.TreeExplainer(xgb,feature_perturbation="tree_path_dependent",model_output="raw");v=np.asarray(exp.shap_values(Xq));b=np.asarray(exp.expected_value)
 check(np.transpose(native[:,:,:-1],(0,2,1)),v,"native XGB SHAP");check(v.sum(1)+b[None,:],mg,"XGB additivity");check(softmax(mg,axis=1),prob,"XGB unit")
 ex=shap.TreeExplainer(rf,feature_perturbation="tree_path_dependent",model_output="raw");rv=np.asarray(ex.shap_values(Xq));rb=np.asarray(ex.expected_value);rp=rf.predict_proba(Xq);check(rv.sum(1)+rb[None,:],rp,"RF probability additivity")
 modes=[("xgb_raw",digest(bytes(xb.save_raw(raw_format="json"))),"raw",v,b,mg,prob),("rf_probability",digest(pickle.dumps(rf,protocol=5)),"probability",rv,rb,rp,rp)]
 rows=[]
 for i,idx in enumerate(picks):
  for mode,mh,unit,vals,bases,preds,probs in modes:
   rec={str(c):{"attrs":{n:float(z) for n,z in zip(X.columns,vals[i,:,c])},"base":float(bases[c]),"output":float(preds[i,c]),"label":labels[c]} for c in range(3)}
   rows.append({"id":f"wine:{idx}","domain":"wine","mode":mode,"model_sha256":mh,"unit":unit,"classes":rec})
 OUT.mkdir(parents=True,exist_ok=True);(OUT/"wine_gold.json").write_text(json.dumps(rows,indent=2)+"\n")
 print("verified 64 held-out Wine Quality rows × two models × three coordinates:",len(rows),"record rows")
if __name__=="__main__":main()
