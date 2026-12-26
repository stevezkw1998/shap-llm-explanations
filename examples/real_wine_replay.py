"""Optional deterministic model-backed smoke test, CPU only, no LLM.
Public non-personal Wine recognition data (UCI CC BY 4.0) via sklearn bundle.
Requires requirements-replay.txt in an isolated environment; no network at runtime.
"""
import hashlib
import itertools
import json
import pickle
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import shap
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from contrastive_delta import contrast_document
from provenance_drift import compare_document


def digest_bytes(b): return hashlib.sha256(b).hexdigest()
def digest_rows(ids,X): return digest_bytes(json.dumps({'ids':ids.tolist(),'rows':X[ids].tolist()},sort_keys=True,allow_nan=False,separators=(',',':')).encode())

def main():
    data=load_wine(); X=data.data; y=(data.target==0).astype(int); names=list(data.feature_names)
    train,holdout=train_test_split(np.arange(len(X)),train_size=.65,random_state=913,stratify=y)
    assert not set(train)&set(holdout)
    median=np.median(X[train,0]); held_median=np.median(X[holdout,0]);
    ref=[np.asarray(sorted(train[X[train,0]<=median])[:32]),np.asarray(sorted(train[X[train,0]>median])[:32])]
    ev=[np.asarray(sorted(holdout[X[holdout,0]<=held_median])[:20]),np.asarray(sorted(holdout[X[holdout,0]>held_median])[:20])]
    models=[GradientBoostingClassifier(n_estimators=32,max_depth=2+i,random_state=913).fit(X[train],y[train],sample_weight=np.where(X[train,0]>median,1+i,1)) for i in (0,1)]
    mh=[digest_bytes(pickle.dumps(m,protocol=5)) for m in models]; rh=[digest_rows(x,X) for x in ref]; eh=[digest_rows(x,X) for x in ev]
    target='Wine cultivar 1 (binary positive class)'; method='shap.TreeExplainer@'+shap.__version__
    # Fixed-model path-dependent local pair, predetermined held-out rows from both cohorts.
    local=shap.TreeExplainer(models[0],feature_perturbation='tree_path_dependent',model_output='raw'); source_hash=digest_bytes(json.dumps({'train':digest_rows(train,X),'weights':np.ones(len(train)).tolist(),'model':mh[0]},sort_keys=True).encode()); idx=[int(ev[0][0]),int(ev[1][0])]; phi=np.asarray(local.shap_values(X[idx],check_additivity=False)); predictions=models[0].decision_function(X[idx]); base=float(np.ravel(local.expected_value)[0]); localerr=float(np.max(np.abs(phi.sum(1)+base-predictions))); assert localerr<1e-8,localerr
    def local_snapshot(i):
        return {'target_id':target,'model_sha256':mh[0],'reference_sha256':source_hash,'explainer':method,'reference_semantics':'tree_path_dependent','observed_inputs':(dict(zip(names,map(float,X[idx[i]])))),'record':{'unit':'log_odds','base':base,'prediction':float(predictions[i]),'features':[{'name':n,'shap':float(v)} for n,v in zip(names,phi[i])]}}
    contrast=contrast_document({'schema_version':1,'old':local_snapshot(0),'new':local_snapshot(1)});assert contrast['status']=='shared_reference_delta'
    independent=float(predictions[1]-predictions[0]);assert abs(contrast['prediction_delta']-independent)<1e-8
    changes={r['feature']:r['attribution_delta'] for r in contrast['feature_deltas']};assert all(abs(changes[k]-float(phi[1,j]-phi[0,j]))<1e-8 for j,k in enumerate(names));assert 'Not a paired-reference' in contrast['narrative']
    # Triple-factor aggregate replay, interventional method and train-only references.
    contract={'feature_ids':names,'target_id':target,'unit':'log_odds','explainer':method,'reference_semantics':'interventional','metric':'mean_abs_shap'}; snaps={}; maxerr=0
    for a,b,c in itertools.product(range(2),repeat=3):
        explainer=shap.TreeExplainer(models[a],data=X[ref[b]],model_output='raw',feature_perturbation='interventional'); p=np.asarray(explainer.shap_values(X[ev[c]],check_additivity=False)); raw=np.asarray(models[a].decision_function(X[ev[c]])); err=float(np.max(np.abs(p.sum(1)+float(explainer.expected_value)-raw))); maxerr=max(maxerr,err)
        snaps[a+2*b+4*c]={'contract':contract,'model_sha256':mh[a],'reference_sha256':rh[b],'evaluation_sha256':eh[c],'values':list(map(float,np.abs(p).mean(0)))}
    assert maxerr<1e-5
    max_oracle_err=0.
    for mask in range(8):
        subsets=[m for m in range(8) if m&mask==m]; agg=compare_document({'schema_version':1,'old':snaps[0],'new':snaps[mask],'replay':[snaps[m] for m in subsets]});assert agg['status']=='exact_replay' and not agg['causal_diagnosis']
        # Independent inclusion-exclusion polynomial oracle.
        g={m:np.asarray(snaps[m]['values']) for m in subsets}; credit=np.zeros((3,len(names)))
        for m in subsets:
            if not m: continue
            interaction=sum((-1)**(m.bit_count()-s.bit_count())*g[s] for s in subsets if s&m==s)
            for i in range(3):
                if m&(1<<i): credit[i]+=interaction/m.bit_count()
        got=np.asarray([agg['factor_effects'][f] for f in ('model','reference','evaluation')]); max_oracle_err=max(max_oracle_err,float(np.abs(got-credit).max()))
    assert max_oracle_err<1e-10
    print(json.dumps({'contrast_raw_prediction_verified':True,'contrast_additivity_max_error':localerr,'drift_additivity_max_error':maxerr,'drift_oracle_masks':8,'drift_mobius_max_error':max_oracle_err,'data':'UCI Wine (https://doi.org/10.24432/C5PC7J)','scope':'model-backed smoke test, not research benchmark'},indent=2))

if __name__=='__main__':main()
