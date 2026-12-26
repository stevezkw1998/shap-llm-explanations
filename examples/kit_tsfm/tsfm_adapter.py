"""Private pilot: bridge the named horizon vector + full coalition schema to companion."""
import math
from datetime import datetime, timedelta
from itertools import combinations
from types import SimpleNamespace
from shap_adapter import from_shap_explanation
from shap_local_v2 import describe_v2

ATOL=1e-6
RTOL=1e-9

def close(a,b):
    return math.isclose(a,b,abs_tol=ATOL,rel_tol=RTOL)
def require(b,msg):
    if not b:raise ValueError(msg)
def finite_vector(v,h):
    require(isinstance(v,(list,tuple)) and len(v)==h,'incomplete or malformed horizon vector')
    out=[]
    for x in v:
        require(type(x) in (int,float) and math.isfinite(x),'nonfinite horizon value')
        out.append(float(x))
    return out
def timestamp(t):
    require(isinstance(t,str),'timestamp must be ISO string')
    try:return datetime.fromisoformat(t)
    except ValueError as exc:raise ValueError('invalid ISO timestamp') from exc
def all_subsets(n):
    return tuple(tuple(s) for k in range(n+1) for s in combinations(range(n),k))
def validate_context(ctx,expected):
    # Independent expected context supplied by caller, not copied from explanation output.
    require(ctx==expected,'forecast origin, horizon, group, unit, model, or provenance mismatch')
    require(ctx['clock']=='source-naive recorded clock','unsupported clock convention in pilot')
    origin=timestamp(ctx['origin']);require(origin.tzinfo is None,'incompatible clock')
    require(type(ctx['horizon']) is int and 0<ctx['horizon']<=168,'invalid horizon')
    require(type(ctx['step_minutes']) is int and ctx['step_minutes']>0,'invalid resolution')
    require(isinstance(ctx['target'],str) and ctx['target'] and ctx['physical_unit']=='Wh per hour' and ctx['step_minutes']==60,'invalid target/physical unit/resolution')
    require(ctx['forecast_statistic'] in ('Ridge direct point forecast','Chronos-2 predict_df predictions column'), 'unsupported or missing forecast statistic')
    h=ctx['horizon'];step=timedelta(minutes=ctx['step_minutes'])
    require([timestamp(t) for t in ctx['forecast_times']]==[origin+i*step for i in range(h)],'forecast timestamps not ordered/consecutive from origin')
    source_max=timestamp(ctx['source_target_max_timestamp'])
    require(source_max<origin,'future target source at/after forecast origin')
    require(source_max==origin-step,'target history not ending immediately before origin')
    training=ctx['training_scope']
    if training=='local_chronological_fit':
        require(timestamp(ctx['fit_max_timestamp'])<origin,'training or fitted preprocessing crosses forecast origin')
    elif training=='pretrained_no_local_fit_unverified_training_cutoff':
        require(ctx['fit_max_timestamp'] is None,'pretraining chronology is not independently verified')
    else:
        raise ValueError('unknown training scope')
    groups=ctx['groups'];require(isinstance(groups,list) and len(groups)>=1 and len(groups)<=9,'invalid group count')
    names=[g['name'] for g in groups]
    require(all(isinstance(n,str) and n.strip() for n in names) and len(set(names))==len(names),'invalid or duplicate group names')
    history=[]
    for g in groups:
        kind=g['kind'];require(kind in ('history','known_future_calendar'),'unsupported covariate availability kind')
        if kind=='history':
            start,end=timestamp(g['start']),timestamp(g['end_exclusive'])
            require(start<end<=origin,'past target group crosses origin')
            history.append((start,end))
        else:
            require(g['availability']=='deterministic_calendar' and timestamp(g['available_at'])<=origin,'known-future covariate is not certified as-of origin')
            require(g['columns']==['hour_sin','hour_cos'],'unexpected calendar identity')
    require(history and sorted(history)==history and history[-1][1]==origin,'history groups incomplete or unordered')
    require(all(history[i][1]==history[i+1][0] for i in range(len(history)-1)),'history windows gap or overlap')
    require(history[0][0]==timestamp(ctx['history_start']),'incorrect context start')
    require(all((end-start)%step==timedelta(0) for start,end in history),'history not aligned')
    return origin,h,names
def independent_shap(coalitions,n,h):
    # Independent Möbius transform then distribute each dividend symmetrically.
    # Deliberately not the upstream weighted marginal loop.
    d={}
    for s in all_subsets(n):
        vals=coalitions[s]
        d[s]=[math.fsum([vals[i]]+[-a[i] for t,a in d.items() if set(t).issubset(s)]) for i in range(h)]
    return [[math.fsum(value[i]/len(s) for s,value in d.items() if j in s)
             for i in range(h)] for j in range(n)]
def adapt(ex,expected,independent_full,independent_base):
    """Fail closed using a trusted external context and independently queried native endpoints."""
    _,h,names=validate_context(ex['context'],expected)
    n=len(names)
    require(ex.get('date')==expected['origin'],'forecast origin mismatch')
    require(ex.get('forecast_times')==expected['forecast_times'],'forecast horizon identity mismatch')
    native=finite_vector(independent_full,h);empty=finite_vector(independent_base,h)
    pred=finite_vector(ex['prediction'],h);base=finite_vector(ex['base'],h)
    require(all(close(x,y) for x,y in zip(native,pred)),'independent native prediction mismatch')
    require(all(close(x,y) for x,y in zip(empty,base)),'independent baseline mismatch')
    require(isinstance(ex['shap_values'],dict) and list(ex['shap_values'])==names,'feature group names/order mismatch')
    attr={k:finite_vector(v,h) for k,v in ex['shap_values'].items()}
    require(isinstance(ex['predictions'],dict) and set(ex['predictions'])==set(all_subsets(n)),'incomplete or malformed coalition set')
    c={key:finite_vector(value,h) for key,value in ex['predictions'].items()}
    require(all(close(x,y) for x,y in zip(c[()],empty)) and all(close(x,y) for x,y in zip(c[tuple(range(n))],native)),'coalition endpoints mismatch independent values')
    gold=independent_shap(c,n,h)
    require(all(close(attr[name][i],gold[j][i]) for j,name in enumerate(names) for i in range(h)),'group-specific contribution inconsistent with coalition oracle')
    rows=[]
    for i,when in enumerate(expected['forecast_times']):
        require(close(math.fsum([base[i]]+[attr[k][i] for k in names]),native[i]),'nonadditive forecast record')
        ns=SimpleNamespace(feature_names=names,values=[[attr[k][i] for k in names]],base_values=[base[i]])
        a=from_shap_explanation(ns,native_prediction=native[i],feature_ids=names,
            row_id=f"{expected['origin']}:{i}",target_id=f"{expected['target']}:{when}:{expected['physical_unit']}:{expected['forecast_statistic']}",
            unit='raw',model_sha256=expected['model_sha256'],reference_sha256=expected['reference_sha256'],
            explainer=expected['explainer'],reference_semantics='past mean for no-history coalition; masked history and declared future calendar game',
            include_inputs=False,abs_tol=ATOL,rel_tol=RTOL)
        desc=describe_v2(a.to_local_v2_snapshot())
        rows.append({'forecast_timestamp':when,'forecast_origin':expected['origin'],'horizon_index':i,'physical_unit':expected['physical_unit'],'forecast_statistic':expected['forecast_statistic'],
                    'local_v2':desc,'narrative':f"Forecast {when} ({expected['forecast_statistic']}): {native[i]:.10g} {expected['physical_unit']}; coalition baseline {base[i]:.10g} {expected['physical_unit']}. " +
                    ' '.join(f"{c['feature']}: contribution {c['value']:+.10g} {expected['physical_unit']}, {c['direction']}, magnitude rank {c['rank']}." for c in desc['claims']) +
                    ' Group attribution contributions relative to recorded coalition baseline, not causal effects. Native numeric residual and tolerance are retained in the v2 receipt; operational covariate availability requires independent source verification.'})
    return rows

def normalize_upstream_record(record, observed_context, observed_forecast_times):
    """Normalize trusted in-memory native KIT dict (NumPy arrays accepted).

    Never unpickle a file. Raw ground_truth/context_df/future_df are intentionally
    excluded. Independently verified observed timestamps and provenance are
    supplied by caller; adapter compares them with a separate expected contract.
    """
    require(isinstance(record,dict),'native record must be a dict')
    def numeric_array(v):
        if hasattr(v,'tolist'):v=v.tolist()
        require(isinstance(v,(list,tuple)),'expected one-dimensional native array')
        return list(v)
    predmap=record['predictions']
    require(isinstance(predmap,dict) and all(type(k) is tuple and all(type(i) is int for i in k) for k in predmap),'invalid native coalition keys')
    return {'date':timestamp(record['date']).isoformat(),'forecast_times':list(observed_forecast_times),
            'context':dict(observed_context),'prediction':numeric_array(record['prediction']),
            'base':numeric_array(record['base']),
            'predictions':{k:numeric_array(v) for k,v in predmap.items()},
            'shap_values':{k:numeric_array(v) for k,v in record['shap_values'].items()}}
