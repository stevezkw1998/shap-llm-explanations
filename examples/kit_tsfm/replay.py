"""Real public time-series on exact KIT aggregation; optional Chronos-2 CPU provider."""
import argparse,ast,copy,hashlib,json,math,time,sys
from pathlib import Path
from datetime import timedelta
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from tsfm_adapter import adapt, close, normalize_upstream_record
D=Path(__file__).resolve().parent
SOURCE_SHA='b9d93b8a592b9a4b794b6e1a2575eecf2fb1cef7feba4dd296e01c3e78ca17fe'
DATA_SHA='2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a'
def h(b):return hashlib.sha256(b).hexdigest()
def iso(t):return t.to_pydatetime().isoformat() if hasattr(t,'to_pydatetime') else t.isoformat()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
def source_aggregation(path):
    # Execute exact upstream licensed AST nodes, not a reimplementation.
    content=path.read_bytes();assert h(content)==SOURCE_SHA
    tree=ast.parse(content)
    powerset=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='powerset')
    main=next(x for x in tree.body if isinstance(x,ast.If))
    dayloop=next(x for x in main.body if isinstance(x,ast.For))
    start=next(i for i,x in enumerate(dayloop.body) if isinstance(x,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='feature_impacts' for v in x.targets))
    stop=next(i for i,x in enumerate(dayloop.body) if isinstance(x,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='base' for v in x.targets))
    env={};exec(compile(ast.Module(body=[powerset],type_ignores=[]),str(path),'exec'),env)
    code=compile(ast.Module(body=dayloop.body[start:stop+1],type_ignores=[]),str(path),'exec')
    def run(predictions,names,horizon):
        scope={'np':np,'factorial':math.factorial,'group_names':names,'n_groups':len(names),
               'prediction_length':horizon,'predictions':{s:np.asarray(v,dtype=float) for s,v in predictions.items()}}
        exec(code,scope)
        return {k:v.tolist() for k,v in scope['feature_impacts'].items()},scope['base'].tolist()
    return env['powerset'],run
def read_data(path):
    assert h(path.read_bytes())==DATA_SHA
    raw=pd.read_csv(path,usecols=['date','Appliances']); t=pd.to_datetime(raw.date)
    assert (t.diff().iloc[1:]==pd.Timedelta(minutes=10)).all()
    x=raw.assign(date=t).set_index('date').Appliances.resample('h').agg(['sum','count'])
    return x[x['count']==6]['sum'].astype(float)
def calendar(ts):
    theta=np.asarray(ts.hour)*2*np.pi/24
    return np.sin(theta),np.cos(theta)
H=6
NAMES=['older_48h','recent_24h','known_hour_calendar']
def context(y,o):
    z=y.loc[o-pd.Timedelta(hours=72):o-pd.Timedelta(hours=1)]
    assert len(z)==72 and z.index[-1]<o and z.index[0]==o-pd.Timedelta(hours=72)
    return z
def feature_vector(y,o,s):
    x=context(y,o);f=[]
    if 0 in s:f.extend([x.iloc[:48].mean(),x.iloc[:48].std(ddof=0)])
    if 1 in s:f.extend([x.iloc[48:].mean(),x.iloc[48:].std(ddof=0)])
    if 2 in s:
        sin,cos=calendar(pd.date_range(o,periods=H,freq='h'));f.extend(sin);f.extend(cos)
    return f
def ridge_provider(y,start,powerset):
    origins=[start+pd.Timedelta(days=i) for i in range(5,65)]
    fit_end=origins[-1]+pd.Timedelta(hours=H-1)
    Y=np.stack([y.loc[o:o+pd.Timedelta(hours=H-1)].to_numpy() for o in origins])
    models={}
    for s in powerset(range(3)):
        s=tuple(s)
        if not set(s)&{0,1}:continue
        X=np.asarray([feature_vector(y,o,s) for o in origins])
        models[s]=Ridge(alpha=1.).fit(X,Y)
    receipt={'provider':'chronological Ridge direct multi-horizon coalition forecasts (not TSFM)','n_train_origins':len(origins),
             'fit_max_timestamp':iso(fit_end),'models':{str(s):{'coef':m.coef_.tolist(),'intercept':m.intercept_.tolist()} for s,m in models.items()}}
    def predict(o,s):
        z=context(y,o)
        if not set(s)&{0,1}:return [float(z.mean())]*H
        return models[s].predict([feature_vector(y,o,s)])[0].tolist()
    return predict,h(canonical(receipt)),iso(fit_end),receipt['provider']
def verify_checkpoint(model_path,model_sha):
    expected_model='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
    expected_config='ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031'
    def digest(path):
        hsh=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):hsh.update(b)
        return hsh.hexdigest()
    if model_sha!=expected_model or digest(model_path/'model.safetensors')!=expected_model or digest(model_path/'config.json')!=expected_config:
        raise ValueError('Chronos-2 checkpoint differs from the pinned public model/config SHA256')
def chronos_provider(y,model_path,model_sha):
    # Optional actual model inference, no online API at runtime.
    verify_checkpoint(model_path,model_sha)
    from chronos import BaseChronosPipeline
    import torch
    torch.set_num_threads(2)
    pipeline=BaseChronosPipeline.from_pretrained(str(model_path),device_map='cpu')
    def predict(o,s):
        z=context(y,o)
        if not set(s)&{0,1}:return [float(z.mean())]*H
        frame=pd.DataFrame({'timestamp':z.index,'target':z.to_numpy(),'id':'fixture'})
        if 0 not in s:frame=frame.iloc[48:].copy()
        elif 1 not in s:frame.loc[frame.index[-24:],'target']=np.nan
        times=pd.date_range(o,periods=H,freq='h')
        future=pd.DataFrame({'id':'fixture','timestamp':times})
        if 2 in s:
            for d,ts in [(frame,pd.DatetimeIndex(frame.timestamp)),(future,times)]:
                d['hour_sin'],d['hour_cos']=calendar(ts)
        out=pipeline.predict_df(frame,future_df=future,prediction_length=H,
              quantile_levels=[.5],id_column='id',timestamp_column='timestamp',target='target')
        # exact KIT script chooses predictions column (not assumed median/0.5)
        assert 'predictions' in out.columns and list(pd.to_datetime(out['timestamp']))==list(times)
        return [float(v) for v in out['predictions']]
    # Pretrained external weights with potentially overlapping pretraining: no local fit and unknown pretraining cutoff.
    return predict,model_sha,None,'Chronos-2 actual pretrained CPU forecast'
def expected(o,model_sha,fit_end,provider,context_vals):
    origin=iso(o); times=[iso(x) for x in pd.date_range(o,periods=H,freq='h')]
    return {'clock':'source-naive recorded clock','origin':origin,'target':'appliances_hourly_energy',
        'physical_unit':'Wh per hour','forecast_statistic':'Chronos-2 predict_df predictions column' if provider.startswith('Chronos-2') else 'Ridge direct point forecast','step_minutes':60,'horizon':H,'forecast_times':times,
        'history_start':iso(o-pd.Timedelta(hours=72)), 'source_target_max_timestamp':iso(o-pd.Timedelta(hours=1)),
        'fit_max_timestamp':fit_end,'training_scope':'local_chronological_fit' if fit_end else 'pretrained_no_local_fit_unverified_training_cutoff',
        'explainer':'KIT SHAP4TSFMs exact grouped marginal aggregation / '+provider,
        'model_sha256':model_sha,'reference_sha256':h(canonical({'origin':origin,'history_sha':h(np.asarray(context_vals,dtype='<f8').tobytes()),'semantics':'mean of preceding72 hours'})),
        'groups':[{'name':NAMES[0],'kind':'history','start':iso(o-pd.Timedelta(hours=72)),'end_exclusive':iso(o-pd.Timedelta(hours=24))},
                  {'name':NAMES[1],'kind':'history','start':iso(o-pd.Timedelta(hours=24)),'end_exclusive':origin},
                  {'name':NAMES[2],'kind':'known_future_calendar','availability':'deterministic_calendar','available_at':origin,'columns':['hour_sin','hour_cos']}]}
def total_baseline(e,exp,native,base):
    # Name/independent native endpoint/additivity only; no extra semantics or per-group oracle.
    try:
        return (list(e['shap_values'])==[v['name'] for v in exp['groups']] and
            all(close(e['base'][i],base[i]) and close(e['prediction'][i],native[i]) and
                close(math.fsum([e['base'][i]]+[e['shap_values'][n][i] for n in NAMES]),native[i])
                for i in range(H)))
    except (KeyError,IndexError,TypeError,ValueError):return False
def reject_gate(e,exp,native,base):
    try:adapt(e,exp,native,base);return False
    except (ValueError,KeyError,TypeError):return True

def mutations(ex,expected):
    # All are explicit deliberate controls, not claimed real source failures.
    def m(name, edit):
        e=copy.deepcopy(ex);expected_copy=copy.deepcopy(expected);edit(e,expected_copy);return name,e,expected_copy
    def zero_sum(e,x):e['shap_values'][NAMES[0]][0]+=10;e['shap_values'][NAMES[1]][0]-=10
    def bad_group(e,x):
        e['context']['groups'][0]['end_exclusive']=e['context']['origin']
        x['groups'][0]['end_exclusive']=e['context']['origin']
    def future_leak(e,x):
        e['context']['source_target_max_timestamp']=e['context']['forecast_times'][-1]
        x['source_target_max_timestamp']=e['context']['source_target_max_timestamp']
    def late_cov(e,x):
        e['context']['groups'][2]['available_at']=e['context']['forecast_times'][-1]
        x['groups'][2]['available_at']=e['context']['groups'][2]['available_at']
    def bad_clock(e,x):
        e['context']['physical_unit']='MW';x['physical_unit']='MW'
    def no_avail(e,x):
        e['context']['groups'][2]['availability']='retrospective_weather'
        x['groups'][2]['availability']='retrospective_weather'
    return [
      m('horizon_swap',lambda e,x:e['forecast_times'].reverse()),
      m('missing_group',lambda e,x:e['shap_values'].pop(NAMES[1])),
      m('zero_sum_transfer',zero_sum),
      m('missing_coalition',lambda e,x:e['predictions'].pop((0,))),
      m('extra_coalition',lambda e,x:e['predictions'].update({(9,):[1.]*H})),
      m('native_mismatch',lambda e,x:e['prediction'].__setitem__(0,e['prediction'][0]+10)),
      m('baseline_mismatch',lambda e,x:e['base'].__setitem__(0,e['base'][0]+10)),
      m('wrong_physical_unit',bad_clock),
      m('group_order_mismatch',lambda e,x:e.__setitem__('shap_values',dict(reversed(list(e['shap_values'].items()))))),
      m('overlapping_history',bad_group),m('future_target_source',future_leak),m('late_future_covariate',late_cov),
      m('unknown_future_availability',no_avail),
      m('wrong_origin',lambda e,x:e.__setitem__('date',e['forecast_times'][1]))]
def run(args):
    powerset,aggregate=source_aggregation(args.source)
    y=read_data(args.data);start=y.index[0].normalize()
    if args.model:predict,model_sha,fit_end,provider=chronos_provider(y,args.model,args.model_sha)
    else:predict,model_sha,fit_end,provider=ridge_provider(y,start,powerset)
    rows=[];cases=[];mut={}
    for d in (70,75,80,85):
        o=start+pd.Timedelta(days=d)
        x=context(y,o)
        exp=expected(o,model_sha,fit_end,provider,x)
        coalition={tuple(s):predict(o,tuple(s)) for s in powerset(range(3))}
        shap,base=aggregate(coalition,NAMES,H)
        full=predict(o,(0,1,2));empty=predict(o,())
        raw={'date':str(o),'prediction':np.asarray(coalition[(0,1,2)]),'base':np.asarray(base),
             'predictions':{k:np.asarray(v) for k,v in coalition.items()},
             'shap_values':{k:np.asarray(v) for k,v in shap.items()}}
        e=normalize_upstream_record(raw,copy.deepcopy(exp),exp['forecast_times'])
        converted=adapt(e,exp,full,empty);rows.extend(converted)
        assert total_baseline(e,exp,full,empty)
        maxres=max(abs(full[i]-math.fsum([base[i]]+[shap[n][i] for n in NAMES])) for i in range(H))
        cases.append({'origin':iso(o),'native_endpoints_match':True,'max_residual':maxres,'rows':len(converted),'coalitions':len(coalition)})
        for name,bad,x2 in mutations(e,exp):
            mut.setdefault(name,{'adapter_reject':0,'names_total_reject':0})
            mut[name]['adapter_reject']+=reject_gate(bad,x2,full,empty)
            mut[name]['names_total_reject']+=not total_baseline(bad,x2,full,empty)
    assert len(rows)==24 and all(v['adapter_reject']==4 for v in mut.values())
    # Persist only summary/first narrative, never raw original series, all coalition values, ground truth or model.
    return {'provider':provider,'data_sha256':DATA_SHA,'source_sha256':SOURCE_SHA,'model_sha256':model_sha,
        'numpy':np.__version__,'pandas':pd.__version__,'origins':cases,'validated_horizon_rows':len(rows),
        'deliberate_mutations':mut,'first_rendered_narrative':rows[0]['narrative']}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=D/'source/chronos-2-subseries.py')
    p.add_argument('--data',type=Path,default=D/'appliances.zip')
    p.add_argument('--model',type=Path);p.add_argument('--model-sha')
    args=p.parse_args()
    if args.model and not args.model_sha:p.error('--model-sha required')
    t=time.perf_counter(); result=run(args);result['wall_seconds']=time.perf_counter()-t
    print(json.dumps(result,indent=2,allow_nan=False))
