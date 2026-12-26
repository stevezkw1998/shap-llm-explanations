"""Independent deterministic semantic/coalition comparator, no companion checker."""
import json,math,copy
from itertools import permutations,product
from datetime import datetime,timedelta
from pathlib import Path
import pandas as pd
from replay import (read_data, source_aggregation, ridge_provider, chronos_provider, expected, context,
                    mutations, NAMES, H, total_baseline)
def baseline_accept(e,exp,native,empty):
    try:
        c=e['context'];origin=datetime.fromisoformat(c['origin']); step=timedelta(hours=1)
        if c!=exp or c['clock']!='source-naive recorded clock' or c['physical_unit']!='Wh per hour':return False
        if c['forecast_statistic'] not in ('Ridge direct point forecast','Chronos-2 predict_df predictions column'):return False
        if e['date']!=c['origin'] or e['forecast_times']!=c['forecast_times']:return False
        if [datetime.fromisoformat(x) for x in e['forecast_times']]!=[origin+i*step for i in range(H)]:return False
        if datetime.fromisoformat(c['source_target_max_timestamp'])!=origin-step:return False
        if c['training_scope']=='local_chronological_fit':
            if datetime.fromisoformat(c['fit_max_timestamp'])>=origin:return False
        elif c['training_scope']=='pretrained_no_local_fit_unverified_training_cutoff':
            if c['fit_max_timestamp'] is not None:return False
        else:return False
        groups=c['groups'];k=[g['name'] for g in groups]
        if len(set(k))!=3 or k!=NAMES:return False
        past=[g for g in groups if g['kind']=='history'];cal=[g for g in groups if g['kind']=='known_future_calendar']
        if len(past)!=2 or len(cal)!=1:return False
        points=[datetime.fromisoformat(c['history_start'])]
        for g in past:
            if datetime.fromisoformat(g['start'])!=points[-1]:return False
            end=datetime.fromisoformat(g['end_exclusive'])
            if end<=points[-1] or end>origin:return False
            points.append(end)
        if points[-1]!=origin:return False
        if cal[0]['availability']!='deterministic_calendar' or datetime.fromisoformat(cal[0]['available_at'])>origin or cal[0]['columns']!=['hour_sin','hour_cos']:return False
        if not total_baseline(e,exp,native,empty):return False
        p=e['predictions'];subset_ids={tuple(i for i,x in enumerate(b) if x) for b in product([False,True],repeat=3)}
        if set(p)!=subset_ids:return False
        if any(len(v)!=H or not all(math.isfinite(x) for x in v) for v in p.values()):return False
        c0=lambda a,b:math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-9)
        flags=[]
        for i in range(H):
            if not c0(p[()][i],empty[i]) or not c0(p[(0,1,2)][i],native[i]):return False
            vals=[[]for _ in NAMES]
            for order in permutations(range(3)):
                prev=()
                for j in order:
                    s=tuple(sorted(prev+(j,)));vals[j].append(p[s][i]-p[prev][i]);prev=s
            if any(not c0(math.fsum(vals[j])/6,e['shap_values'][name][i]) for j,name in enumerate(NAMES)):return False
        return True
    except (KeyError,TypeError,ValueError,IndexError):return False
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--model',type=Path);parser.add_argument('--model-sha')
    args=parser.parse_args()
    d=Path(__file__).parent
    powerset,aggregate=source_aggregation(d/'source/chronos-2-subseries.py')
    y=read_data(d/'appliances.zip');start=y.index[0].normalize()
    predict,sha,end,provider=chronos_provider(y,args.model,args.model_sha) if args.model else ridge_provider(y,start,powerset)
    valid=0;reject={}
    for day in (70,75,80,85):
        o=start+pd.Timedelta(days=day);exp=expected(o,sha,end,provider,context(y,o))
        p={tuple(s):predict(o,tuple(s)) for s in powerset(range(3))};phi,base=aggregate(p,NAMES,H);native=predict(o,(0,1,2));empty=predict(o,())
        e={'context':copy.deepcopy(exp),'date':exp['origin'],'forecast_times':exp['forecast_times'][:],'predictions':p,'prediction':native[:],'base':base,'shap_values':phi}
        valid+=baseline_accept(e,exp,native,empty)
        for name,bad,x2 in mutations(e,exp):
            reject[name]=reject.get(name,0)+(not baseline_accept(bad,x2,native,empty))
    assert valid==4 and all(v==4 for v in reject.values())
    print(json.dumps({'provider':provider,'valid_origins':valid,'invalid_origin_records_rejected':sum(reject.values()),'per_type':reject},indent=2))
