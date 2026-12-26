"""Compare complete local SHAP vectors without asserting an intervention effect."""
from json import dumps
from decimal import Decimal, localcontext
from math import isclose
import re

from shap_narrative import finite, finite_sum, load_record, require_fields, rank, TOL

HASH = re.compile(r'[0-9a-f]{64}\Z')


def _scalar(value):
    return value is None or type(value) in (str, bool) or finite(value)


def _snapshot(obj):
    require_fields(obj, ('target_id','model_sha256','reference_sha256','explainer','reference_semantics','record','observed_inputs'))
    for field in ('target_id','explainer','reference_semantics'):
        if not isinstance(obj[field],str) or not obj[field].strip():
            raise ValueError('invalid '+field)
    for field in ('model_sha256','reference_sha256'):
        if not isinstance(obj[field],str) or not HASH.fullmatch(obj[field]):
            raise ValueError('invalid '+field+' (canonical SHA256 required)')
    attrs=load_record(obj['record'])
    if obj['observed_inputs'] is not None:
        require_fields(obj['observed_inputs'],tuple(attrs.keys()))
        if not all(_scalar(x) for x in obj['observed_inputs'].values()):
            raise ValueError('observed_inputs must be scalar JSON values, or null for the entire map')
    return attrs


def _equal_input(a,b):
    # Numeric equality should not depend on integer vs float spelling; booleans are not numbers.
    if finite(a) and finite(b): return a==b
    return type(a) is type(b) and a==b


def _direction(delta): return 'rose' if delta>0 else 'fell' if delta<0 else 'unchanged'


def contrast(old,new):
    """Return a shared-reference attribution-delta ledger or an explicit limit.

    Same target and output scale required. A changed model/reference/explainer
    yields an arithmetic-only comparison, never the interpretation that changing
    an input caused the output difference. Caller fingerprints must be trusted.
    """
    a=_snapshot(old); b=_snapshot(new); ar=old['record']; br=new['record']
    mismatch=[]
    if old['target_id']!=new['target_id']: mismatch.append('target_id')
    if ar['unit']!=br['unit']: mismatch.append('unit')
    if set(a)!=set(b): mismatch.append('feature_ids')
    if mismatch:
        return {'status':'incompatible','incompatible_fields':mismatch,'scope':'No common scalar target/unit/complete feature set. No delta calculated.','causal':False}
    version_fields=('model_sha256','reference_sha256','explainer','reference_semantics')
    changed=[f for f in version_fields if old[f]!=new[f]]
    # Preserve decimal quantities and exact decimal ties in supplied JSON numbers.
    # Decimal conversion is internal; original v1 JSON numeric API is retained.
    with localcontext() as ctx:
        ctx.prec=1000
        dec=lambda x:Decimal(str(x))
        dbd=dec(br['base'])-dec(ar['base']); dpd=dec(br['prediction'])-dec(ar['prediction'])
        diffs={name:dec(b[name])-dec(a[name]) for name in a}
        residual=dpd-dbd-sum(diffs.values(), Decimal(0))
    db=float(dbd); dp=float(dpd)
    if not all(finite(float(v)) for v in (dbd,dpd,residual,*diffs.values())):
        raise ValueError('attribution or output delta not representable as finite JSON number')
    if not changed and not isclose(ar['base'],br['base'],rel_tol=TOL,abs_tol=TOL):
        return {'status':'incompatible','incompatible_fields':['base'],'scope':'Different base with identical recorded context; provenance or additivity semantics require investigation. No delta calculated.','causal':False}
    known=old['observed_inputs'] is not None and new['observed_inputs'] is not None
    deltas=[]
    for name in sorted(a):
        diff=float(diffs[name])
        deltas.append({'feature':name,'old_attribution':a[name],'new_attribution':b[name], 'attribution_delta':diff,'attribution_delta_decimal':str(diffs[name]),'delta_rank':1+sum(v.copy_abs()>diffs[name].copy_abs() for v in diffs.values()),'attribution_direction':_direction(diff),'old_rank':rank(a,name),'new_rank':rank(b,name), 'input_value_changed':(not _equal_input(old['observed_inputs'][name],new['observed_inputs'][name])) if known else None})
    delta_sum=finite_sum((x['attribution_delta'] for x in deltas), 'attribution delta sum')
    reconstructed=db+delta_sum
    if not finite(reconstructed):
        raise ValueError('non-finite or out-of-range reconstructed delta')
    if not isclose(reconstructed,dp,rel_tol=4*TOL,abs_tol=4*TOL):
        raise ValueError('delta reconstruction failed; use full-precision attributions')
    deltas.sort(key=lambda f:(diffs[f['feature']].copy_abs().copy_negate(),f['feature']))
    max_abs=max(v.copy_abs() for v in diffs.values()); max_pos=max(diffs.values()); min_neg=min(diffs.values())
    def extreme(target, absolute=False): return sorted(k for k,v in diffs.items() if (v.copy_abs() if absolute else v)==target)
    status='arithmetic_only' if changed else 'shared_reference_delta'
    return {'status':status,'target_id':old['target_id'],'unit':ar['unit'],'changed_context_fields':changed,
            'old_base':ar['base'],'new_base':br['base'],'base_delta':db,'base_delta_decimal':str(dbd),'old_prediction':ar['prediction'],'new_prediction':br['prediction'],'prediction_delta':dp,'prediction_delta_decimal':str(dpd),
            'feature_deltas':deltas,'all_delta_sum':delta_sum,'reconciliation_residual':float(residual),
            'largest_absolute_shifts':extreme(max_abs,True),'strongest_positive_shifts':extreme(max_pos) if max_pos>0 else [],'strongest_negative_shifts':extreme(min_neg) if min_neg<0 else [],'scope':'Difference of two complete local attribution vectors. Not a paired-reference Shapley value or causal/counterfactual effect; changed input values and changed attributions are different facts.','causal':False}


def render_contrast(result):
    if result['status']=='incompatible': return result['scope']
    def signed(v): return format(Decimal(v),'+')
    text=[f"Target {dumps(result['target_id'],ensure_ascii=True)}: model output difference {signed(result['prediction_delta_decimal'])} {result['unit']}; base difference {signed(result['base_delta_decimal'])} {result['unit']}."]
    if result['status']=='arithmetic_only':
        text.append('Recorded context changed ('+', '.join(result['changed_context_fields'])+'); arithmetic differences only, not a shared-reference comparison or proof of a model regression.')
    for f in result['feature_deltas']:
        # Explicitly state output attribution changed; never infer an input change from that.
        observed=f['input_value_changed']
        input_note='recorded input value changed' if observed is True else 'recorded input value unchanged' if observed is False else 'input change not established'
        text.append(f"{dumps(f['feature'],ensure_ascii=True)} attribution {f['attribution_direction']} (delta {signed(f['attribution_delta_decimal'])} {result['unit']}), {input_note} (magnitude rank {f['old_rank']} to {f['new_rank']}).")
    text.append(result['scope'])
    return ' '.join(text)


def contrast_document(doc):
    require_fields(doc,('schema_version','old','new'))
    if type(doc['schema_version']) is not int or doc['schema_version']!=1:
        raise ValueError('unsupported contrast schema_version; expected 1')
    result=contrast(doc['old'],doc['new'])
    return dict(result,schema_version=1,narrative=render_contrast(result))
