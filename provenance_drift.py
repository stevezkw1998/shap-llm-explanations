"""Pure, fail-closed SHAP snapshot comparison, no IO, storage or causal claims.

Hashes are caller-supplied identifiers from a trusted replay producer; this helper
validates their form and consistency, not their authenticity or underlying SHAP.
"""
from dataclasses import dataclass
from itertools import permutations, combinations
from math import isfinite, isclose, fsum
from numbers import Real
import re

FACTORS = ('model', 'reference', 'evaluation')
HEX64 = re.compile(r'[0-9a-f]{64}\Z')


def _finite_number(value):
    try:
        return not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _checked(value, context):
    if not isfinite(value):
        raise ValueError(f"non-finite or out-of-range {context}")
    return value


def _checked_sum(values, context):
    try:
        return _checked(fsum(values), context)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"non-finite or out-of-range {context}") from exc

@dataclass(frozen=True)
class Contract:
    """Exact comparison semantics, including feature order and explainer version."""
    feature_ids: tuple[str, ...]
    target_id: str
    unit: str
    explainer: str
    reference_semantics: str
    metric: str = 'mean_abs_shap'
    def __post_init__(self):
        if isinstance(self.feature_ids, (str, bytes)):
            raise ValueError('feature_ids must be an ordered collection of identifiers')
        object.__setattr__(self, 'feature_ids', tuple(self.feature_ids))
        s = self.feature_ids + (self.target_id, self.unit, self.explainer, self.reference_semantics, self.metric)
        if not self.feature_ids or not all(isinstance(x,str) and x.strip() for x in s):
            raise ValueError('nonempty string identifiers required')
        if len(set(self.feature_ids)) != len(self.feature_ids):
            raise ValueError('duplicate feature IDs')
        if self.unit not in ('raw', 'log_odds', 'probability'):
            raise ValueError('unsupported model-output unit')
        if self.metric not in ('mean_abs_shap','mean_signed_shap'):
            raise ValueError('unsupported aggregate metric')

@dataclass(frozen=True)
class Snapshot:
    contract: Contract
    model_sha256: str
    reference_sha256: str
    evaluation_sha256: str
    values: tuple[float, ...]
    def __post_init__(self):
        if not isinstance(self.contract, Contract):
            raise ValueError('contract required')
        if any(not isinstance(s, str) or not HEX64.fullmatch(s) for s in self.key):
            raise ValueError('canonical lowercase SHA256 identifiers required')
        values=tuple(self.values)
        if len(values)!=len(self.contract.feature_ids) or any(not _finite_number(v) for v in values):
            raise ValueError('finite numeric metric vector must match ordered feature IDs')
        if self.contract.metric=='mean_abs_shap' and any(v<0 for v in values):
            raise ValueError('mean absolute SHAP cannot be negative')
        object.__setattr__(self, 'values', tuple(map(float, values)))
    @property
    def key(self):
        return (self.model_sha256,self.reference_sha256,self.evaluation_sha256)


def compare(old:Snapshot,new:Snapshot,replay=()):
    """Return provenance and exact factorial effects only with complete comparable replay.

    Effect convention averages marginal aggregate changes over all factor orders.
    These are descriptive contrasts under recorded model/reference/evaluation
    versions; not real-world causal effects or diagnosis of model performance.
    """
    if old.contract != new.contract:
        raise ValueError('incomparable snapshot contracts (target, unit, feature IDs/order, explainer, reference semantics or aggregation)')
    active=tuple(i for i in range(3) if old.key[i]!=new.key[i]); d=len(old.values)
    def key(subset): return tuple(new.key[i] if i in subset else old.key[i] for i in range(3))
    subsets=tuple(frozenset(s) for n in range(len(active)+1) for s in combinations(active,n))
    required={key(s):s for s in subsets}
    cells={}
    for s in (old,new,*tuple(replay)):
        if s.contract!=old.contract: raise ValueError('incomparable replay contract')
        if s.key not in required: raise ValueError('unexpected replay artifact state')
        prev=cells.get(s.key)
        # Exact comparison by design for deterministic snapshots; stochastic
        # outputs require a stronger contract and may not be safely deduplicated.
        if prev is not None and s.values!=prev: raise ValueError('conflicting metric vectors under identical provenance')
        cells[s.key]=s.values
    delta=tuple(_checked(b-a, "endpoint delta") for a,b in zip(old.values,new.values))
    missing=[tuple(FACTORS[i] for i in sorted(s)) for k,s in required.items() if k not in cells]
    result={'feature_ids':old.contract.feature_ids,'metric':old.contract.metric,'changed_artifacts':tuple(FACTORS[i] for i in active),'endpoint_delta':delta,'required_unique_cells':len(required),'observed_unique_cells':len(cells),'missing_factor_subsets':tuple(missing),'causal_diagnosis':False,'effect_convention':'factorial permutation-average marginal contrasts (descriptive; requires trusted replay)'}
    if missing:
        return dict(result,status='incomplete_replay',factor_effects=None,interactions=None)
    if not active:
        zeros=(0.0,)*d
        return dict(result,status='exact_replay',factor_effects={f:zeros for f in FACTORS},interactions={})
    def g(s): return cells[key(s)]
    sums={i:[[] for _ in range(d)] for i in active}; orders=tuple(permutations(active))
    for order in orders:
        state=frozenset()
        for i in order:
            nxt=state|{i}
            for j,(a,b) in enumerate(zip(g(state),g(nxt))): sums[i][j].append(_checked(b-a, "factor replay marginal contrast"))
            state=nxt
    # Divide before summing to avoid an avoidable overflow of the sum when the
    # average itself is still well within the finite floating-point range.
    effects={f:tuple(_checked_sum((x/len(orders) for x in v), "factor effect") for v in sums[i]) if i in sums else (0.0,)*d for i,f in enumerate(FACTORS)}
    if not all(isclose(_checked_sum((e[j] for e in effects.values()), "factor-effect reconstruction"),delta[j],rel_tol=1e-9,abs_tol=1e-10) for j in range(d)):
        raise ValueError('factorial effects did not reconstruct observed delta')
    # Explicit interaction convention: inclusion-exclusion over the old state.
    interactions={}
    for s in subsets:
        if len(s)<2: continue
        sub=[t for t in subsets if t<=s]
        v=tuple(_checked_sum((((-1)**(len(s)-len(t)))*g(t)[j] for t in sub), "factor interaction") for j in range(d))
        interactions['+'.join(FACTORS[i] for i in sorted(s))]=v
    return dict(result,status='exact_replay',factor_effects=effects,interactions=interactions)


def _exact_fields(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names):
        raise ValueError('expected exactly: ' + ', '.join(names))


def load_snapshot(obj):
    """Parse strict v1 JSON snapshot data; callers retain artifact authenticity duty."""
    _exact_fields(obj, ('contract','model_sha256','reference_sha256','evaluation_sha256','values'))
    contract=obj['contract']
    _exact_fields(contract, ('feature_ids','target_id','unit','explainer','reference_semantics','metric'))
    if not isinstance(contract['feature_ids'], list) or not isinstance(obj['values'], list):
        raise ValueError('feature_ids and values must be JSON arrays')
    return Snapshot(Contract(**contract),obj['model_sha256'],obj['reference_sha256'],obj['evaluation_sha256'],obj['values'])


def render_drift(result):
    """Render typed facts without presenting the contrasts as causal attribution."""
    from json import dumps
    def signed(value): return format(value, '+.17g')
    changed=', '.join(result['changed_artifacts']) or 'none'
    text=[f"Changed artifact identifiers: {changed}. Endpoint change in {result['metric']} by feature:"]
    text.extend(f"{dumps(f, ensure_ascii=True)}: {signed(v)}." for f,v in zip(result['feature_ids'],result['endpoint_delta']))
    if 'model' in result['changed_artifacts']:
        text.append('Model identifier changed; this does not by itself establish a performance regression.')
    if result['status']=='incomplete_replay':
        text.append('Required replay cells are missing; no source-effect allocation is reported.')
    else:
        text.append('Descriptive factorial effects by changed artifact (permutation-average, conditional on supplied replay):')
        for source in result['changed_artifacts']:
            values=result['factor_effects'][source]
            text.append(f"{source}: " + ', '.join(f"{dumps(f, ensure_ascii=True)} {signed(v)}" for f,v in zip(result['feature_ids'],values)) + '.')
    text.append('These are changes in model-attribution summaries, not proof of real-world causation, model validity or performance.')
    return ' '.join(text)


def compare_document(doc):
    """Strict CLI envelope; fail closed if schema differs or replay is incomplete."""
    _exact_fields(doc,('schema_version','old','new','replay'))
    if type(doc['schema_version']) is not int or doc['schema_version']!=1:
        raise ValueError('unsupported drift schema_version; expected 1')
    if not isinstance(doc['replay'],list): raise ValueError('replay must be a JSON array')
    result=compare(load_snapshot(doc['old']),load_snapshot(doc['new']),[load_snapshot(x) for x in doc['replay']])
    return dict(result,schema_version=1,narrative=render_drift(result))
