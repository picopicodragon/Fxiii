"""旧IDの厳密な照合・現行研究配置。登録は承認や実行可能性ではない。"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from ..journal import canonical
from ..mesh.core import LAYERS
from ..registry import NATIVE_MAPPING, validate_config
from . import pullback, anchor, role, mood, risk_arms, frequency, volume, relative, independent, mechanisms, edge, rules

BOOKS={'pullback':set(pullback.BOOKS),'ai_anchor':set(anchor.BOOKS),
       'ai_role':set(role.BOOKS),'market_mood':set(mood.PB_BOOKS)}
RISK_BOOKS=set(pullback.BOOKS)
FREQ_TIERS=set(frequency.TIERS)|{'strict_focus','balanced_focus','exploratory_focus',
    'divergence_macro_price','divergence_oscillator','divergence_peer','divergence_volume'}
EDGE_BOOKS=set(mechanisms.BOOKS)|edge.FLOW_BOOKS|{f'ROUND/{f}/{k}' for f in ('M15','H1','H4') for k in ('bounce','break','trap')}

def ident_rule(r):
    spec=[r[k] for k in ('strategy','feature','op','threshold','side','horizon')]
    s,f,o,t,side,h=spec
    if s not in (*rules.STRATEGIES,'DISCOVERY') or side not in ('BUY','SELL') or type(h) is not int or h not in rules.HORIZONS:
        raise ValueError('rule_scope')
    if f=='baseline':
        if o!='always' or t!=0 or r['source']!='seed':raise ValueError('rule_baseline')
    elif f not in rules.FEATURES or o not in ('ge','le') or rules.finite(t) is None or not rules.FEATURES[f][0]<=t<=rules.FEATURES[f][1]:
        raise ValueError('rule_threshold')
    spec[3]=float(t)
    return sha256(rules.dump(spec).encode()).hexdigest()[:16],spec

def placement(old, rule_ids):
    """ID別の方向判定可否。未移植は既存の旧IDを保持する。"""
    def row(f,b,state='formula',isolated=False):
        return {'family':f,'book':b,'state':state,'research_key':f'{f}/{b}',
                'counterfactual':isolated,'execution':False}
    if old.startswith('recorded/') and old.split('/',1)[1] in NATIVE_MAPPING:
        return row('native',old.split('/',1)[1],'existing_native')
    if old in LAYERS['direction'][1]:return row('static',old,'existing_mesh')
    p=old.split('/',2)
    if len(p)!=3 or p[0] not in ('recorded','source'):
        return row('unknown',old,'pending')
    _,f,b=p
    x=b.split('/')
    if f in BOOKS and b in BOOKS[f]:return row(f,b)
    if f=='risk' and '/'.join(x[:-1]) in RISK_BOOKS and x[-1] in risk_arms.ARMS:return row(f,b,isolated=True)
    if f=='frequency' and len(x)==3 and x[0] in frequency.FAMILIES and x[1] in ('15','30') and x[2] in FREQ_TIERS:
        return row(f,b,'formula_needs_incumbent')
    if f=='volume' and len(x)==3 and x[1] in tuple(map(str,volume.FRAMES.values())):
        if x[0] in volume.FAMILIES and x[2]=='independent' or x[0]=='V_MOMENTUM' and x[2]=='reference':return row(f,b)
        if x[0] in frequency.FAMILIES and x[2] in ('control','confirmed'):return row(f,b,'formula_needs_incumbent')
    if f=='relative_volume' and len(x)==3 and x[0] in relative.FAMILIES and x[1] in relative.FRAMES and x[2] in ('price','raw','seasonal','missing'):return row(f,b)
    if f=='independent' and b in independent.BOOKS:return row(f,b)
    if f=='unified' and b in rule_ids:return row(f,b)
    if f=='edge' and b in EDGE_BOOKS:return row(f,b)
    if f=='universe':
        if len(x)==2 and x[0] in ('RELATIVE','RELATIVE_LAG','RELATIVE_PERSIST','RELATIVE_LAG_PERSIST') and x[1] in ('M15','H1','H4','D1'):return row(f,b)
        if len(x)==3 and x[0]=='RESIDUAL' and x[1] in ('M15','H1','H4','D1') and x[2] in ('C1.5','C2','C3'):return row(f,b)
        if b in ('PROPAGATION/M15/H1','PROPAGATION_PERSIST/M15/H1') or len(x)==4 and x[:2]==['SESSION','H1'] and x[2] in ('Tokyo','London','NY') and x[3] in ('follow','fade'):return row(f,b)
    # The edge/exit studies use a specific entry/exit, skip or cost protocol;
    # an identically named native direction is not an equivalent experiment.
    return row(f,b,'pending')

def build(raw):
    if raw.get('execution') is not False or not isinstance(raw.get('partitions'),list):raise ValueError('not_archived_lineage')
    unique={}; partitions=[]; labels=set()
    for p in raw['partitions']:
        label=p['partition']
        if not isinstance(label,str) or label in labels:raise ValueError('partition_duplicate')
        labels.add(label)
        rmap={}
        for r in p['rules']:
            rid,spec=ident_rule(r)
            if rid!=r['id'] or rid in rmap:raise ValueError('rule_id_mismatch')
            if rid in unique and unique[rid]!=spec:raise ValueError('rule_semantics_conflict')
            unique[rid]=spec;rmap[rid]=r
        modules={}
        for x in p['modules']:
            old=x['old']
            if not isinstance(old,str) or not old or old in modules or x['mesh_direction']!=old:raise ValueError('module_id_mismatch')
            modules[old]={**x,'placement':placement(old,rmap)}
        for r in rmap.values():
            expected='source/unified/'+r['id']
            if r['mesh_registration']!=(expected if expected in modules else None):raise ValueError('rule_registration_mismatch')
        candidates={}
        for c in p['candidates']:
            config=c['config']
            # Unobserved legacy directions are retained, not added to a live registry.
            validate_config(config,dynamic=(*modules,config['direction']))
            ident=sha256((c['cohort']+canonical(config)).encode()).hexdigest()[:16]
            if ident!=c['id'] or ident in candidates:raise ValueError('candidate_id_mismatch')
            candidates[ident]={**c,'direction_placement':placement(config['direction'],rmap)}
        partitions.append({'partition':label,'modules':list(modules.values()),'rules':list(rmap.values()),
                           'candidates':list(candidates.values()),'unregistered_event_sources':p['unregistered_event_sources']})
    mods=[r['placement'] for p in partitions for r in p['modules']]
    stats=Counter(r['state'] for r in mods); families={}
    for r in mods:families.setdefault(r['family'],Counter())[r['state']]+=1
    candidate_states=Counter(r['direction_placement']['state'] for p in partitions for r in p['candidates'])
    summary={'status':'DERIVED_REGISTRY_VERIFIED','partitions':len(partitions),'modules':len(mods),
             'module_states':dict(stats),'families':{k:dict(v) for k,v in sorted(families.items())},
             'distinct_placement_keys':len({r['research_key'] for r in mods}),
             'isolated_risk_modules':sum(r['counterfactual'] for r in mods),
             'candidate_count':sum(len(p['candidates']) for p in partitions),'candidate_direction_states':dict(candidate_states),
             'rule_registrations':sum(len(p['rules']) for p in partitions),'unique_rules':len(unique),
             'unregistered_event_sources':sum(len(p['unregistered_event_sources']) for p in partitions),
             'evidence_class':'archived_descriptive_not_forward','execution':False}
    return {'summary':summary,'partitions':partitions,'unique_rule_specs':unique,'execution':False}

def run(source,output):
    raw=json.loads(source.read_text(encoding='utf-8-sig'))
    data=build(raw)
    output.mkdir(parents=True,exist_ok=False)
    (output/'registry.local.json').write_text(canonical(data),encoding='utf-8')
    (output/'summary.json').write_text(canonical(data['summary']),encoding='utf-8')
    return data['summary']

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.input,a.output),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
