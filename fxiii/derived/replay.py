"""検証済み旧スナップショットだけを読み、時点入力による記述的再計算を行う。"""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import argparse
import json
from pathlib import Path
from ..legacy_archive import connect, frozen, keys
from ..journal import canonical
from ..contracts import pair
from .registry import build, ident_rule
from .evaluate import evaluate
from .rules import FEATURES, finite

def rule_match(rule,sample):
    _,(strategy,feature,op,t,side,h)=ident_rule(rule)
    if sample['at']<rule['created']:return 'before_registration'
    eligible=json.loads(sample['eligible'])
    if strategy!='DISCOVERY' and [strategy,side] not in eligible:return 'incumbent_not_eligible'
    f=json.loads(sample['features'])
    if any(finite(f.get(k)) is None for k in ('h1_bp','adx')):return 'missing'
    if feature=='baseline':return 'match'
    val=finite(f.get(feature))
    if val is None or not FEATURES[feature][0]<=val<=FEATURES[feature][1]:return 'missing'
    return 'match' if (val>=t if op=='ge' else val<=t) else 'no_match'

def run(snapshot,lineage,output):
    manifest=json.loads((snapshot/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status')!='snapshot_verified' or manifest.get('errors') or manifest.get('version')!=1:raise ValueError('unverified_snapshot')
    rec={r['name']:r for r in manifest['databases']}
    for name in ('fxii.sqlite3','nextgen-research.sqlite3','mesh-research.sqlite3'):frozen(snapshot/name,rec[name])
    inv=build(json.loads(lineage.read_text(encoding='utf-8-sig')))
    # Identity-check partitions against the same snapshot rather than pooling records.
    from ..legacy_archive import MESH_TABLES
    rows=[]; counts=Counter(); rules_counts=Counter(); trial_check=Counter(); ncycles=0; diagnostics=Counter()
    with closing(connect(snapshot/'fxii.sqlite3')) as old, closing(connect(snapshot/'nextgen-research.sqlite3')) as ng, closing(connect(snapshot/'mesh-research.sqlite3')) as mesh:
        scope=sorted(keys(mesh,MESH_TABLES)|keys(ng,('rules',)))
        if len(scope)!=len(inv['partitions']):raise ValueError('partition_count_mismatch')
        for i,key in enumerate(scope,1):
            label=f'partition-{i:03d}'
            p=next(p for p in inv['partitions'] if p['partition']==label)
            actual={r['id']:ident_rule(dict(r))[1] for r in ng.execute('SELECT * FROM rules WHERE account=? AND server=?',key)}
            if actual!={r['id']:ident_rule(r)[1] for r in p['rules']}:raise ValueError('snapshot_rule_mismatch')
            mids={r[0] for r in mesh.execute('SELECT module FROM mesh_modules WHERE account=? AND server=?',key)}
            if mids!={m['old'] for m in p['modules']}:raise ValueError('snapshot_module_mismatch')
            rmap={r['id']:r for r in p['rules']}
            # Replay every archived sample against every then-registered bounded rule.
            # This is predicate comparison, not trial reproduction (retirement/pauses/cooldown differ).
            samples=list(ng.execute('SELECT at,symbol,features,eligible FROM samples WHERE account=? AND server=? ORDER BY at,symbol',key))
            by_sample={(r['symbol'],r['at']):r for r in samples}
            for r in samples:
                for rule in rmap.values():rules_counts[rule_match(rule,r)]+=1
            for t in ng.execute('SELECT rule,symbol,at FROM trials WHERE account=? AND server=?',key):
                s=by_sample.get((t['symbol'],t['at']));rule=rmap.get(t['rule'])
                outcome=rule_match(rule,s) if s is not None and rule else 'missing_sample_or_rule'
                trial_check[outcome]+=1
            for cy in old.execute('SELECT at,data FROM strategy_cycles WHERE account=? AND server=?',key):
                ncycles+=1;now=cy['at'];cycle=json.loads(cy['data'])
                panel=cycle.get('multiscale_pullback',{}).get('frames',{})
                symbols=sorted(set(panel)|set(cycle.get('frequency_frames',{}))|set(cycle.get('volume_frames',{})))
                diagnostics["with_symbol_inputs" if symbols else "without_symbol_inputs"]+=1
                for s in symbols:
                    if not pair(s):continue
                    q=old.execute('SELECT at,bid,ask FROM ai_quality_quotes WHERE account=? AND server=? AND symbol=? AND at BETWEEN ? AND ? ORDER BY at DESC LIMIT 1',(*key,s,now-120,now)).fetchone()
                    q=dict(q) if q else {}
                    pf=panel.get(s,{})
                    ff=cycle.get('frequency_frames',{}).get(s,{})
                    vf=cycle.get('volume_frames',{}).get(s,{})
                    inc={}
                    for c in cycle.get('candidates',[])+cycle.get('shadow_candidates',[]):
                        if c.get('symbol')==s and c.get('side') in ('BUY','SELL') and c.get('strategy'):
                            inc.setdefault(c['strategy'],{})[c['side']]=c
                    e={'symbol':s,'observation_id':sha256(f'{label}/{s}/{now}'.encode()).hexdigest(),'observed_at':now,
                       'market':cycle.get('market'),'quote':q,'spread_ok':pf.get('spread_ok',ff.get('spread_ok',vf.get('spread_ok'))),
                       'spread_cap_pips':ff.get('spread_cap',vf.get('spread_cap')),
                       'frames':pf,'peer_frames':panel,'context':cycle.get('research_directions',{}).get(s,{}),
                       'frequency_features':ff,'volume_features':vf,'participation':cycle.get('participation_inputs',{}).get(s,{}),
                       'incumbent':inc,'prior':cycle.get('shadow_prior',{}).get(s,{}),
                       'quote_history':[tuple(r) for r in old.execute('SELECT at,bid,ask FROM ai_quality_quotes WHERE account=? AND server=? AND symbol=? AND at BETWEEN ? AND ? ORDER BY at',(*key,s,now-5*3600,now))]}
                    for m in p['modules']:
                        d=evaluate(m['old'],e,now,rmap)
                        from dataclasses import asdict
                        rows.append({'partition':label,'symbol':s,'at':now,**asdict(d)})
                        counts[d.status]+=1
    summary={'status':'ARCHIVED_REPLAY_COMPLETE','cycle_count':ncycles,'cycle_decisions':dict(counts),'cycle_input_diagnostics':dict(diagnostics),
             'rule_predicates':dict(rules_counts),'recorded_trial_predicates':dict(trial_check),
             'evidence_class':'archived_predicate_not_forward_not_profitability','execution':False,
             'limitations':['latest_cycle_only_for_raw_frames','rule_predicate_checks_exclude_historical_pause_and_cooldown','missing_inputs_not_filled']}
    output.mkdir(parents=True,exist_ok=False)
    (output/'summary.json').write_text(canonical(summary),encoding='utf-8')
    (output/'cycle-results.local.json').write_text(canonical(rows),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--lineage',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.snapshot,a.lineage,a.output),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
