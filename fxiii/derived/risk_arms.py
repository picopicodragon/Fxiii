"""Fx_II e1fd145 risk_experiment.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk
from . import pullback as pb, risk_comparison as rc

GROUPS={
 'policy_uncertainty':frozenset(('policy_uncertainty',)),
 'intervention':frozenset(('INTERVENTION','intervention_risk','為替介入')),
 'conflicting_trend':frozenset(('conflicting_trend',)),
 'market_context':frozenset(('MARKET_CONTEXT_CONFLICT',)),
 'macro_support':frozenset(('insufficient_macro_support',)),
}

ARMS=('control','all','policy_penalty10','policy_half_hold','cost_2x','cost_2x_volume')+tuple(f'{a}:{g}' for g in GROUPS for a in ('base','only','full','retain'))

def modified(ctx,remove):
    return {**ctx, **{k:dict(ctx.get(k,{}), risk_flags=[v for v in ctx.get(k,{}).get('risk_flags',[]) if v not in remove]) for k in ('technical','fundamental')}}

def decisions(f,why,ctx,pattern,mix,level,volume,now,spread_ok,spread_bp,range_bp):
    horizon=pb.PATTERNS[pattern][3]
    def run(c):return pb.decide(f,why,c,pattern,mix,level,volume,now,spread_ok)
    control=run(ctx)
    copy,removed,_=rc.counterfactual(ctx)
    removed=set(removed)
    full=run(copy) if copy is not None and removed else control
    yield 'control',control,horizon
    yield 'all',full,horizon
    # Both contrasts are prospective; only=remove one group, retain=add one
    # back to the full counterfactual. Applicable flags must be present.
    if copy is not None:
        for group,codes in GROUPS.items():
            selected=removed&codes
            if not selected:continue
            yield 'base:'+group,control,horizon
            yield 'full:'+group,full,horizon
            yield 'only:'+group,run(modified(ctx,selected)),horizon
            yield 'retain:'+group,run(modified(ctx,removed-selected)),horizon
        if removed&GROUPS['policy_uncertainty']:
            result=run(modified(ctx,removed&GROUPS['policy_uncertainty']))
            if result[0]=='enter' and result[2]-10<pb.LEVELS[level][0]:
                penalty=('abstain','policy_penalty_below_threshold',result[2]-10,result[3])
            else:penalty=result
            yield 'policy_penalty10',penalty,horizon
            yield 'policy_half_hold',result,horizon/2
    # Cost hurdle applied to the same all-known-veto comparison, before entry:
    # median trigger bar range is opportunity scale, NOT an expected return.
    cost=full
    if full[0]=='enter' and (not pb.num(range_bp) or range_bp<2*(spread_bp+1)):
        cost=('abstain','range_below_stress_cost',full[2],full[3])
    yield 'cost_2x',cost,horizon
    v=cost
    if cost[0]=='enter' and (not pb.num(f.get('volume_ratio')) or f['volume_ratio']<1.2):
        v=('abstain','volume_confirmation_missing',cost[2],cost[3])
    yield 'cost_2x_volume',v,horizon
