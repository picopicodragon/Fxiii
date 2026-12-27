"""Fx_II e1fd145 pullback_risk_comparison.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk
from ..native.quality import OBS, CRITICAL, UNRESOLVED
from . import pullback as pb
CODES=OBS|CRITICAL|UNRESOLVED

NEVER_RELAX=frozenset(('STALE_PRICE','OTHER_UNRESOLVED'))

def counterfactual(ctx):
    """Copy, never alter original evidence. Change only known material AI risk vetoes."""
    if not isinstance(ctx,dict):return None,[],[]
    copied=dict(ctx);removed=[];original=[]
    for kind in ('technical','fundamental'):
        item=ctx.get(kind,{})
        if not isinstance(item,dict):return None,[],[]
        flags=item.get('risk_flags',[])
        if not isinstance(flags,list) or any(not isinstance(v,str) or v not in CODES for v in flags):return None,[],[]
        original.extend([kind+':'+v for v in flags])
        if any(v in NEVER_RELAX for v in flags):return None,[],original
        keep=[]
        for v in flags:
            if risk(v)>=2 and v!='INSUFFICIENT_EVIDENCE':removed.append(v)
            else:keep.append(v)
        copied[kind]=dict(item,risk_flags=keep)
    return copied,sorted(set(removed)),original

def compare(f,why,ctx,pattern,mix,level,volume,now,spread_ok):
    baseline=pb.decide(f,why,ctx,pattern,mix,level,volume,now,spread_ok)
    if baseline[1]!='material_or_unresolved_risk':return baseline,baseline,[],[]
    candidate,removed,original=counterfactual(ctx)
    if candidate is None or not removed:return baseline,baseline,[],original
    # The original rule is evaluated independently, not replaced. All other feature,
    # spread, freshness, missing-fundamental and score conditions are identical.
    challenger=pb.decide(f,why,candidate,pattern,mix,level,volume,now,spread_ok)
    return baseline,challenger,removed,original
