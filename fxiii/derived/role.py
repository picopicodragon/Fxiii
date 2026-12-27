"""Fx_II e1fd145 pullback_role_matrix.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk
from . import pullback as pb, anchor

PARENT={15:60,60:240,240:1440,1440:10080}

MODES=('PRICE','AI','AI_PRICE','AI_PARENT','AI_BOTH','PRICE_AI_CORR','PRICE_BOTH_CORR')

CONTROLS={'AI':'PRICE','AI_PRICE':'AI','AI_PARENT':'AI','AI_BOTH':'AI',
          'PRICE_AI_CORR':'PRICE','PRICE_BOTH_CORR':'PRICE'}

NEEDS_PARENT={'AI_PARENT','AI_BOTH'}

def modes(pattern):
    span=pb.FUND_HORIZON[pb.PATTERNS[pattern][0]]
    return tuple(m for m in MODES if m not in NEEDS_PARENT or span in PARENT)

BOOKS=tuple('/'.join((p,v,l,m,w)) for p in pb.PATTERNS
            for v,l,m,w in product(modes(p),pb.LEVELS,pb.MODES,pb.VOLUMES))

def reversal_only(frames,pattern,level,mode,side,now):
    # AI replaces only the adjustment input. Fast closed-bar reversal still needs
    # its own preceding adverse bar, direction, strength and optional breakout.
    _,_,c,_=pb.PATTERNS[pattern]
    cutoff,_,_,k=pb.LEVELS[level]
    bars=anchor.frame_bars(frames,c,k+2,now)
    if bars is None:return 'missing','reversal_frame_missing',None,None
    if side*pb.move(bars,k)<=0:return 'abstain','lower_direction_mismatch',None,None
    if side*pb.move(bars[:-k],1)>=0:return 'abstain','prior_reversal_missing',None,None
    prev,last=bars[-2:]
    if mode=='confirmed' and not (last['c']>prev['h'] if side>0 else last['c']<prev['l']):
        return 'abstain','confirmation_missing',None,None
    score=min(100,100*abs(pb.move(bars,k))/(pb.scale(bars,k)*math.sqrt(k)))
    if score<cutoff:return 'abstain','lower_score_below_threshold',score,None
    hist=[b['v'] for b in bars[-21:-1]]
    ratio=last['v']/st.median(hist) if len(hist)==20 and min(hist)>0 and last['v']>0 else None
    return 'enter','threshold_met',score,ratio

def decide(variant,ai,price,parent,correction,frames,pattern,level,mode,now,gate):
    i=variant.startswith('AI')
    side,reason=ai if i else price
    if gate:return 'blocked',gate,None,None,side
    if not side:return ('missing' if side is None else 'abstain'),reason,None,None,side
    checks=[]
    if variant in ('AI_PRICE','AI_BOTH'):checks.append((price,side,'price_anchor'))
    if variant in NEEDS_PARENT:checks.append((parent,side,'parent_ai'))
    if variant in ('PRICE_AI_CORR','PRICE_BOTH_CORR'):checks.append((correction,-side,'correction_ai'))
    for (actual,why),expected,label in checks:
        if actual is None:return 'missing',label+':'+why,None,None,side
        if actual!=expected:return 'abstain',label+':'+(why if not actual else 'direction_mismatch'),None,None,side
    f=reversal_only if variant=='PRICE_AI_CORR' else anchor.lower_frames
    status,reason,score,ratio=f(frames,pattern,level,mode,side,now)
    return status,reason,score,ratio,side

def decisions(frames,ctx,pattern,now):
    upper,b,_,_=pb.PATTERNS[pattern]
    h=pb.FUND_HORIZON[upper]
    # Some Adjacent price frames map to the same forecast, e.g. M30/M15
    # maps to 60/15, H1/M30 maps to 60/60. The latter cannot be
    # a higher AI direction and independent confirmation of a correction.
    bh=pb.FUND_HORIZON[b]
    ai=anchor.ai_horizon(ctx,h,now)
    parent=anchor.ai_horizon(ctx,PARENT[h],now) if h in PARENT else (None,'unsupported_horizon',{})
    corr=anchor.ai_horizon(ctx,bh,now)
    meta=dict(anchor=ai[2],parent=parent[2],correction=corr[2])
    gate=anchor.blocked(ctx,frames.get('spread_ok') is True)
    rows=[]
    for level in pb.LEVELS:
        price=anchor.price_anchor(frames,upper,level,now)
        for variant,mode in product(modes(pattern),pb.MODES):
            status,reason,score,ratio,side=decide(variant,ai[:2],price,parent[:2],corr[:2],frames,pattern,level,mode,now,gate)
            for vol in pb.VOLUMES:
                s,r=status,reason
                if s=='enter' and vol=='with':
                    if ratio is None:s,r='missing','tick_volume_missing'
                    elif ratio<1.2:s,r='abstain','tick_volume_not_confirmed'
                rows.append(('/'.join((pattern,variant,level,mode,vol)),s,r,score,{1:'BUY',-1:'SELL'}.get(side)))
    return rows,meta
