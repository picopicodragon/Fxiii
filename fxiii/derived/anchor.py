"""Fx_II e1fd145 pullback_ai_anchor.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk
from . import pullback as pb

POLICY = 'pullback-ai-anchor-v1'

SOURCES = ('AI', 'PRICE')

CONFIDENCE_MIN = .60

BOOKS = tuple('/'.join(k) for k in product(pb.PATTERNS,SOURCES,pb.LEVELS,pb.MODES,pb.VOLUMES))

def ai_anchor(ctx, timeframe, now):
    return ai_horizon(ctx,pb.FUND_HORIZON[timeframe],now)

def ai_horizon(ctx,h,now):
    f = ctx.get('fundamental',{})
    if not (f.get('server_verified') is True and f.get('assessment')=='sufficient'
            and pb.num(f.get('at')) and 0<=now-f['at']<=7200):
        return None,'ai_unverified_stale_or_missing',{}
    forecasts=f.get('horizon_forecasts')
    v=forecasts.get(str(h),{}) if isinstance(forecasts,dict) else {}
    if not isinstance(v,dict) or v.get('direction') not in ('BUY','SELL','NEUTRAL') or not pb.num(v.get('confidence')) or not 0<=v['confidence']<=1:
        return None,'ai_horizon_missing',{}
    detail=dict(horizon_minutes=h,direction=v['direction'],confidence=v['confidence'],at=f['at'],decision_id=f.get('decision_id'))
    if v['direction']=='NEUTRAL':return 0,'ai_neutral',detail
    if v['confidence']<CONFIDENCE_MIN:return 0,'ai_low_confidence',detail
    return (1 if v['direction']=='BUY' else -1),'ok',detail

def frame_bars(frames,frame,n,now):
    item=frames.get(frame,{})
    bars=item.get('bars',[])
    origin=item.get('origin')
    if not pb.num(origin) or not 0<=now-origin<=pb.FRAMES[frame]+180 or len(bars)<n:
        return None
    used=bars[-max(n,21):]
    return used if all(pb.valid_bar(b) for b in used) else None

def lower_frames(frames,pattern,level,mode,side,now):
    # No access to the higher price frame in the AI branch.
    _,b,c,_=pb.PATTERNS[pattern]
    cutoff,_,m,k=pb.LEVELS[level]
    B=frame_bars(frames,b,m+1,now); C=frame_bars(frames,c,k+2,now)
    if B is None or C is None:return 'missing','lower_frame_missing',None,None
    p,r,prior=pb.move(B,m),pb.move(C,k),pb.move(C[:-k],1)
    if side*p>=0 or side*r<=0:return 'abstain','lower_direction_mismatch',None,None
    if side*prior>=0:return 'abstain','prior_reversal_missing',None,None
    prev,last=C[-2:]
    if mode=='confirmed' and not (last['c']>prev['h'] if side>0 else last['c']<prev['l']):
        return 'abstain','confirmation_missing',None,None
    values=[min(100,100*abs(x)/(pb.scale(bs,w)*math.sqrt(w))) for x,bs,w in ((p,B,m),(r,C,k))]
    score=st.mean(values)
    if min(values)<40 or score<cutoff:return 'abstain','lower_score_below_threshold',score,None
    hist=[bar['v'] for bar in C[-21:-1]]
    ratio=last['v']/st.median(hist) if len(hist)==20 and min(hist)>0 and last['v']>0 else None
    return 'enter','threshold_met',score,ratio

def price_anchor(frames,frame,level,now):
    _,n,_,_=pb.LEVELS[level]
    a=frame_bars(frames,frame,n+1,now)
    if a is None:return None,'upper_frame_missing'
    move=pb.move(a,n)
    return (pb.sign(move),'ok') if 100*abs(move)/(pb.scale(a,n)*math.sqrt(n))>=40 else (0,'upper_structure_floor')

def blocked(ctx,spread_ok):
    if not spread_ok:return 'spread_gate'
    for kind in ('fundamental','technical'):
        flags=ctx.get(kind,{}).get('risk_flags',[])
        if not isinstance(flags,list) or any(not isinstance(f,str) or risk(f)>=2 and f!='INSUFFICIENT_EVIDENCE' for f in flags):
            return 'material_or_unresolved_risk'
    return None

def decisions(frames,ctx,pattern,now):
    upper=pb.PATTERNS[pattern][0]
    gate=blocked(ctx,frames.get('spread_ok') is True)
    a,ar,meta=ai_anchor(ctx,upper,now)
    rows=[]
    for level,mode in product(pb.LEVELS,pb.MODES):
        for source,(side,reason) in zip(SOURCES,[(a,ar),price_anchor(frames,upper,level,now)]):
            status,score,ratio=('blocked',None,None) if gate else ('missing',None,None) if side is None else ('abstain',None,None)
            if gate:reason=gate
            elif side:status,reason,score,ratio=lower_frames(frames,pattern,level,mode,side,now)
            label={1:'BUY',-1:'SELL'}.get(side)
            for vol in pb.VOLUMES:
                s,r=status,reason
                if s=='enter' and vol=='with':
                    if ratio is None:s,r='missing','tick_volume_missing'
                    elif ratio<1.2:s,r='abstain','tick_volume_not_confirmed'
                rows.append(('/'.join((pattern,source,level,mode,vol)),s,r,score,label))
    return rows,meta
