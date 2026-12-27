"""Fx_II e1fd145 multiscale_pullback.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk

POLICY='multiscale-pullback-v1'

DAY=86400

FRAMES={'M1':60,'M5':300,'M15':900,'M30':1800,'H1':3600,'H4':14400,'D1':DAY,'W1':7*DAY}

PATTERNS={f'FP{i:02}':(a,b,c,h) for i,(a,b,c,h) in enumerate([
    ('M15','M5','M1',.5),('M30','M15','M5',1),('H1','M15','M5',2),
    ('H1','M30','M5',4),('H4','M30','M5',4),('H4','H1','M15',8),
    ('H4','H1','M30',12),('D1','H1','M15',24),('D1','H4','M30',48),
    ('D1','H4','H1',72),('W1','D1','H1',120),('W1','D1','H4',168)],1)}

WEIGHTS={'T01':1.,'T02':.75,'T03':.5,'T04':.25,'T05':0.,'T06':None}

LEVELS={'strict':(80,50,10,3),'balanced':(65,20,5,2),'exploratory':(50,10,3,1)}

MODES=('early','confirmed')

VOLUMES=('without','with')

BOOKS=tuple('/'.join(x) for x in product(PATTERNS,WEIGHTS,LEVELS,MODES,VOLUMES))

def num(v):return type(v) in (int,float) and math.isfinite(v)

def sign(v):return (v>0)-(v<0)

def valid_bar(b):
    return all(num(b.get(k)) for k in ('t','o','h','l','c','v')) and b['t']>0 and 0<b['l']<=min(b['o'],b['c'])<=max(b['o'],b['c'])<=b['h'] and b['v']>=0

def move(bars,n):
    if len(bars)<n+1:return None
    return math.log(bars[-1]['c']/bars[-n-1]['c'])*10000

def scale(bars,n):
    vals=[10000*math.log(b['h']/b['l']) for b in bars[-max(n,10):]]
    return max(.01,st.median(vals))

def features(frames,pattern,level,mode):
    a,b,c,_=PATTERNS[pattern];_,n,m,k=LEVELS[level]
    if any(f not in frames for f in (a,b,c)):return None,'frame_missing'
    A,B,C=[frames[f]['bars'] for f in (a,b,c)]
    if len(A)<n+1 or len(B)<m+1 or len(C)<k+2:return None,'lookback_missing'
    # Trend and correction evaluated at their respective latest closed bars.
    t=move(A,n);p=move(B,m);r=move(C,k)
    s=sign(t)
    if not s or s*p>=0 or s*r<=0:return None,'three_stage_direction'
    # Early: first directional turn following an opposing bar. Confirmed:
    # break of the previous candle extremum in trend direction, with net reversal.
    prior=move(C[:-k],1)
    if not num(prior) or s*prior>=0:return None,'prior_reversal_missing'
    last=C[-1];prev=C[-2]
    if mode=='confirmed' and not (last['c']>prev['h'] if s>0 else last['c']<prev['l']):return None,'confirmation_missing'
    # Score each stage independently. Unfavorable structural stages cannot be offset by AI.
    scores=[min(100,100*abs(x)/(scale(bs,w)*math.sqrt(w))) for x,bs,w in ((t,A,n),(p,B,m),(r,C,k))]
    if min(scores)<40:return None,'structure_floor'
    hist=[x['v'] for x in C[-21:-1]]
    vol=last['v']/st.median(hist) if len(hist)==20 and min(hist)>0 and last['v']>0 else None
    return dict(side='BUY' if s>0 else 'SELL',scores=scores,technical=st.mean(scores),volume_ratio=vol,returns=[t,p,r],lookbacks=[n,m,k]),'ok'

FUND_HORIZON={'M1':15,'M5':15,'M15':15,'M30':60,'H1':60,'H4':240,'D1':1440,'W1':10080}

def fundamental(ctx,pattern,side,now):
    f=ctx.get('fundamental',{})
    flags=f.get('risk_flags',[])
    if not isinstance(flags,list) or any(not isinstance(v,str) or risk(v)>=2 and v!='INSUFFICIENT_EVIDENCE' for v in flags):return None,'material_or_unresolved_risk',{}
    if not (f.get('server_verified') is True and f.get('assessment')=='sufficient' and num(f.get('at')) and 0<=now-f['at']<=7200):return None,'fundamental_unknown',{}
    forecasts=f.get('horizon_forecasts') or {}
    detail={}
    for frame in PATTERNS[pattern][:3]:
        h=FUND_HORIZON[frame];v=forecasts.get(str(h),{})
        if v.get('direction') not in ('BUY','SELL','NEUTRAL') or not num(v.get('confidence')) or not 0<=v['confidence']<=1:continue
        detail[frame]=dict(horizon=h,direction=v['direction'],confidence=v['confidence'],observed_at=f['at'],decision_id=f.get('decision_id'))
    # For large-scale trend, use its corresponding forecast only; lower frames
    # are separately retained and not counted as independent AI votes.
    v=detail.get(PATTERNS[pattern][0])
    if not v:return None,'fundamental_horizon_missing',detail
    score=50 if v['direction']=='NEUTRAL' else 50+50*v['confidence']*(1 if v['direction']==side else -1)
    return score,'ok',detail

def decide(f,why,ctx,pattern,mix,level,volume,now,spread_ok):
    if not spread_ok:return 'blocked','spread_gate',None,None
    for k in ('technical','fundamental'):
        flags=ctx.get(k,{}).get('risk_flags',[])
        if not isinstance(flags,list) or any(not isinstance(v,str) or risk(v)>=2 and v!='INSUFFICIENT_EVIDENCE' for v in flags):return 'blocked','material_or_unresolved_risk',None,None
    if f is None:return ('missing' if why.endswith('missing') and why in ('frame_missing','lookback_missing') else 'abstain'),why,None,None
    if volume=='with':
        if f['volume_ratio'] is None:return 'missing','tick_volume_missing',None,f['side']
        if f['volume_ratio']<1.2:return 'abstain','tick_volume_not_confirmed',None,f['side']
    fs,reason,_=fundamental(ctx,pattern,f['side'],now)
    w=WEIGHTS[mix]
    if w!=1 and fs is None:return 'missing',reason,None,f['side']
    if mix=='T05' and fs<=50:return 'abstain','fundamental_direction_not_aligned',fs,f['side']
    if w is None:
        # Predeclared horizon prior plus confidence-dependent tilt (never learn on holdout).
        base=.75 if PATTERNS[pattern][3]<=4 else .25 if PATTERNS[pattern][3]>=24 else .5
        conf=abs(fs-50)/50
        w=min(.9,max(.1,base+.2*(.5-conf)))
    score=f['technical'] if w==1 else w*f['technical']+(1-w)*fs
    return ('enter' if score>=LEVELS[level][0] else 'abstain'),('threshold_met' if score>=LEVELS[level][0] else 'score_below_threshold'),score,f['side']
