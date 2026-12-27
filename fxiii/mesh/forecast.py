# Fx_II e1fd145, fxii/directional_validation.py — research math only; no I/O.
import math, hashlib, statistics as st
from collections import defaultdict
from . import economics as opp

MODELS=('zero','momentum','reversal','cross_currency','ridge','cross_ridge','regime_ridge','ensemble','random_control')

def ret(a,b):
    return (opp.middle(b)/opp.middle(a)-1)*10000

def bounded(x):
    return max(-8.,min(8.,x))

def fit(samples,x):
    """Small deterministic ridge regression, intercept unpenalized."""
    if len(samples)<60:return None
    p=len(x)+1
    a=[[0.]*p for _ in range(p)];b=[0.]*p
    for features,y in samples:
        v=[1.,*features]
        for i in range(p):
            b[i]+=v[i]*y
            for j in range(p):a[i][j]+=v[i]*v[j]
    for i in range(1,p):a[i][i]+=20.
    for i in range(p):
        k=max(range(i,p),key=lambda j:abs(a[j][i]))
        a[i],a[k]=a[k],a[i];b[i],b[k]=b[k],b[i]
        d=a[i][i]
        if abs(d)<1e-12:return None
        a[i]=[v/d for v in a[i]];b[i]/=d
        for j in range(p):
            if j==i:continue
            f=a[j][i];a[j]=[v-f*w for v,w in zip(a[j],a[i])];b[j]-=f*b[i]
    return max(-150.,min(150.,sum(v*w for v,w in zip([1.,*x],b))))

def feature_set(prices,symbol):
    q=prices[symbol]
    a,b=symbol[:3],symbol[3:]
    # Currency factors estimated from other direct pair moves only; exclude
    # target pair to prevent a tautological cross signal. No synthetic quotes.
    scores=defaultdict(list)
    for s,v in prices.items():
        if s==symbol:continue
        r=v['r15'];scores[s[:3]].append(r);scores[s[3:]].append(-r)
    cross=st.mean(scores[a])-st.mean(scores[b]) if min(len(scores[a]),len(scores[b]))>=2 else None
    residual=cross-q['r15'] if cross is not None else None
    spread=q['spread'];regime='volatile' if abs(q['r60'])>=20 else 'normal'
    x=[bounded(v/10) for v in (q['r5'],q['r15'],q['r60'],spread)]
    cx=x+[bounded(cross/10),bounded(residual/10)] if cross is not None else None
    return dict(x=x,cross_x=cx,cross=cross,residual=residual,regime=regime,spread=spread,**{k:q[k] for k in ('r5','r15','r60')})

def prediction(f,samples,seed=''):
    x=f['x'];s=[(r[0],r[1]) for r in samples]
    reg=[(r[0],r[1]) for r in samples if r[2]==f['regime']]
    cross_samples=[(r[4],r[1]) for r in samples if len(r)>4 and r[4] is not None]
    ridge=fit(s,x);regime=fit(reg,x);cross_model=fit(cross_samples,f['cross_x']) if f.get('cross_x') is not None else None
    # These are hypotheses, not assumed successful regressors.
    vals=dict(zero=0.,momentum=f['r15'],reversal=-f['r15'],cross_currency=f['residual'],ridge=ridge,cross_ridge=cross_model,regime_ridge=regime)
    vals['ensemble']=st.mean([v for v in (ridge,f['r15'],f['residual'],regime,cross_model) if v is not None]) if ridge is not None else None
    # Empirical model-scale uncertainty: probability only where a sufficient
    # past sample exists, using a fixed logistic link and past label scale.
    scale=max(1.,st.median(abs(b) for _,b in s)) if len(s)>=60 else None
    result={}
    for name,v in vals.items():
        if v is None:continue
        p=.5 if name=='zero' else 1/(1+math.exp(-max(-30.,min(30.,v/scale)))) if scale else None
        # Two-cost hurdle is frozen before entry; realized costs are assessed
        # independently at settlement. Zero model is a no-trade baseline.
        side='BUY' if v>2*(f['spread']+1) else 'SELL' if v<-2*(f['spread']+1) else 'HOLD'
        result[name]=dict(expected_bp=v,prob_up=p,action=side)
    # Fixed non-predictive direction control, no fitting.
    coin=hashlib.sha256(seed.encode()).digest()[0]%2
    result['random_control']=dict(expected_bp=0.,prob_up=.5,action='BUY' if coin else 'SELL',direction=1 if coin else -1)
    return result
