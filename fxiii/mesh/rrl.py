# Fx_II e1fd145, fxii/rrl_research.py — research math only; no I/O.
import math
from . import core as m, economics as opp

MODELS = ('RRL_PROFIT','RRL_SHARPE','RRL_DOWNSIDE','RRL_REGIME','RRL_EXIT','RRL_MESH','RRL_MULTIPAIR')

CONTROLS = ('ZERO','MOMENTUM','REVERSAL','RANDOM')

MIN_TRAIN = 60

def sign(v):
    return (v > 0) - (v < 0)

def clip(v, lim=5.):
    return max(-lim, min(lim, v))

def phase_for(start, bucket):
    elapsed = bucket//24 - int(start//m.DAY)
    if elapsed == 7:
        return 'embargo'
    return 'holdout' if elapsed >= 8 and elapsed%2 == 0 else 'training'

def initial(n):
    # Fixed modest momentum seed; no random tuning or test-period search.
    return dict(w=[0.,0.,.1]+[0.]*(n-3),n=0,a=0.,b=0.,down=0.,known_at=None)

def vector(model, f):
    x=[1.,*f['local']]
    if model == 'RRL_REGIME':
        x += [float(f['volatile']), f['local'][1]*float(f['volatile'])]
    elif model == 'RRL_MULTIPAIR':
        if f['cross'] is None:return None
        x += f['cross']
    elif model == 'RRL_MESH':
        if f['mesh'] is None:return None
        x += f['mesh']
    return x

def decision(w, x, previous=0., derivative=None, exit_only=False):
    """Full derivative through previous exposure; only the last weight recurs."""
    z=sum(a*b for a,b in zip(w,[*x,previous]))
    t=math.tanh(z)
    dp=derivative or [0.]*len(w)
    dt=[(1-t*t)*(v+w[-1]*d) for v,d in zip([*x,previous],dp)]
    if exit_only:
        # No reversal or increase in this arm; learn how much of entry to retain.
        fraction=max(0.,(t+.5)/1.5)
        return previous*fraction, [d*fraction+(previous*g/1.5 if fraction>0 else 0.) for d,g in zip(dp,dt)]
    # Piecewise differentiable dead zone allows exact neutral exposure.
    if abs(t)<=.05:return 0.,[0.]*len(w)
    return sign(t)*(abs(t)-.05)/.95,[g/.95 for g in dt]

def utility_gradient(model, state, reward):
    """Derivative w.r.t. current return, using moments strictly before reward."""
    a,b,down=state['a'],state['b'],state['down']
    if state['n']<10 or model=='RRL_PROFIT':return 1.
    if model=='RRL_SHARPE':
        return clip((b-a*reward)/max(.25,b-a*a)**1.5, 4.)
    # Differential downside ratio, zero target; denominator floor is explicit.
    if model in ('RRL_DOWNSIDE','RRL_EXIT','RRL_REGIME','RRL_MESH','RRL_MULTIPAIR'):
        return clip(1/math.sqrt(max(.25,down))-a*min(0.,reward)/max(.25,down)**1.5,4.)
    return 1.

def reward(a,b,c,f,g):
    """Three actual forward quote legs; 0.5 bp assumed friction per unit turnover."""
    mid=opp.middle(a)
    r1=(opp.middle(b)-mid)/mid*10000
    r2=(opp.middle(c)-opp.middle(b))/mid*10000
    ca,cb,cc=[(q['ask']-q['bid'])/2/mid*10000+.5 for q in (a,b,c)]
    cost=abs(f)*ca+abs(g-f)*cb+abs(g)*cc
    gross=f*r1+g*r2
    # Subgradient of absolute turnover at zero is zero.
    df=r1-ca*sign(f)+cb*sign(g-f)
    dg=r2-cb*sign(g-f)-cc*sign(g)
    return dict(gross=gross,cost=cost,net=gross-cost,stress2=gross-2*cost,stress3=gross-3*cost,
                turnover=abs(f)+abs(g-f)+abs(g),active=bool(abs(f)>1e-8 or abs(g)>1e-8),df=df,dg=dg)

def update(model,state,first,second,out,now):
    r=out['net']
    scale=utility_gradient(model,state,r)
    # Fixed small step, clipped gradient, bounded weights; no trial search.
    grad=[(out['df']*a+out['dg']*b)*scale for a,b in zip(first['derivative'],second['derivative'])]
    return dict(w=[clip(w+.002*clip(g,10.)-.00002*w,2.) for w,g in zip(state['w'],grad)],
                n=state['n']+1,a=.98*state['a']+.02*r,b=.98*state['b']+.02*r*r,
                down=.98*state['down']+.02*min(0.,r)**2,known_at=now)
