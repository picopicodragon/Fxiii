"""Fx_II e1fd145 relative_volume.py: 純粋研究判定の移植。"""
import math

FRAMES = dict(M5=300, M15=900, M30=1800, H1=3600, H4=14400, D1=86400)

UPPER = dict(M5='M15', M15='H1', M30='H4', H1='H4', H4='D1')

FAMILIES = ('FOLLOW','FADE','DIVERGENCE','CLIMAX','LEAD','PULLBACK','CASCADE','LOW_VOLUME_REVERT',
            'RELATIVE_REVERSE','PROPAGATION_REVERSE','RESIDUAL_REVERT','OVERHEAT_REVERSE')

def finite(x):
    return type(x) in (int,float) and math.isfinite(x)

def sgn(x):
    return (x>0)-(x<0)

def choices(x,v,ca,spread):
    """Frozen hypotheses; base opportunities retained even when volume rejects.
    Raw activity and seasonal activity are never silently pooled in one book."""
    g,p,m,r,scale,up=(x[k] for k in ('gap','prior','medium','residual','scale','upper'))
    h=max(5.,3*(spread+1),scale)
    side=sgn(g)
    growth=abs(g)>abs(p) and g*p>0
    cooling=abs(g)<abs(p) and g*p>0
    reversal=x['last_move']*side<0
    rising=v and v['trend']>=.15
    falling=v and v['trend']<=-.15
    strong_activity=v and v['level']>=2
    low=v and v['level']<=.7
    if abs(g)>=h and growth:
        yield 'FOLLOW',side,rising
        yield 'DIVERGENCE',-side,falling
        yield 'LOW_VOLUME_REVERT',-side,low
        yield 'RELATIVE_REVERSE',-side,True
    if abs(g)>=max(h,1.5*abs(m)) and g*m>0 and reversal:
        yield 'OVERHEAT_REVERSE',-side,True
    if abs(p)>=h and cooling and reversal:
        yield 'FADE',-side,falling
        yield 'CLIMAX',-side,strong_activity
    if abs(r)>=h:
        yield 'LEAD',sgn(r),rising and v['acceleration']>0
        yield 'RESIDUAL_REVERT',sgn(r),True
        if up is not None and abs(up)>=h and up*x['actual']<0:
            yield 'PROPAGATION_REVERSE',-sgn(up-x['actual']),True
    if up is not None and abs(up)>=h and up*g<0 and x['last_move']*up>0:
        yield 'PULLBACK',sgn(up),rising and v['prior_trend']<-.15 and v['acceleration']>0
    if abs(g)>=h and m*g>0:
        yield 'CASCADE',side, (ca['trend']>=.15 and rising) if ca else None
