# Fx_II e1fd145, fxii/opportunity_research.py — research math only; no I/O.
import math

def finite(v): return type(v) in (int,float) and math.isfinite(v)

def valid(v):
    try:return all(finite(v[k]) for k in ('at','bid','ask')) and 0<v['bid']<=v['ask']
    except (KeyError,TypeError,IndexError):return False

def sign(side):return 1 if side=='BUY' else -1

def middle(q):return (q['bid']+q['ask'])/2

def economics(a,b,side):
    mid=middle(a)
    return (sign(side)*(middle(b)-mid)/mid*10000,
            ((a['ask']-a['bid'])+(b['ask']-b['bid']))/2/mid*10000)

def net(p,c,multiple=1):
    return p-multiple*(c+1) if finite(p) and finite(c) and c>=0 else None
