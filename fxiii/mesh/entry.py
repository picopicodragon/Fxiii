# Fx_II e1fd145, fxii/entry_timing.py — research math only; no I/O.
import hashlib
from . import economics as opp

GRACE = 120

DELAYS = (60, 180, 300, 600, 900, 1800, 3600)

CONDITIONAL = ('SPREAD', 'CONFIRM', 'PULLBACK', 'JOINT', 'ACTIVITY_RELATIVE')

def policies(horizon):
    return ('IMMEDIATE','SKIP','RANDOM_DELAY',*(f'WAIT_{d//60}M' for d in DELAYS if d+GRACE<horizon),
            *CONDITIONAL)

def point(quotes, target, strict=False):
    return next((q for q in quotes if (q['at']>target if strict else q['at']>=target)
                 and q['at']<=target+GRACE),None)

def spread(q):
    return q['ask']-q['bid']

def pay(a,b,side,reason):
    p,c=opp.economics(a,b,side)
    return dict(status='filled',at=a['at'],exit_at=b['at'],reason=reason,
                ev=opp.net(p,c),stress2=opp.net(p,c,2),stress3=opp.net(p,c,3))

def cancelled(at,reason):
    return dict(status='cancelled',at=at,reason=reason,ev=0.,stress2=0.,stress3=0.)

def missing(reason):
    return dict(status='missing',reason=reason,ev=None,stress2=None,stress3=None)

def confirm_context(contexts, timestamp, side):
    # Context was observed in a completed core cycle; never use a later update.
    row=next((r for r in reversed(contexts) if r['at']<=timestamp),None)
    if not row or timestamp-row['at']>180:return None
    f=row['features'];rel=f.get('relative')
    origin=f.get('activity_origin');slope=f.get('activity_slope');ratio=f.get('activity_ratio')
    if not all(opp.finite(v) for v in (rel,origin,slope,ratio)) or not 0<=timestamp-origin<900:return None
    return opp.sign(side)*rel>0 and slope>0 and ratio>=1

def evaluate(quotes,contexts,at,horizon,side,atr,seed):
    """Immutable fixed horizon, sampled fills. Gaps before trigger cannot cancel/fill."""
    names=policies(horizon)
    out={name:missing('entry_or_exit_missing') for name in names}
    if side not in ('BUY','SELL') or not opp.finite(atr) or atr<=0:return out
    q=sorted((v for v in quotes if opp.valid(v) and at<v['at']<=at+horizon+GRACE),key=lambda v:v['at'])
    a,b=point(q,at,True),point(q,at+horizon)
    if not a or not b or a['at']>=b['at']:return out
    out['IMMEDIATE']=pay(a,b,side,'immediate');out['SKIP']=cancelled(at,'skip')
    ds=(0,*(d for d in DELAYS if d+GRACE<horizon))
    delay=ds[int(hashlib.sha256(seed.encode()).hexdigest()[:8],16)%len(ds)]
    if delay==0:out['RANDOM_DELAY']=dict(out['IMMEDIATE'],reason='fixed_random_0m')
    for name in names:
        if name in ('IMMEDIATE','SKIP') or name=='RANDOM_DELAY' and delay==0:continue
        fixed=delay if name=='RANDOM_DELAY' else int(name[5:-1])*60 if name.startswith('WAIT_') else None
        # Pure fixed delay comparator; no hidden timing veto.
        if fixed is not None:
            w=point(q,at+fixed)
            if w and w['at']<b['at']:out[name]=pay(w,b,side,'fixed_delay')
            else:out[name]=missing('delay_quote_missing')
            continue
        end=at+min(1800,horizon-GRACE-60)
        if end<=a['at']:out[name]=missing('no_wait_window');continue
        # Sequential trigger, no future extrema or later signal values.
        last=a; pulled=False; low=0.; context_known=False; gap=False; decided=False
        for w in q:
            if w['at']<=a['at']:continue
            if w['at']>end or w['at']>=b['at']:break
            if w['at']-last['at']>GRACE:gap=True;break
            last=w
            move=opp.sign(side)*(opp.middle(w)-opp.middle(a))/atr
            if move<=-.5 or move>=.75:
                out[name]=cancelled(w['at'],'adverse_move' if move<=-.5 else 'missed_chase_limit');decided=True;break
            low=min(low,move);pulled=pulled or low<=-.15
            # 20% spread contraction, or no widening for confirmation.
            tight=spread(w)<=.8*spread(a)
            acceptable=spread(w)<=spread(a)
            confirm=move>=.15
            rebound=pulled and move-low>=.15 and move<=.35
            context=confirm_context(contexts,w['at'],side) if name=='ACTIVITY_RELATIVE' else None
            context_known=context_known or context is not None
            if name=='ACTIVITY_RELATIVE' and acceptable and confirm and context is None:
                out[name]=missing('activity_relative_missing_at_trigger');decided=True;break
            trigger={'SPREAD':tight,'CONFIRM':acceptable and confirm,
                     'PULLBACK':acceptable and rebound,'JOINT':tight and confirm,
                     'ACTIVITY_RELATIVE':acceptable and confirm and context is True}[name]
            if trigger:out[name]=pay(w,b,side,name.lower());decided=True;break
        if decided:continue
        if gap or end-last['at']>GRACE:out[name]=missing('wait_path_gap')
        elif name=='ACTIVITY_RELATIVE' and not context_known:out[name]=missing('activity_relative_missing')
        else:out[name]=cancelled(end,'wait_expired')
    return out
