"""Fx_II e1fd145 market_mood.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk
from . import pullback as pb, anchor

STRATEGIES=('A_TREND','B_LEAD','C_REVERSAL','D_CARRY','E_ROLLOVER','F_PULLBACK',
            'G_FUND','H_TECH','I_HORIZON','J_DIVERGENCE','K_PROPAGATION','L_ADAPTIVE')

MODES=('BASE','RANK','FILTER','BASE_EXCLUDED')

BOOKS=tuple('/'.join(k) for k in product(STRATEGIES,MODES))

PB_BOOKS=tuple('/'.join(k) for k in product(pb.PATTERNS,('PRICE','MOOD'),pb.LEVELS,pb.MODES,pb.VOLUMES))

def shape(bars,n):
    if len(bars)<n:return dict(state='unknown',reason='short_history')
    bars=bars[-n:]
    if not all(pb.valid_bar(b) for b in bars) or any(a['t']>=b['t'] for a,b in zip(bars,bars[1:])):
        return dict(state='unknown',reason='invalid_closed_bars')
    x=(n-1)/2
    y=[math.log(b['c']) for b in bars]
    range_log=max(1e-6,st.median(math.log(b['h']/b['l']) for b in bars))
    slope=sum((i-x)*v for i,v in enumerate(y))/sum((i-x)**2 for i in range(n))
    strength=slope*(n-1)/range_log
    size=max(3,n//3)
    shifts=[(st.median(math.log(b[k]) for b in bars[-size:])-st.median(math.log(b[k]) for b in bars[:size]))/range_log for k in ('h','l')]
    state='up' if strength>=1 and min(shifts)>=.25 else 'down' if strength<=-1 and max(shifts)<=-.25 else 'flat' if abs(strength)<.5 and max(map(abs,shifts))<.5 else 'mixed'
    return dict(state=state,trend_span_ranges=round(strength,3),high_shift_ranges=round(shifts[0],3),low_shift_ranges=round(shifts[1],3),bars=n)

def tick_trend(bars,frame):
    """Compare disjoint blocks of closed ticks, not traded volume or order flow."""
    width=6 if frame=='H4' else 5
    ticks=[b.get('v') for b in bars[-2*width:]]
    if len(ticks)!=2*width or not all(pb.num(v) and v>0 for v in ticks):
        return dict(tick_trend='unknown',tick_change_pct=None)
    prior=st.median(ticks[:width])
    recent=st.median(ticks[width:])
    trend='rising' if 10*recent>=11*prior else 'falling' if 10*recent<=9*prior else 'stable'
    return dict(tick_trend=trend,tick_change_pct=round(100*(recent/prior-1),2),
                tick_window=width,tick_previous=prior,tick_recent=recent)

def frame_shape(frames,frame,now,n=20):
    bars=anchor.frame_bars(frames,frame,n,now)
    if bars is None:
        return dict(state='unknown',reason='missing_stale_or_short',tick_trend='unknown',tick_change_pct=None,strength='unknown')
    price=shape(bars,n)
    volume=tick_trend(bars,frame)
    strength={'rising':'strong','falling':'weak','stable':'normal'}.get(volume['tick_trend'],'unknown')
    if price['state'] not in ('up','down'):
        strength='unknown' if price['state']=='unknown' else 'neutral'
    return dict(price,closed_at=frames[frame]['origin'],strength=strength,**volume)

def overview(frames,now):
    d1=frame_shape(frames,'D1',now);h4=frame_shape(frames,'H4',now)
    states={d1['state'],h4['state']}
    state=next(iter(states)) if len(states)==1 else 'unknown' if 'unknown' in states else 'mixed'
    return dict(state=state,D1=d1,H4=h4)

def pb_decisions(frames,ctx,pattern,now):
    upper=pb.PATTERNS[pattern][0]
    gate=anchor.blocked(ctx,frames.get('spread_ok') is True)
    rows=[];meta={}
    for level,mode in product(pb.LEVELS,pb.MODES):
        n=pb.LEVELS[level][1]+1
        mood=frame_shape(frames,upper,now,n)
        meta[level]=mood
        side={'up':1,'down':-1,'flat':0,'mixed':0}.get(mood['state'])
        for variant,(side,reason) in (('PRICE',anchor.price_anchor(frames,upper,level,now)),('MOOD',(side,'mood_'+mood['state']))):
            if gate:status,reason,score,ratio='blocked',gate,None,None
            elif side is None:status,score,ratio='missing',None,None
            elif not side:status,score,ratio='abstain',None,None
            else:status,reason,score,ratio=anchor.lower_frames(frames,pattern,level,mode,side,now)
            for volume in pb.VOLUMES:
                s,r=status,reason
                if s=='enter' and volume=='with':
                    if ratio is None:s,r='missing','tick_volume_missing'
                    elif ratio<1.2:s,r='abstain','tick_volume_not_confirmed'
                rows.append(('/'.join((pattern,variant,level,mode,volume)),s,r,score,{1:'BUY',-1:'SELL'}.get(side)))
    return rows,meta

def relative(row,moods):
    state=moods.get(row['symbol'],{}).get('state','unknown')
    return ('unknown' if state=='unknown' else 'neutral' if state in ('flat','mixed') else
            'aligned' if (state,row['side']) in (('up','BUY'),('down','SELL')) else 'opposed')

def permitted(row,moods):
    strategy=row['strategy']; relation=relative(row,moods)
    if strategy=='C_REVERSAL':
        # Strong counter-trend reversal candidates are screened, not forbidden:
        # require a positive cost/stress scenario and a larger stress cushion.
        if relation=='opposed':
            stress=row.get('stress_jpy');net=row.get('net_jpy')
            return pb.num(stress) and pb.num(net) and net>0 and stress>=.5*net
        return True
    if strategy in ('A_TREND','F_PULLBACK'):
        # D1 direction can suffice during an H4 pullback, but not if D1 is unknown.
        d1=moods.get(row['symbol'],{}).get('D1',{}).get('state')
        return relation=='aligned' or (strategy=='F_PULLBACK' and relation=='neutral'
                                      and (d1,row['side']) in (('up','BUY'),('down','SELL')))
    if strategy in ('D_CARRY','E_ROLLOVER'):return relation not in ('opposed','unknown')
    # Do not veto independent hypotheses solely with this price descriptor.
    return True

def selections(rows,moods):
    if not rows:return {m:None for m in MODES}
    def pick(items,rank=False):
        def score(r):
            raw=r['score_jpy']
            relation=relative(r,moods)
            # Bounded 10% tilt, not a calibrated return forecast.
            weight={'aligned':1.1,'opposed':.9}.get(relation,1)
            return (raw*weight if rank else raw,r['symbol'],r['side'])
        return max(items,key=score,default=None)
    base=pick(rows)
    return {'BASE':base,'RANK':pick(rows,True),'FILTER':pick([r for r in rows if permitted(r,moods)]),
            'BASE_EXCLUDED':None if permitted(base,moods) else base}
