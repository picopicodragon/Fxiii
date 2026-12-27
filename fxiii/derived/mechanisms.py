"""Fx_II e1fd145 new_mechanisms.py: 純粋研究判定の移植。"""
from statistics import median
from .anchor import frame_bars
from .pullback import sign,num

BOOKS=('MICRO/absorption','MICRO/impact','AUCTION/acceptance','LIQUIDITY/reopen','GAP_INTRADAY/repair','ASYMMETRY/semivariance')

H=3600

def signals(quotes,s,now,frames,health):
    b=frame_bars(frames,'M15',21,now)
    if not b or any(y['t']-x['t']!=900 for x,y in zip(b,b[1:])):
        health['MECHANISM']='missing_contiguous_M15';return
    origin=frames['M15']['origin']
    # Only actual closed series, origin is close of last bar.
    if b[-1]['t']+900-origin not in (0,7200,10800):
        health['MECHANISM']='close_mismatch';return
    old=b[:-1];last=b[-1];prev=b[-2]
    scale=median(x['h']-x['l'] for x in old)
    volume=median(x['v'] for x in old)
    # Price-only mechanisms do not require volume; the previous contiguous
    # close is observed, not inferred from a later repair.
    if scale>0:
        gap=last['o']-prev['c']
        direction=sign(gap)
        remaining=direction*(last['c']-prev['c'])
        if direction and abs(gap)>=.5*scale and .25*abs(gap)<=remaining<=.75*abs(gap):
            yield 'GAP_INTRADAY/repair',-direction,origin,2*H,dict(target=prev['c'],line=last['h'] if direction>0 else last['l'],mechanism='intraday_gap_partial_repair',min_room_bp=10000*remaining/last['c'])
        changes=[y['c']-x['c'] for x,y in zip(b,b[1:])]
        pos=sum(x*x for x in changes if x>0);neg=sum(x*x for x in changes if x<0)
        if pos and neg and abs(sum(changes))<=scale and max(pos,neg)>=2.5*min(pos,neg):
            side=1 if pos>neg else -1
            yield 'ASYMMETRY/semivariance',side,origin,4*H,dict(line=last['c']-side*scale,mechanism='directional_variance_without_drift')
    if scale<=0 or volume<=0 or last['v']<=0:
        health['MECHANISM']='missing_volume_or_range';return
    health['MECHANISM']='ready'
    rng=last['h']-last['l']; change=last['c']-last['o']
    if rng>0 and last['v']>=1.8*volume and rng<=scale and abs(change)<=.3*rng:
        # Heavy activity but limited displacement after directional impulse.
        direction=sign(prev['c']-prev['o'])
        if direction and abs(prev['c']-prev['o'])>=scale:
            yield 'MICRO/absorption',-direction,origin,4*H,dict(target=prev['o'],line=last['h'] if direction>0 else last['l'],mechanism='activity_without_displacement')
    if abs(change)>=1.5*scale and last['v']<=.7*volume:
        # Thin price displacement, mean reversion vs continuation control.
        yield 'MICRO/impact',-sign(change),origin,2*H,dict(target=last['o'],line=last['h'] if change>0 else last['l'],mechanism='thin_price_impact')
    prior=b[:-4];recent=b[-4:]
    hi=max(x['h'] for x in prior);lo=min(x['l'] for x in prior)
    # Residence outside earlier value interval, not a single breakout bar.
    for side,line in ((1,hi),(-1,lo)):
        if all(side*(x['c']-line)>0 for x in recent) and sum(side*(x['o']-line)>0 for x in recent)>=2:
            if abs(last['c']-line)<=3*scale:
                yield 'AUCTION/acceptance',side,origin,6*H,dict(line=line,mechanism='residence_outside_value')
    # Local quote-quality dynamics: recovery following abnormal spread,
    # compare signed move between pre-shock and recovered midpoint.
    quotes=[r for r in quotes if now-1800<=r[0]<=now]
    q=[(r[0],(r[1]+r[2])/2,r[2]-r[1]) for r in quotes if all(num(v) for v in r) and r[1]>0 and r[2]>r[1]]
    if len(q)<20 or now-q[-1][0]>120 or any(y[0]-x[0]>120 for x,y in zip(q,q[1:])):return
    n=median(x[2] for x in q[:-5]);i=max(range(5,len(q)-3),key=lambda j:q[j][2])
    if n>0 and q[i][2]>=3*n and max(x[2] for x in q[-3:])<=1.25*n:
        displacement=q[-1][1]-q[i-1][1]
        if abs(displacement)>=.5*scale:
            yield 'LIQUIDITY/reopen',-sign(displacement),q[i][0],2*H,dict(target=q[i-1][1],mechanism='spread_normalization')
