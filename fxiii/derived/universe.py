"""Fx_II e1fd145 market_universe.py: 純粋研究判定の移植。"""
import math
from statistics import mean
from collections import defaultdict
CURRENCIES=("EUR","GBP","AUD","NZD","USD","CAD","CHF","MXN","JPY")
# 不明な休場時間を挟む履歴は補間しない。
def scheduled_gap(start,end,sec,offset):
    from ..market_feed import gap_ok
    return offset in (7200,10800) and gap_ok(int(start-sec),int(end),sec,offset)

FRAMES = {'M5':300,'M30':1800,'M15':900,'H1':3600,'H4':14400,'D1':86400,'W1':604800}

def contiguous(b,frame,offset):
    sec=FRAMES[frame]
    return all(y[0]-x[0]==sec or (y[0]-x[0]>sec and (y[0]-x[0])%sec==0
               and scheduled_gap(x[0]+sec,y[0],sec,offset)) for x,y in zip(b,b[1:]))

def panel(data,frame,n=12,target=None):
    """Exact same broker timestamps; no sparse pair is interpolated. Leave target out."""
    windows={s:q['frames'].get(frame,[])[-n-1:] for s,q in data.items() if 'clock_offset' not in q or q['clock_offset'] is not None}
    windows={s:b for s,b in windows.items() if len(b)==n+1 and
             contiguous(b,frame,data[s].get('clock_offset'))}
    if target and target in data and 'clock_offset' in data[target]:
        windows={s:b for s,b in windows.items() if data[s].get('clock_offset')==data[target]['clock_offset']}
    elif not target:
        offsets={data[s].get('clock_offset') for s in windows}
        if len(offsets)>1:return {},{}
    if not windows:return {},{}
    grids=defaultdict(list)
    for s,b in windows.items():grids[tuple(x[0] for x in b)].append(s)
    grid=tuple(x[0] for x in windows.get(target,[])) if target else max(grids,key=lambda g:(len(grids[g]),g[-1]))
    active={s:windows[s] for s in grids.get(grid,[])}
    rets={s:10000*math.log(b[-1][1]/b[0][1]) for s,b in active.items() if s!=target}
    return active,rets

def scores(edges):
    """Equal-edge least squares with zero-mean gauge on connected component.
    Iterative Gauss-Seidel; not treating triangles as independent observations."""
    connected={'USD'}
    for _ in CURRENCIES:
        for s in edges:
            a,b=s[:3],s[3:]
            if a in connected or b in connected:connected.update((a,b))
    neighbors=defaultdict(list)
    for s,r in edges.items():
        a,b=s[:3],s[3:]
        if a in connected and b in connected:
            neighbors[a].append((b,r));neighbors[b].append((a,-r))
    if not neighbors:return {}
    result=dict.fromkeys(sorted(neighbors),0.)
    for _ in range(200):
        previous=result.copy()
        for c in result:
            result[c]=sum(result[b]+r for b,r in neighbors[c])/len(neighbors[c])
        center=sum(result.values())/len(result)
        result={c:v-center for c,v in result.items()}
        if max(abs(result[c]-previous[c]) for c in result)<1e-10:
            break
    return result

def relative(data,frame,symbol,n=12):
    active,edges=panel(data,frame,n=n,target=symbol)
    if symbol not in active:return None
    s=scores(edges);a,b=symbol[:3],symbol[3:]
    if a not in s or b not in s:return None
    closes=active[symbol]
    return s[a]-s[b],closes[-1][0],10000*math.log(closes[-1][1]/closes[0][1])

def persistent_relative(data,frame,symbol,n=12):
    """Two adjacent, non-overlapping return windows; target excluded from each fit."""
    current=relative(data,frame,symbol,n)
    prior={s:dict(q,frames={**q['frames'],frame:q['frames'].get(frame,[])[:-n]}) for s,q in data.items()}
    before=relative(prior,frame,symbol,n)
    if not current or not before or current[0]*before[0]<=0:return None
    # Current target window must begin at the prior target window's close.
    if data[symbol]['frames'][frame][-n-1][0]!=before[1]:return None
    return current,before

def session_signals(q,now):
    # Session first completed M15 bar; require actual time-aligned H1 history.
    from datetime import datetime
    from zoneinfo import ZoneInfo
    m=q['frames'].get('M15',[]);h=q['frames'].get('H1',[])
    if len(m)<2 or len(h)<5 or 'broker' not in q:return
    offset=round((q['broker']-q['at'])/3600)*3600
    if abs(q['broker']-q['at']-offset)>120:return
    for city,zone,hour in [('Tokyo','Asia/Tokyo',9),('London','Europe/London',8),('NY','America/New_York',8)]:
        local=datetime.fromtimestamp(now,ZoneInfo(zone))
        start=local.replace(hour=hour,minute=0,second=0,microsecond=0).timestamp()
        if local.weekday()>=5 or not 900<=now-start<1800:continue
        if m[-1][0]!=start+offset or m[-2][0]!=start+offset-900:continue
        prior=[x for x in h if x[0]+3600<=start+offset][-5:]
        if len(prior)!=5 or prior[-1][0]+3600!=start+offset or any(y[0]-x[0]!=3600 for x,y in zip(prior,prior[1:])):continue
        action=10000*math.log(m[-1][1]/m[-2][1]);trend=10000*math.log(prior[-1][1]/prior[0][1])
        if action and trend:yield 'SESSION/H1/'+city+('/follow' if action*trend>0 else '/fade'),int(start),action,trend
