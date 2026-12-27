"""Fx_II e1fd145 edge_signals.py: 純粋研究判定の移植。"""
from .pullback import sign

ROUND = ('bounce','break','trap')

def rounded(bars, step):
    a,b,c = bars[-3:]
    level = round(b['c']/step)*step
    side = sign(level-a['c'])
    if not side or abs(a['c']-level)>step/2:
        return
    before,after = (side*(v['c']-level) for v in (b,c))
    hit = b['h']>=level if side==1 else b['l']<=level
    if hit and before<=0 and after<before:
        return 'bounce',-side,level
    if before>0 and after>0:
        return 'break',side,level
    if before>0 and after<0:
        return 'trap',-side,level

# edge_signals.py の時刻限定FLOW/SESSION_FADE。気配値履歴は外部から受領し、
# 目標時刻の直後の価格を先読みしない。
from datetime import datetime
from zoneinfo import ZoneInfo
from statistics import mean
from .anchor import frame_bars

SESSION_SPECS={'Tokyo':('Asia/Tokyo',9,6),'London':('Europe/London',8,5),'NY':('America/New_York',8,8)}
FLOW_BOOKS={f'FLOW/{city}/{kind}' for city in SESSION_SPECS for kind in ('follow','fade')}|{f'SESSION_FADE/{city}/{kind}' for city in ('London','NY') for kind in ('early','confirmed')}

def flow(book,frames,quotes,now):
    family,city,kind=book.split('/')
    bars=frame_bars(frames,'M15',16,now)
    if not bars:return None,'M15_missing',None
    price=bars[-1]['c']
    atr=mean(max(b['h'],a['c'])-min(b['l'],a['c']) for a,b in zip(bars[-15:],bars[-14:]))
    if atr<=0:return None,'atr_missing',None
    zone,hour,duration=SESSION_SPECS[city]
    d=datetime.fromtimestamp(now,ZoneInfo(zone))
    start=d.replace(hour=hour,minute=0,second=0,microsecond=0).timestamp()
    if d.weekday()>=5:return 0,'outside_session_window',None
    if family=='FLOW':
        if not 900<=now-start<1800 or frames['M15']['origin']<start+900:return 0,'outside_session_window',None
    elif not 1800<=now-start<4500:return 0,'outside_session_window',None
    def at(t):
        rows=[q for q in quotes if t-120<=q[0]<=t]
        return (rows[-1][1]+rows[-1][2])/2 if rows else None
    base,prev=at(start),at(start-4*3600)
    if base is None or prev is None:return None,'session_reference_quote_missing',None
    if abs(base-prev)<atr or price==base:return 0,'setup_not_met',None
    direction=sign(base-prev)
    if family=='FLOW':
        side=sign(price-base)
        label='follow' if side==direction else 'fade'
        return (side,'session_flow',(start+duration*3600-now)/3600) if label==kind else (0,'setup_not_met',None)
    segment=[b for b in bars if start<=b['t']-frames['M15']['bars'][-1]['t']+frames['M15']['origin']-900<now]
    if len(segment)<2:return None,'session_segment_missing',None
    extreme=max(b['h'] for b in segment) if direction==1 else min(b['l'] for b in segment)
    if direction*(extreme-base)<.5*atr or direction*(price-base)<=0 or direction*(price-segment[-2]['c'])>=0:return 0,'setup_not_met',None
    if kind=='confirmed' and direction*(price-(segment[-2]['l'] if direction==1 else segment[-2]['h']))>=0:return 0,'confirmation_missing',None
    return -direction,'session_fade',3
