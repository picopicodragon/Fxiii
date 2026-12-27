"""Fx_II e1fd145 volume_research.py: 純粋研究判定の移植。"""
from collections import defaultdict
import math, statistics as st
from itertools import product
from ..native.quality import risk
from .frequency import number as num

DAY=86400

FRAMES={'M5':5,'M15':15,'M30':30,'H1':60,'H4':240,'D1':1440}

FAMILIES=('V_BREAKOUT','V_COMPRESSION','V_EXPANSION','V_DECAY','V_CLIMAX','V_DIVERGENCE',
          'V_SESSION','V_VWAP','V_PROFILE','V_FUTURES_OI')

COMPARE_FRAMES=(15,30,60)

FEATURES={'vol_ratio':(0,1000),'vol_slope':(-100,100),'vol_ma_ratio':(0,1000),
          'vol_rank':(0,1),'vol_session_ratio':(0,1000),'vol_mfi':(0,100),
          'vol_obv_norm':(-1,1),'vol_vwap_bp':(-5000,5000),'vol_profile_bp':(-5000,5000)}

def sign(v):return 1 if v>0 else -1 if v<0 else 0

def mean(v):return st.mean(v) if v else None

def valid(b):
    return all(num(b.get(k)) for k in ('t','o','h','l','c','v')) and 0<b['l']<=min(b['o'],b['c'])<=max(b['o'],b['c'])<=b['h'] and 0<=b['v']<=10**9 and int(b['v'])==b['v']

def aggregate30(bars,offset):
    by={b['t']:b for b in bars if valid(b)};out=[]
    for t,a in sorted(by.items()):
        if (t-offset)%1800 or t+900 not in by:continue
        b=by[t+900]
        out.append(dict(t=t,o=a['o'],h=max(a['h'],b['h']),l=min(a['l'],b['l']),c=b['c'],v=a['v']+b['v']))
    return out

def metrics(bars,frame,offset,now):
    if len(bars)<21:return None
    bars=bars[-3000:]
    if not all(valid(b) for b in bars) or any(a['t']>=b['t'] for a,b in zip(bars,bars[1:])):return None
    sec=frame*60;origin=bars[-1]['t']+sec-offset
    if not 0<=now-origin<min(sec,3600) or (frame<=60 and origin%sec):return None
    if frame<=240 and bars[-1]['t']-bars[-2]['t']!=sec:return None
    b=bars[-1];prev=bars[-2];hist=bars[:-1];v=[x['v'] for x in hist];base=st.median(v[-20:])
    if base<=0:return None
    x=[q['v'] for q in bars[-10:]]
    slope=sum((i-4.5)*(z-st.mean(x)) for i,z in enumerate(x))/82.5/base
    tp=lambda q:(q['h']+q['l']+q['c'])/3
    window=bars[-20:];total=sum(q['v'] for q in window)
    vwap=sum(tp(q)*q['v'] for q in window)/total if total else None
    # Bar-typical-price histogram, NOT exchange volume-at-price.
    low=min(q['l'] for q in window);hi=max(q['h'] for q in window);width=(hi-low)/12
    bins=defaultdict(float)
    if width:
        for q in window:bins[min(11,int((tp(q)-low)/width))]+=q['v']
    poc=low+(max(bins,key=lambda k:(bins[k],-k))+.5)*width if bins and total else None
    rs=bars[-15:];flows=[(sign(tp(y)-tp(x)),tp(y)*y['v']) for x,y in zip(rs,rs[1:])]
    pos=sum(v for d,v in flows if d>0);neg=sum(v for d,v in flows if d<0)
    obv=sum(sign(y['c']-x['c'])*y['v'] for x,y in zip(bars[-21:],bars[-20:]))
    obvden=sum(q['v'] for q in bars[-20:])
    # Broker-clock slot, exact same time; no interpolation.
    same=[q['v'] for q in hist if q['t']%DAY==b['t']%DAY][-20:]
    session=st.median(same) if len(same)>=5 and frame<1440 else None
    f=dict(origin=origin,frame=frame,count=b['v'],vol_ratio=b['v']/base,vol_slope=slope,
           vol_ma_ratio=st.mean(x[-5:])/st.mean([q['v'] for q in window]) if total else None,
           vol_rank=sum(z<=b['v'] for z in v[-20:])/20,vol_session_ratio=b['v']/session if session else None,
           session_count=len(same),vol_mfi=100*pos/(pos+neg) if pos+neg else None,
           vol_obv_norm=obv/obvden if obvden else None,vol_vwap_bp=(b['c']/vwap-1)*10000 if vwap else None,
           vol_profile_bp=(b['c']/poc-1)*10000 if poc else None,
           vwap_cross=sign(b['c']-vwap) if vwap and (b['c']-vwap)*(prev['c']-vwap)<0 else 0,
           profile_cross=sign(b['c']-poc) if poc and (b['c']-poc)*(prev['c']-poc)<0 else 0,
           direction=sign(b['c']-prev['c']),prior_direction=sign(prev['c']-bars[-3]['c']),
           trend=sign(b['c']-bars[-6]['c']),prior_trend=sign(prev['c']-bars[-7]['c']),
           price_break=1 if b['c']>max(q['h'] for q in hist[-20:]) else -1 if b['c']<min(q['l'] for q in hist[-20:]) else 0,
           previous_ratio=prev['v']/base,prior_low=min(v[-5:])/base,
           price_change_bp=(b['c']/prev['c']-1)*10000,
           extrema={str(n):dict(max=max(v[-n:]),min=min(v[-n:]),new_max=b['v']>max(v[-n:]),new_min=b['v']<min(v[-n:])) for n in (10,20,50,100) if len(v)>=n},
           source='MT4_tick_count',session_basis='broker-clock slot; not exchange session')
    return f

def signal(family,f,activity):
    d=f['direction'];r=f['vol_ratio'];s=f['vol_slope'];trend=f['trend']
    if family=='V_BREAKOUT':return (f['price_break'] if r>=1.5 and f['extrema'].get('20',{}).get('new_max') else 0)
    if family=='V_COMPRESSION':return d if f['prior_low']<=.6 and r>=1.2 and f['price_break']==d else 0
    if family=='V_EXPANSION':return d if s>=.035 and f['vol_ma_ratio']>=1.1 and d==trend else 0
    if family=='V_DECAY':return d if s<=-.035 and r<=.8 and d==-f['prior_trend'] else 0
    if family=='V_CLIMAX':return d if f['previous_ratio']>=2 and r<f['previous_ratio'] and d==-f['prior_direction'] else 0
    if family=='V_DIVERGENCE':return d if d==-f['prior_trend'] and f['prior_trend']!=0 and s<-.02 and f['vol_obv_norm']*f['prior_trend']<=0 else 0
    if family=='V_SESSION':return None if f['vol_session_ratio'] is None else d if f['vol_session_ratio']>=1.5 and d==trend else 0
    if family=='V_VWAP':return None if f['vol_vwap_bp'] is None else f['vwap_cross'] if r>=1.1 else 0
    if family=='V_PROFILE':return None if f['vol_profile_bp'] is None else f['profile_cross'] if r>=1.2 else 0
    if family=='V_FUTURES_OI':
        v=activity.get('volume_ratio');oi=activity.get('oi_expanding')
        return None if not num(v) or type(oi) is not bool else d if v>=1.1 and oi and d==trend else 0
    raise ValueError('unknown volume family')

def confirmation(family,f,side):
    # Fixed hypotheses; compare against unchanged incumbent on identical observation.
    d=1 if side=='BUY' else -1;r=f['vol_ratio'];s=f['vol_slope']
    if family in ('D_CARRY','E_ROLLOVER'):return r<=1.2 and abs(s)<=.05
    if family in ('C_REVERSAL','J_DIVERGENCE'):return f['direction']==d and (f['previous_ratio']>=1.5 or s<-.02)
    if family=='F_PULLBACK':return f['direction']==d and f['prior_low']<=.8 and r>=1
    return f['direction']==d and r>=1 and s>=0

def horizon(frame):return 1 if frame<=60 else 4 if frame==240 else 24
