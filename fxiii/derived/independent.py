"""Fx_II e1fd145 independent_strategies.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk
from datetime import datetime
from zoneinfo import ZoneInfo
from .pullback import num, sign

SYMBOLS = ("USDJPY","MXNJPY","AUDJPY","AUDUSD")

BOOKS = {
    'M_FIXING/tokyo_pre': ('M5', 60), 'M_FIXING/tokyo_post': ('M5', 60),
    'M_FIXING/london_pre': ('M5', 60), 'M_FIXING/london_post': ('M5', 60),
    'N_RELATIVE/rank': ('M15', 120), 'N_RELATIVE/rank_slow': ('H1', 360),
    'O_RESIDUAL/revert': ('M15', 120), 'O_RESIDUAL/continue': ('M15', 120),
    'Q_VOLATILITY/breakout': ('M5', 90), 'Q_VOLATILITY/normalize': ('M5', 90),
    'P_SURPRISE/continue': ('M5', 120), 'P_SURPRISE/revert': ('M5', 120),
}

MACRO_SIGNS = {'cpi_yoy': 1, 'policy_rate': 1, 'unemployment_rate': -1, 'nonfarm_payrolls': 1}

FRAME_SECONDS = {'M5': 300, 'M15': 900, 'H1': 3600}

def returns(bars):
    return [10000 * math.log(b['c'] / a['c']) for a, b in zip(bars, bars[1:])]

def aligned(frames, frame, symbol, n):
    """A contiguous same-grid panel. Do not treat holidays/gaps as one interval."""
    f = frames.get(symbol, {}).get(frame, {})
    bars = f.get('bars', [])[-n:]
    step = FRAME_SECONDS[frame]
    if len(bars) != n or any(not num(b.get('c')) or b['c'] <= 0 for b in bars):
        return None
    if any(b['t'] - a['t'] != step for a, b in zip(bars, bars[1:])):
        return None
    return bars

def fixing_window(book, now):
    city, phase = book.split('/')[1].split('_')
    zone = ZoneInfo('Asia/Tokyo' if city == 'tokyo' else 'Europe/London')
    d = datetime.fromtimestamp(now, zone)
    fix = d.replace(hour=9 if city == 'tokyo' else 16, minute=55 if city == 'tokyo' else 0, second=0, microsecond=0)
    delta = (now - fix.timestamp()) / 60
    active = d.weekday() < 5 and (-60 <= delta < -10 if phase == 'pre' else 5 <= delta < 35)
    return active, fix.timestamp(), (fix.timestamp() - 5*60 if phase == 'pre' else fix.timestamp() + 60*60)

def result(side=0, reason='no_signal', **detail):
    return side, reason, detail

def strength(frames, frame, symbol, n):
    # Leave target out; independent quote observations are not independent currencies.
    # Only connected currencies have a score; no fabricated MXN estimate.
    edges = []
    for peer in sorted(frames):
        if peer == symbol:
            continue
        bars = aligned(frames, frame, peer, n+1)
        target = aligned(frames, frame, symbol, n+1)
        if bars and target and frames[peer][frame].get('origin')==frames[symbol][frame].get('origin') and [b['t'] for b in bars] == [b['t'] for b in target]:
            edges.append((peer[:3], peer[3:], sum(returns(bars))))
    scores = {'USD': 0.}
    for _ in range(4):
        for a,b,v in edges:
            if a in scores and b not in scores: scores[b] = scores[a] - v
            if b in scores and a not in scores: scores[a] = scores[b] + v
    a,b = symbol[:3],symbol[3:]
    if a not in scores or b not in scores:
        return None
    return scores[a]-scores[b]

def residual(frames, frame, symbol):
    # Lagged, standardized peer factor; no contemporaneous triangular arbitrage.
    target = aligned(frames, frame, symbol, 30)
    if not target:
        return None
    peers = []
    for peer in sorted(frames):
        if peer == symbol:
            continue
        bars = aligned(frames, frame, peer, 30)
        if not bars or frames[peer][frame].get('origin')!=frames[symbol][frame].get('origin') or [b['t'] for b in bars] != [b['t'] for b in target]:
            continue
        r = returns(bars)
        scale = st.pstdev(r[:-2])
        if scale > .05:
            peers.append([x/scale for x in r])
    if len(peers) < 2:
        return None
    x = [st.mean(v) for v in zip(*peers)][:-1]
    y = returns(target)[1:]
    a,b = x[:-1], y[:-1]
    var = sum((v-st.mean(a))**2 for v in a)
    if var < 1e-8:
        return None
    beta = sum((u-st.mean(a))*(v-st.mean(b)) for u,v in zip(a,b))/var
    intercept = st.mean(b)-beta*st.mean(a)
    sd = st.pstdev([v-intercept-beta*u for u,v in zip(a,b)])
    return (y[-1]-intercept-beta*x[-1])/sd if sd > .05 else None

def evaluate(book, symbol, frames, now, macro=None):
    frame, hold=BOOKS[book]
    bars=aligned(frames,frame,symbol,30)
    if not bars:
        return result(None,'history_missing')
    r=returns(bars)
    atr=st.median([10000*math.log(b['h']/b['l']) for b in bars[-20:]])
    if not num(atr) or atr<=0:
        return result(None,'volatility_missing')
    detail=dict(atr_bp=atr,deadline=now+hold*60,last_move=r[-1],two_bar_move=sum(r[-2:]))
    if book.startswith('M_'):
        if 'USD' not in symbol:
            return result(None,'not_usd_pair')
        active,fix,deadline=fixing_window(book,now)
        detail.update(fix=fix,deadline=deadline)
        side=(1 if symbol.startswith('USD') else -1)*(1 if book.endswith('_pre') else -1)
        return result(side if active else 0,'fix_window' if active else 'outside_window',**detail)
    if book.startswith('N_'):
        v=strength(frames,frame,symbol,4 if frame=='M15' else 8)
        if v is None:return result(None,'peer_currency_unobservable')
        detail['strength_bp']=v
        return result(sign(v) if abs(v)>=atr else 0,'relative_rank',**detail)
    if book.startswith('O_'):
        z=residual(frames,frame,symbol)
        if z is None:return result(None,'lagged_factor_unobservable')
        detail['z']=z
        return result(sign(z)*(-1 if book.endswith('revert') else 1) if abs(z)>=2 else 0,'residual_z',**detail)
    if book.startswith('Q_'):
        base=st.pstdev(r[-24:-5]);short=st.pstdev(r[-5:])
        if base<=.05:return result(None,'volatility_baseline_missing')
        ratio=short/base
        detail.update(ratio=ratio,last_move=r[-1])
        if book.endswith('breakout'):
            prev=st.pstdev(r[-10:-5])/base
            side=1 if bars[-1]['c']>max(b['h'] for b in bars[-6:-1]) else -1 if bars[-1]['c']<min(b['l'] for b in bars[-6:-1]) else 0
            return result(side if prev<.8 and ratio>1.3 else 0,'compression_breakout',**detail)
        impulse=sum(r[-10:-5])
        expanded=st.pstdev(r[-10:-5])/base
        return result(-sign(impulse) if expanded>1.3 and ratio<.8 and abs(impulse)>2*atr and sign(r[-1])==-sign(impulse) else 0,'expansion_normalization',**detail)
    if not macro:return result(None,'pre_release_consensus_or_actual_missing')
    detail.update({k:v for k,v in macro.items() if k!='side'},macro_side=macro['side'])
    offset=bars[-1]['t']+300-frames[symbol][frame]['origin']
    after=[b for b in bars if b['t']-offset >= macro['released']]
    if not after:return result(None,'post_release_bar_missing')
    move=10000*math.log(after[-1]['c']/after[0]['o'])
    detail['reaction_bp']=move
    direction=macro['side']
    # continuation confirmed; fade only after an initial aligned impulse and reversal.
    if book.endswith('continue'):
        side=direction if direction*move>=atr else 0
    else:
        side=-direction if direction*move>=2*atr and direction*r[-1]<0 else 0
    return result(side,'surprise_reaction',**detail)
