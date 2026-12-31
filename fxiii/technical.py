"""Closed MT4 candles. Calculations adapted from Fx_II indicators and monitor."""
from math import sqrt
from .contracts import finite


def ema(values, n):
    value = sum(values[:n])/n
    yield value
    for x in values[n:]:
        value += (x-value)*2/(n+1)
        yield value


def wilder(values):
    value = sum(values[:14])/14
    yield value
    for x in values[14:]:
        value += (x-value)/14
        yield value


def metrics(bars):
    if len(bars)<65:
        return None
    c = [b["c"] for b in bars]
    diff = [b-a for a,b in zip(c,c[1:])]
    gain = list(wilder([max(0,d) for d in diff]))[-1]
    loss = list(wilder([max(0,-d) for d in diff]))[-1]
    fast = list(ema(c,12))[14:]
    macd = [a-b for a,b in zip(fast,ema(c,26))]
    tr,plus,minus = [],[],[]
    for a,b in zip(bars,bars[1:]):
        tr.append(max(b["h"],a["c"])-min(b["l"],a["c"]))
        up,down = b["h"]-a["h"],a["l"]-b["l"]
        plus.append(max(up,0) if up>down else 0)
        minus.append(max(down,0) if down>up else 0)
    dx = [100*abs(p-m)/(p+m) if p+m else 0 for p,m in zip(wilder(plus),wilder(minus))]
    atr = list(wilder(tr))
    mid = sum(c[-20:])/20
    width = 2*sqrt(sum((x-mid)**2 for x in c[-20:])/20)
    values = dict(close=c[-1],ema20=list(ema(c,20))[-1],ema50=list(ema(c,50))[-1],
                  rsi=100*gain/(gain+loss) if gain+loss else 50,
                  macd=macd[-1],macd_signal=list(ema(macd,9))[-1],
                  bb_middle=mid,bb_upper=mid+width,bb_lower=mid-width,atr=atr[-1],
                  atr_ratio=atr[-1]/max(atr[-11],1e-9),adx=list(wilder(dx))[-1],
                  support=min(b["l"] for b in bars[-21:-1]),
                  resistance=max(b["h"] for b in bars[-21:-1]),change_pct=100*diff[-1]/c[-2])
    if all(finite(x) for x in values.values()):
        return {k:round(v,8) for k,v in values.items()}


def states(m, previous, mid):
    def band(x, low, high):
        return "LOW" if x<low else "HIGH" if x>high else "MID"
    r = previous.get("rsi")
    return dict(ema=m["ema20"]>m["ema50"], macd=m["macd"]>m["macd_signal"],
                rsi="HIGH" if m["rsi"]>=70 or r=="HIGH" and m["rsi"]>67 else
                    "LOW" if m["rsi"]<=30 or r=="LOW" and m["rsi"]<33 else "MID",
                bb=band(m["close"],m["bb_lower"],m["bb_upper"]),
                atr=m["atr_ratio"]>1.5, adx=m["adx"]>=25,
                breakout=band(m["close"],m["support"],m["resistance"]),
                change=band(m["change_pct"],-.2,.2),
                rapid=band(100*(mid/m["close"]-1),-.15,.15),
                live=band(mid,m["support"],m["resistance"]))


def carry(d):
    try:
        kind = int(d["swap_type"])
        buy,sell = float(d["swap_long"]),float(d["swap_short"])
        size = float(d["contract_size"])
        if not all(finite(x) for x in (buy,sell,size)) or size<=0 or kind not in (0,1,2,3):
            return None
        # Never equate raw broker units, annual rates or a zero snapshot with paid cash.
        result = dict(raw_long=buy, raw_short=sell, swap_type=kind, settlement_verified=False)
        if kind==0 and (buy or sell):
            amounts = [round(x*d["point"]*size,8) for x in (buy,sell)]
            if all(finite(x) for x in amounts):
                result.update(quote_per_lot_day=amounts)
        return result
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
