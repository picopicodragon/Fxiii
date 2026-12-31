"""Quantitative research only. No news, L1 output, portfolio or order authority."""
from contextlib import closing
import math
import sqlite3
import statistics

from .contracts import finite, require
from .market_feed import evidence_id
from . import technical, timeframes


def predictions(root, symbol, at):
    """Only forecasts issued by the observation cutoff. Never read actuals."""
    path = root/"timesfm.sqlite3"
    if not path.is_file():
        return []
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=.1)) as db:
            rows = db.execute("""SELECT origin,issued,target,base,predicted,model FROM forecasts
                WHERE symbol=? AND issued<=? AND target>? AND origin<=issued
                AND issued<origin+3600 AND target-origin IN (3600,7200,10800,14400)
                ORDER BY issued DESC,target""",(symbol,at,at)).fetchall()
        return [dict(issued=i,origin=o,target=t,model=m,change_bp=round(10000*(p/b-1),4))
                for o,i,t,b,p,m in rows if i==rows[0][1] and all(finite(v) and v>0 for v in (b,p))]
    except (OSError,sqlite3.Error,TypeError,ValueError):
        return []


def correlation(frame, other):
    # Compare only synchronous closed returns, without forward-filling gaps.
    def returns(f):
        bars = f["bars"][-41:]
        return {(a["t"],b["t"]):math.log(b["c"]/a["c"]) for a,b in zip(bars,bars[1:])}
    if frame["offset_seconds"]!=other["offset_seconds"]:
        return None
    a,b = returns(frame),returns(other)
    keys = sorted(a.keys() & b.keys())
    if len(keys)<20:
        return None
    try:
        return round(statistics.correlation([a[k] for k in keys],[b[k] for k in keys]),4)
    except statistics.StatisticsError:
        return None


def market(obs, frames, peers, strength, ticks, carry, forecasts):
    states = {}
    for tf,frame in frames.items():
        require(0<frame["origin"]<=obs.received, "future_frame")
        bars = frame["bars"][-21:]
        if len(bars)<21:
            continue
        returns = [10000*math.log(b["c"]/a["c"]) for a,b in zip(bars,bars[1:])]
        volumes = [b.get("v") for b in bars]
        change = coupling = lead = lag = None
        if all(finite(v) and v>=0 for v in volumes) and sum(volumes[-10:-5]):
            change = round(sum(volumes[-5:])/sum(volumes[-10:-5])-1,4)
            delta = [math.log1p(b)-math.log1p(a) for a,b in zip(volumes,volumes[1:])]
            def corr(x,y):
                try:
                    return round(statistics.correlation(x,y),4)
                except statistics.StatisticsError:
                    return None
            coupling = corr(delta,returns)
            lead = corr(delta[:-1],returns[1:])
            lag = corr(delta[1:],returns[:-1])
        last_ticks = (timeframes.sign(volumes[-1]-volumes[-2])
                      if all(finite(v) and v>0 for v in volumes[-2:]) else None)
        states[tf] = dict(closed=frame["origin"],last_move=timeframes.sign(returns[-1]),
                          last_ticks=last_ticks,return_bp=round(sum(returns),4),
                          volatility_bp=round(statistics.pstdev(returns),4),
                          acceleration_bp=round(sum(returns[-5:])-sum(returns[-10:-5]),4),
                          tick_change=change,price_tick_corr=coupling,ticks_lead=lead,
                          ticks_lag=lag,indicators=frame.get("metrics"))
    anchor = frames.get("H1")
    correlations = {}
    if anchor:
        for s,series in sorted(peers.items()):
            other = series.get("H1")
            if s!=obs.symbol and other and other["origin"]==anchor["origin"]:
                value = correlation(anchor,other)
                if value is not None:
                    correlations[s] = value
    for row in forecasts:
        require(row["origin"]<=row["issued"]<=obs.received<row["target"],"future_forecast")
    facts = dict(symbol=obs.symbol,at=obs.received,frames=states,timeframes=timeframes.evidence(states),
                 unavailable=[k for k in ("W1","D1","H4","H1","M15","M5","M1") if k not in states],
                 strength=strength,ticks=ticks,carry=carry,h1_correlations=correlations,timesfm=forecasts)
    return dict(id=evidence_id("L3",facts),facts=facts)


def strategies(options):
    """3C candidates and 3D global/local validation share option_id with L2."""
    return dict(signals=[dict(option_id=o.option_id,source=o.source,side=o.side,
                              horizon_seconds=o.horizon_seconds,reason=o.signal_reason,
                              signal_evidence_id=o.signal_evidence_id,config=o.config,
                              spread_bp=o.spread_bp,condition=o.condition) for o in options],
                research=[dict(option_id=o.option_id,status=o.status,explanation=o.explanation,
                               validation_evidence_id=o.validation_evidence_id,
                               global_validation=o.global_validation,contextual_validation=o.contextual_validation)
                          for o in options])


def transitions(cache, symbol, frames, price, carry):
    changed = []
    for tf,frame in frames.items():
        if tf=="M1":
            continue
        m = frame.get("metrics")
        if not m:
            continue
        old = cache.get((symbol,tf),{})
        state = technical.states(m,old,price)
        for k,v in state.items():
            if k in ("rapid","live") and tf!="M5":
                continue
            if k in old and old[k]!=v:
                changed.append(f"{tf}.{k}:{old[k]}>{v}")
        cache[symbol,tf] = state
    if carry!=cache.get((symbol,"carry")):
        changed.append("carry")
    cache[symbol,"carry"] = carry
    return changed
