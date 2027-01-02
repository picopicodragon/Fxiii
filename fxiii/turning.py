"""Uncalibrated first-change hypotheses for the non-trading H4 observer."""
from math import log, tanh
from statistics import median, pstdev

from . import fundamentals as fund
from .contracts import finite, require
from .market_feed import gap_ok

STEP = 14400
STATES = ("impulse", "active", "trend", "quiet")
WINDOWS = (1, 3, 6)


def market(frame, now):
    """Fixed observable proxy. No retrospective fitting or look-ahead labels."""
    origin, offset = frame["origin"], frame["offset_seconds"]
    bars = frame["bars"][-31:]
    require(len(bars) == 31 and 0 <= now-origin < STEP
            and bars[-1]["t"]+STEP-offset == origin, "h4_history")
    require(all(finite(b[k]) and b[k] > 0 for b in bars for k in ("c","l","h","v"))
            and all(b["l"] <= b["c"] <= b["h"] for b in bars)
            and all(a["t"] < b["t"] and gap_ok(a["t"],b["t"],STEP,offset)
                    for a,b in zip(bars,bars[1:])), "h4_gap")
    moves = [log(b["c"]/a["c"])*10000 for a,b in zip(bars,bars[1:])]
    spans = [log(b["h"]/b["l"])*10000 for b in bars]
    scale = median(spans[:-1])
    require(scale > 0, "h4_flat")
    volume = bars[-1]["v"]/median(b["v"] for b in bars[:-1])
    width = spans[-1]/scale

    def efficiency(n):
        return abs(sum(moves[-n:])) / max(1e-8, sum(map(abs,moves[-n:])))

    if width >= 1.5 and volume >= 1.25:
        state = "active"
    elif efficiency(30) >= .32:
        state = "trend"
    elif efficiency(6) >= .60:
        state = "impulse"
    else:
        state = "quiet"
    pressure = tanh(sum(moves[-6:])/(3*scale))
    expansion = min(1., (volume+width)/4)
    m = frame.get("metrics")
    if m and m["atr"] > 0:
        ema = tanh((m["ema20"]-m["ema50"])/m["atr"])
        band = (m["close"]-m["bb_middle"])/max(1e-8,m["bb_upper"]-m["bb_middle"])
        pressure = .5*pressure + .3*ema + .2*tanh(band)
        expansion = .5*expansion + .25*min(1,abs(band)) + .25*min(1,m["atr_ratio"]/1.5)
    return dict(origin=origin, state=state, scale_bp=scale, volume=volume, width=width,
                pressure=pressure, expansion=expansion, metrics=bool(m),
                sigma_bp=pstdev(moves), last_move_bp=moves[-1])


def interpretation(m, symbol, now):
    """Keep attribution, expiry and missing sides. No uncited directional defaults."""
    if m is None or not m["at"] <= now < m["valid_until"]:
        return None
    fund.validate(m, symbol, now)
    legs = {}
    for currency, x in m["legs"].items():
        if x["direction"] is None or x["confidence"] is None or x["confidence"] <= 0:
            continue
        when = x["published"]
        if when is None or x["received"] is None or when > x["received"]:
            continue
        start = when + 60*(x["delay_min"] or 0)
        end = when + 60*x["duration_min"] if x["duration_min"] else now+6*STEP
        if end <= max(now,start) or start >= now+6*STEP:
            continue
        confidence = x["calibrated"] if x["calibrated"] is not None else x["confidence"]
        confidence *= (1-(x["uncertainty"] or 0)) * (m["valid_until"]-now)/(m["valid_until"]-m["at"])
        if confidence <= 0:
            continue
        risk = max((x[k] for k in ("pivot","crisis","intervention","geopolitics","conflict",
                    "surprise","h4_reversal","importance") if x[k] is not None), default=0.)
        shift = max(abs(x["stance_change"] or 0), min(1, abs(x["delta"] or 0)))
        pressure = x["h4"] if x["h4"] is not None else fund.signal(x)
        legs[currency] = dict(start=start, end=end, strength=confidence, published=when,
                              confidence=x["confidence"], received=x["received"],
                              half_life=60*(x["half_life_min"] or 240),
                              shock=max(risk,shift), pressure=pressure)
    if legs:
        return dict(id=m["id"], model=m["model_id"], prompt=m["prompt"], at=m["at"], as_of=m["as_of"],
                    valid_until=m["valid_until"], legs=legs)


def economics(snapshot, symbol, now):
    from .central_bank import CURRENCY
    scheduled = sorted({v["scheduled"] for v in snapshot.get("calendar") or []
                        if CURRENCY.get(v["source"]) in (symbol[:3],symbol[3:])
                        and v["observed"] <= now < v["scheduled"] <= now+6*STEP})
    releases = []
    for v in snapshot.get("releases", []):
        if (v["currency"] in (symbol[:3],symbol[3:]) and v["permission_confirmed"] is True
                and now-86400 <= v["published"] <= v["observed"] <= now and finite(v["actual"])):
            # Never compare magnitudes or interpret signs across indicator units.
            releases.append(dict(published=v["published"], observed=v["observed"],
                                 id=fund.digest([v["currency"],v["indicator"],v["published"]]),
                                 surprise=(v["actual"] != v["consensus"] if finite(v["consensus"]) else None)))
    if scheduled or releases:
        return dict(scheduled=scheduled,releases=releases)


def influence(ai, symbol, start, end):
    risk, direction = 0., 0.
    for c,leg in ai["legs"].items():
        at = max(start,leg["start"])
        if at >= min(end,leg["end"]):
            continue
        strength = leg["strength"] * 2**(-(at-leg["start"])/leg["half_life"])
        risk = max(risk, strength*max(leg["shock"],abs(leg["pressure"])))
        direction += (1 if c == symbol[:3] else -1)*strength*leg["pressure"]/2
    return risk, direction


def forecast(symbol, market, now, *, charts=True, ai=None, data=None, tf=None):
    """Conditional hazard given no earlier change. All coefficients are hypotheses."""
    state = market["state"]
    survivors = 1.
    first, destinations = [], dict.fromkeys(STATES,0.)
    initial = market["pressure"] if charts else 0.
    pressures, risks, contributions, onset = [], [], [], []
    for i in range(1,7):
        end = market["origin"] + i*STEP
        start = max(now,end-STEP)
        shock, bias = influence(ai,symbol,start,end) if ai else (0.,0.)
        event = 0.
        if data:
            if any(start < t <= end for t in data["scheduled"]):
                event = .7
            for v in data["releases"]:
                strength = .8 if v["surprise"] else .35
                event = max(event, strength*2**(-(start-v["published"])/STEP))
        cloud = tf["pressure"] if tf and start < tf["target"] else 0.
        conflict = max(0.,-initial*bias)
        pressure = (initial*.55 if charts else 0.) + bias*(.4 if charts else 1.) + .25*cloud
        pressures.append(pressure)
        # Risk of a new driver may increase during a quiet market. In an already
        # active market persistent news can instead sustain elevated activity.
        risk = max(shock, event, abs(cloud))
        risks.append(risk)
        contributions.append(dict(until=end,ai=shock,direction=bias,
                                  calendar_or_release=event,timesfm=cloud,conflict=conflict))
        activity = market["expansion"] if charts else .5
        base = .22 + (.10 if state=="impulse" else 0.)
        h = base + .16*(activity-.5) + .28*conflict
        h += (-.15 if state=="active" else .35)*risk
        h = min(.9,max(.03,h))
        # First partial interval is shorter when a release arrives mid-bar.
        h = 1-(1-h)**((end-start)/STEP)
        mass = survivors*h
        first.append(mass)
        survivors -= mass
        weights = dict(impulse=.4+abs(pressure), active=.3+activity+2*risk,
                       trend=.4+max(0,initial*bias)+abs(pressure), quiet=1.4-activity)
        weights[state] = 0.
        onset.append(mass*weights["active"]/sum(weights.values()))
        for label, weight in weights.items():
            destinations[label] += mass*weight/sum(weights.values())
    destinations[state] = survivors
    bins = [first[0],sum(first[1:3]),sum(first[3:]),survivors]
    # Freeze additional hypotheses at issue time. A transition to active is
    # different from staying active. No probabilities here grant execution.
    return dict(first=first, unchanged=survivors, destination=destinations,
                onset=onset, shock_score=max(risks),
                pressure_path=pressures,
                drivers=contributions,
                window=("next","2-3","4-6","none")[bins.index(max(bins))],
                change=[sum(first[:n]) for n in WINDOWS], expected_bars=sum(
                    (i+1)*p for i,p in enumerate(first))+6*survivors,
                direction=sum(pressures)/6,
                range_bp=market["scale_bp"]*(2+sum(risks)/6) if charts else None)


def compare(symbol, m, now, ai, data, tf):
    require(m["origin"] <= now < m["origin"]+STEP,"frame_cut")
    arms = {"A":forecast(symbol,m,now)}
    if data:
        arms["C"] = forecast(symbol,m,now,data=data)
    if ai:
        arms["B"] = forecast(symbol,m,now,charts=False,ai=ai)
        arms["D"] = forecast(symbol,m,now,ai=ai)
        if tf:
            arms["E"] = forecast(symbol,m,now,ai=ai,tf=tf)
    return arms
