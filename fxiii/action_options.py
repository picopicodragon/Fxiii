"""Closed observations and the menu for the offline swing action experiment."""
from dataclasses import dataclass
from typing import NamedTuple

from . import activity_policy as policy, activity_replay, mt4_bars as mt, timeframes
from .contracts import require

# The decision clock and the assumed one-minute fill latency are distinct.
WAITS = (0, 1, 5, 15)
MANAGEMENT = ("plain", "guard", "harvest", "scale", "retry", "combined")
ARMS = ("now", "after1", "after5", "after15", "bounce", "opposite",
        "early", "retest", "guard", "harvest", "scale", "retry", "combined")
RULE = policy.Rule("full")


class Pulse(NamedTuple):
    hour: int | None = None
    last: int | None = None
    ratio: float | None = None
    pivot: int | None = None
    bucket: int | None = None
    h4_order: str = "missing"
    m15_order: str = "missing"


def closed(rows, at, minutes):
    """Exact endpoints. Do not borrow the first tick of the following minute."""
    t = rows["t"]
    end = int(t.searchsorted(at))
    if end < minutes or t[end-1] != at-60 or t[end-minutes] != at-minutes*60:
        return None
    return rows[end-minutes:end]


def turn(a,b,c):
    return int(b>max(a,c))-int(b<min(a,c))


def order(prices,counts):
    """Compare confirmation times, never backdate a turn to the middle candle."""
    def recent(values):
        for i in (2,1,0):
            sign = turn(*values[i:i+3])
            if sign:
                return i,sign
        return None,0

    price,p = recent(prices)
    volume,v = recent(counts)
    if price is None or volume is None:
        return "volume_only" if v else "price_only" if p else "neither"
    label = "simultaneous" if price==volume else "volume_first" if volume<price else "price_first"
    return f"{label}/{p}/{v}"


def sequence(rows,at,n):
    part = closed(rows,at,5*n)
    if part is None:
        return "missing"
    prices = part["bc"][n-1::n]
    counts = [int(part["n"][i:i+n].sum()) for i in range(0,5*n,n)]
    return order(prices,counts)


def pulse(rows, at, cache, symbol):
    # Both H1 and its terminal M15 are locked at the same completed H1.
    hour = at//3600*3600
    boundary = mt.utc_time(mt.bucket(mt.broker_time(at), 14400))
    key = (symbol, boundary)
    if key not in cache:
        part = closed(rows, boundary, 720)
        pivot = None
        if part is not None:
            a, b, c = (int(part["n"][i:i+240].sum()) for i in (0,240,480))
            pivot = turn(a,b,c)
        cache[key] = pivot,sequence(rows,boundary,240)
    key1 = (symbol, hour, boundary)
    if key1 not in cache:
        part = closed(rows, hour, 61)
        h = m = ratio = None
        if part is not None:
            p = part["bc"]
            h = timeframes.sign(float(p[-1]-p[-61]))
            m = timeframes.sign(float(p[-1]-p[-16]))
            volume = closed(rows, hour, 120)
            if volume is not None:
                prior = int(volume["n"][:60].sum())
                if prior:
                    ratio = int(volume["n"][60:].sum())/prior
        pivot,h4_order = cache[key]
        cache[key1] = Pulse(h, m, ratio, pivot, boundary, h4_order)
    return cache[key1]._replace(m15_order=sequence(rows,at,15))


@dataclass(frozen=True, slots=True)
class Point:
    candidate: policy.Candidate
    pulse: Pulse
    phase: str
    previous: str | None
    score: float
    side: int
    macro_id: str | None = None

    @property
    def route(self):
        return self.candidate.ev.route

    def evidence(self, side):
        return self.candidate.ev if side == self.route.side else self.candidate.alternative

    def macro(self, side):
        p = self.candidate.macro
        return "missing" if p is None else "support" if p*side>0 else "against" if p*side<0 else "neutral"


def state(x, raw):
    phase = policy.timeframe_phase(x)
    if phase in ("early_recovery", "resuming", "hour_adjustment", "short_adjustment"):
        return phase
    if phase in ("countermove","divergent","unclear"):
        return phase
    if raw.pivot == 1:
        return "mature"
    if x.phase == "quiet":
        return "quiet"
    if x.phase == "burst":
        return "ignition"
    if x.timing.ticks == -1:
        return "fading"
    return "advance" if x.phase == "sustained" else phase


def snapshots(steps, tape):
    """Only the current and earlier menus are consulted. Keep missing routes visible."""
    cache, last, points = {}, {}, []
    previous_at = None
    for at, terminal, menus, _ in steps:
        require(at % 900 == 0 and (previous_at is None or at > previous_at), "action_clock")
        if previous_at is not None and at != previous_at+900:
            last = {}
        previous_at = at
        panel = {}
        for x in menus["full"]:
            if menus.get("macro"):
                x = activity_replay.attach(x,menus["macro"],at)
            s = x.ev.route.symbol
            raw = pulse(tape[s], at, cache, s)
            value, e, _ = policy.rank(x,RULE)
            panel[s] = Point(x,raw,state(x,raw),last.get(s),value,e.route.side,
                             (menus.get("macro") or {}).get("id") if x.macro is not None else None)
        last = {s:r.phase for s,r in panel.items()}
        points.append(panel)
    return points


class Option(NamedTuple):
    symbol: str
    side: int
    arm: str
    wait: int
    management: str
    size: float


def offers(point, at):
    """The threshold of the incumbent is a label, not a discovery gate."""
    r, x = point.route, point.candidate
    if not r.fx or r.fx <= 0 or r.view.width <= 0:
        return []
    v = r.view
    s, side = r.symbol, point.side
    raw = point.pulse
    chase = at%3600 == 0 and raw.hour == raw.last == side
    early = (point.phase == "early_recovery" and v.day == v.h4
             and v.h4 and v.week != -v.h4)
    risk = x.macro_risk
    scale = 1. if risk is None else 1.-RULE.macro_weight*risk

    def option(arm, wait=0, method="plain", direction=side):
        fraction = .28 if method in ("scale","combined") else RULE.size
        return Option(s,direction,arm,wait,method,fraction*scale)

    rows = [option(arm,wait) for arm,wait in zip(ARMS[:4],WAITS)]
    rows.extend((option("bounce",-1),option("opposite",direction=-side)))
    # Treat these as competing hypotheses. Missing fundamentals are never votes.
    if early:
        rows.append(option("early",direction=v.h4))
    if chase:
        rows.append(option("retest",-1))
    rows.extend(option(k,method=k) for k in MANAGEMENT[1:-1])
    rows.append(option("combined",-1 if chase and not early else 0,"combined",
                       v.h4 if early else side))
    return rows


def features(point, option, at):
    x, r = point.candidate, point.route
    side, raw = option.side, point.pulse
    v = r.view
    timing = x.timing.entry(side)
    return dict(symbol=r.symbol, side=side, arm=option.arm, delay=option.wait,
                management=option.management, size=option.size, pressure=x.macro,
                macro=point.macro(side), macro_id=point.macro_id, risk=x.macro_risk, phase=point.phase,
                previous=point.previous, state=x.state, peer=x.support*side,
                spread=x.spread, cost=x.cost, score=point.score,
                base_side=point.side, below=point.score<RULE.threshold,
                timing=timing, week=v.week, day=v.day, swing=v.h4, hour=raw.hour,
                last=raw.last, fast=x.timing.short, setup=x.timing.setup,
                execution_sign=x.timing.execution, tick_change=x.timing.ticks,
                h4_order=raw.h4_order, m15_order=raw.m15_order,
                volume_ratio=raw.ratio, pivot=raw.pivot, pivot_at=raw.bucket,
                aligned=None if not raw.hour or raw.last is None else raw.hour==raw.last,
                minute=mt.broker_time(at)//60%1440,
                signal=any(p[2] for p in v.probes))
