"""Causal observations for the offline currency episode experiment."""
from collections import Counter
from dataclasses import dataclass
import gzip
from itertools import groupby
from math import tanh

from . import event_rules as rules, linked_market as mesh, linked_study as prev
from . import event_paths, history_volume as hv, mt4_bars as mt, continuous

STEP = 900
SCALES = mesh.CENTERS


@dataclass(frozen=True, slots=True)
class View:
    mark: float
    width: float
    day: int
    week: int
    h4: int
    hour: int
    fast: float
    surge: bool
    flow: float
    reversal: float
    order: float
    breadth: float
    active: int
    volume: int
    probes: list


def ordered(times, now):
    """Length of a recent strictly ordered cascade, starting at the fast end."""
    last = now - 2*mt.DAY
    length = 0
    for stamp in times:
        if not last < stamp <= now:
            break
        last = stamp
        length += 1
    return max(0, length-1)/(len(times)-1)


def response(path):
    """Credit sustained gains and recovery, penalize adverse moves and clustered stops."""
    net,best,worst,recovery,stopped = path
    return (tanh(net)+.15*tanh(best)+.25*tanh(worst)
            +(.15/(1+recovery/15) if recovery is not None else 0.)-.25*stopped)


def probe(bars, direction, width, fee):
    """Market response up to this close only. Two paths regardless of alias count."""
    p = bars[0][1]
    cost = p*fee/10000
    best = worst = 0.
    recovered = None
    for t, opening, h, l, c in bars:
        low, high = (l-p, h-p) if direction > 0 else (p-h, p-l)
        if low <= -width:
            loss = min(-width, direction*(opening-p))
            return (loss-cost)/width, best/width, loss/width, recovered, True
        best, worst = max(best, high), min(worst, low)
        if recovered is None and worst < -cost and direction*(c-p) >= cost:
            recovered = (t+60-bars[0][0])/60
    return (direction*(c-p)-cost)/width, best/width, worst/width, recovered, False


class Observers:
    """Refresh each physical buy/sell pair once per native close, even without a signal."""
    def __init__(self):
        self.start = {}
        self.failed = {side:[0]*len(SCALES) for side in (-1,1)}
        self.seen = Counter()
        self.reset()

    def snapshot(self, ctx, at, server, fee):
        frames = [ctx.get(tf, server, at) for tf in mesh.FRAMES]
        table = ctx.tables["M1"]
        details = []
        flow = reversal = 0.
        for i, tf in enumerate(SCALES, 1):
            if server % mt.SECONDS[tf]:
                continue
            prior = self.start.pop(tf, None)
            lo, mid, hi = (x[0] if x else None for x in frames[i-1:i+2])
            if mid and mid.atr > 0 and frames[i][1].closed == at and event_paths.open_session(at):
                # Signal predicates are aliases for the same physical exposure at this scale.
                labels = mesh.signals(lo,mid,hi) if lo and hi else {}
                self.start[tf] = (at, mid.atr, mid.p, labels, bool(mid.surge))
            if not prior:
                continue
            origin, width, trend, labels, busy = prior
            bars = self.since[tf]
            if not bars or bars[0][0] != origin+60 or bars[-1][0]+60 != at:
                continue
            long, short = (probe(bars,s,width,fee) for s in (1,-1))
            spread = (response(long)-response(short))/2
            # Sequential changes of the same physical path, not the number of signal aliases.
            previous = self.latest.get(tf)
            outcome = spread+(.3*(spread-previous[1]) if previous else 0.)
            failure = 0
            if trend and (long if trend>0 else short)[0] < 0:
                failure = -trend
                self.failed[trend][i-1] = at
            details.append((tf,origin,labels,long,short))
            self.seen.update(paths=2, aliases=len(labels), blank=not labels)
            self.latest[tf] = (at,tanh(outcome),failure*(1 if busy else .35))
        for tf, (stamp, signed, fail) in self.latest.items():
            if at-stamp < max(STEP, mt.SECONDS[tf]):
                flow += signed
                reversal += fail
        for tf, value in self.start.items():
            if value[0] == at:
                self.since[tf] = []
        if server % STEP or not frames[4] or not frames[2]:
            return None, details
        bar = table.get(server-60)
        if not bar or bar.closed != at or frames[2][1].closed != at:
            return None, details
        one, five, quarter, hour, four, day, week = [x[0] if x else None for x in frames]
        if four.atr <= 0 or not event_paths.open_session(at):
            return None, details
        def side(f):
            return f.p if f else 0
        shock = any(f and f.surge for f in (five,quarter,hour))
        fast = (side(one)+2*side(five)+3*quarter.p)/6
        order = ordered(self.failed[-1],at)-ordered(self.failed[1],at)
        # The last M5 and M15 reactions update the short end of the cascade.
        volume = sum(f is not None and f.v is not None for f in (one,five,quarter,hour,four,day,week))
        strength = (2*four.p+side(day)+.5*side(week)+.5*side(hour))/4
        return View(bar.close,four.atr,side(day),side(week),four.p,side(hour),fast,
                    shock,flow/len(SCALES),reversal/len(SCALES),order,strength,
                    len(details),volume,details), details

    def feed(self, block, ctx, fee):
        report = []
        view = None
        for t,o,h,l,c,gap in block:
            if gap < 0:
                self.reset()
                self.seen["breaks"] += 1
            for tf, prior in self.start.items():
                if t >= prior[0]+60:
                    self.since[tf].append((t,o,h,l,c))
            at = t+60
            if at%300 == 0:
                v, details = self.snapshot(ctx,at,mt.broker_time(at),fee)
                report.extend(details)
                if at%STEP == 0:
                    view = v
        if view:
            view.probes[:] = report
        return view

    def reset(self):
        self.start.clear()
        self.failed = {side:[0]*len(SCALES) for side in (-1,1)}
        self.latest = {}
        self.since = {}


def prepare(folder, cfg, phase, symbol):
    months = cfg["months"][phase]
    end = mt.utc_time(mt.period_range(months[-1])[1])
    cutoff = end-(cfg["embargo"]*3600 if phase!="validation" else 0)
    sensors = Observers()
    previous = None
    pending = None
    with mt.reader(cfg["dataset"],symbol) as db, gzip.open(folder/(symbol+".gz"),"wb",1) as out:
        hv.attach(db,hv.manifest(cfg["volume"],cfg["dataset"]),symbol)
        for month in months:
            first, stop = mt.period_range(month)
            ctx = rules.Context(db,first,stop)
            def minutes():
                nonlocal previous
                for s,b in ctx.tables["M1"].items():
                    if s < first or b.closed > cutoff:
                        continue
                    t = b.closed-60
                    gap = 0
                    if previous is not None and t!=previous:
                        if t<previous:
                            raise ValueError("out of order")
                        try:
                            gap = continuous.gap_minutes(previous,t)
                        except ValueError:
                            gap = -1
                    previous = t+60
                    yield t,b.opening,b.high,b.low,b.close,gap
            for at,group in groupby(minutes(),lambda r:r[0]//STEP*STEP):
                bars = list(group)
                if pending and pending[0]<at and pending[1]:
                    prev.write(out,(*pending,[]))
                prior = pending if pending and pending[0]==at else None
                # Observations and subsequent execution tape are physically separate fields.
                prev.write(out,(at,prior[1] if prior else None,bars))
                current = sensors.feed(bars,ctx,cfg["fee"])
                pending = (at+STEP,[getattr(current,k) for k in View.__slots__]) if current else None
                sensors.seen.update(slots=1, views=bool(current),
                                    complete=bool(current and current.volume==7))
            ctx.release()
        if pending and pending[1] and pending[0]<cutoff:
            prev.write(out,(*pending,[]))
    return phase,symbol,sensors.seen
