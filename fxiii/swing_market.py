"""Research only. The first touch is an observation, never a retroactive fill."""
from bisect import bisect_left
from collections import namedtuple
from functools import lru_cache
from statistics import median

from . import linked_market as m, mt4_bars as mt, history_volume as hv

TRACK = (15, 60, 240, 1440, 4320)
Candle = namedtuple("Candle", "closed high low close ticks opening")
WAIT = 4320 * 60


class Context(m.History):
    def __init__(self, db, start, stop):
        self.tables = {}
        for name, sec in mt.SECONDS.items():
            first = start - max(5*sec, 29*mt.DAY if name != "M1" else 3600)
            ticks = hv.values(db, name, first, stop, "exact")
            rows = db.execute(f"SELECT t,closed,h,l,c,o FROM {name} WHERE t>=? AND t<? ORDER BY t",
                              (first, stop))
            self.tables[name] = {t: Candle(end, h, l, c, ticks.get(t), o)
                                 for t, end, h, l, c, o in rows}
        self.read = lru_cache(maxsize=8192)(self._read)

    def bar(self, name, at, back=0):
        sec = mt.SECONDS[name]
        t = mt.bucket(mt.broker_time(at), sec) - (1+back)*sec
        b = self.tables[name].get(t)
        return b if b and b.closed <= at else None

    def typical(self, name, at, back=0, activity=True):
        sec = mt.SECONDS[name]
        t = mt.bucket(mt.broker_time(at), sec) - (1+back)*sec
        samples = [self.tables[name].get(t-j*7*mt.DAY) for j in range(1, 5)]
        values = [b.ticks if activity else b.high-b.low for b in samples
                  if b and b.closed <= at and (not activity or b.ticks)]
        return median(values) if len(values) >= 3 else None

    def falling(self, name, at):
        a, b = self.bar(name, at), self.bar(name, at, 1)
        x, y = self.typical(name, at), self.typical(name, at, 1)
        return bool(a and b and x and y and a.ticks and b.ticks and a.ticks/x < b.ticks/y)


def large_body(b):
    return abs(b.close-b.opening) > (b.high-b.low)/2


def confirm(ctx, at, center, family, side, mark, fee, seen):
    """First confirmation on the archived clock or one of the next three lower closes."""
    i = m.FRAMES.index(center)
    lower, _, upper = m.FRAMES[i-1:i+2]
    lo, mid, hi = (ctx.bar(f, at) for f in (lower, center, upper))
    if not all((lo, mid, hi)):
        return None
    if family in ("drive", "renewal"):
        k = (center, family, side)
        first = seen.get(k) != hi.closed
        seen[k] = hi.closed
        return at if first else None
    if family == "fade":
        return at if ctx.falling(center, at) and ctx.falling(upper, at) else None
    if family == "rebound":
        return at if side*(hi.close-mark)*10000 > fee*mark else None
    if family == "peak":
        # Last observed lower peak strictly before the central peak.
        peak = ctx.bar(center, at, 1).closed
        for n in range(mt.SECONDS[center]//mt.SECONDS[lower]):
            t = peak-n*mt.SECONDS[lower]
            f = ctx.frame(lower, t)
            if f and f.prev_v == 1 and f.v == -1:
                return at
        return None
    if family == "divergence":
        return at if 2*(at-hi.closed) < mt.SECONDS[upper] else None
    if family == "acceleration":
        return at if large_body(lo) and large_body(mid) else None
    if family == "stall":
        prev, earlier = ctx.bar(center, at, 1), ctx.bar(center, at, 2)
        if (prev.ticks < earlier.ticks and mid.high-mid.low < prev.high-prev.low
                and prev.high-prev.low >= earlier.high-earlier.low):
            return at
        return None
    if family == "pullback" and abs(lo.close-ctx.bar(lower, at, 1).close) <= (hi.high-hi.low)/4:
        return at
    if family not in ("pullback", "climax", "bottom", "failure"):
        raise ValueError("unknown_family")
    step = mt.SECONDS[lower]
    for n in range(1, 2 if family in ("climax", "failure") else 4):
        t = lo.closed+n*step
        bar = ctx.bar(lower, t)
        if not bar or bar.closed != t or t <= at:
            return None
        if family == "climax":
            held = bar.low >= mid.low if side > 0 else bar.high <= mid.high
            return t if held and mid.low < bar.close < mid.high else None
        if family == "failure":
            border = hi.high if side > 0 else hi.low
            return t if min(side*(v-border) for v in (mark, bar.close)) > 0 else None
        f = ctx.frame(lower, t)
        if f and f.p == side and (family == "pullback" or f.prev_v == f.v == 1):
            return t
    return None


def bracket(tape, index, side, risk, target, fee, turn=None):
    """Independent stop and target. A turn is known only at close, exit next open."""
    if side not in (-1, 1) or min(risk, target) <= 0:
        raise ValueError("risk")
    price = tape.rows[index][1]
    end = tape.limit(index)
    gap = 0
    i = index
    leave = False
    while i < end:
        if not turn and i % 60 == 0 and i+60 <= end:
            h, l = tape.blocks[i]
            if ((price-l if side > 0 else h-price) < risk-price*1e-13 and
                    (h-price if side > 0 else price-l) < target-price*1e-13):
                gap += tape.skips.get(i, 0)
                i += 60
                continue
        t, op, h, l, close = tape.rows[i]
        if i > index:
            gap += tape.gaps.get(i, 0)
        start = side*(op-price)
        if start <= -risk:
            gain, reason = start, "stop"
        elif leave:
            gain, reason = start, "turn"
        elif (price-l if side > 0 else h-price) >= risk-price*1e-13:
            gain, reason = -risk, "stop"
        elif (h-price if side > 0 else price-l) >= target-price*1e-13:
            gain, reason = target, "target"
        else:
            if turn and (t+60) % 900 == 0:
                f = turn.frame("M15", t+60)
                leave = bool(f and f.p == -side and f.v == 1)
            i += 1
            continue
        return m.Outcome(t+60, gain*10000/price-fee, reason, gap)
    return m.Outcome(None, None, "gap" if end < len(tape.rows) else "boundary", gap)


class Tape(m.Tape):
    def __init__(self, bars):
        super().__init__(bars)
        self.skips = {}
        for i, gap in self.gaps.items():
            block = i-i%60
            self.skips[block] = self.skips.get(block, 0)+gap

    def next_open(self, index, confirmed):
        i = bisect_left(self.times, confirmed+60, index)
        if i < self.limit(index) and self.times[i] == confirmed+60:
            return i
        return None

    def track(self, index, stopped, side, width, fee):
        """Time zero is the END of the first M1 back at entry. Exclude both ambiguous bars."""
        price = self.rows[index][1]
        unit = 10000/price
        limit = self.limit(index)
        i = bisect_left(self.times, stopped, index)
        until = min(limit, bisect_left(self.times, stopped+WAIT, i))
        worst = 0.
        while i < until:
            t, _, h, l, _ = self.rows[i]
            if (h if side > 0 else -l) >= side*price:
                break
            worst = min(worst, side*((l if side > 0 else h)-price))
            i += 1
        if i == until:
            complete = i > index and self.times[i-1]+60 >= stopped+WAIT
            return dict(status="miss" if complete else "censored")
        hit = self.times[i]+60
        i += 1
        post = {}
        best = low = None
        for minutes in TRACK:
            end = hit+minutes*60
            stop = min(limit, bisect_left(self.times, end, i))
            while i < stop:
                if i % 60 == 0 and i+60 <= stop:
                    h, l = self.blocks[i]
                    i += 60
                else:
                    h, l = self.rows[i][2:4]
                    i += 1
                a, b = (h-price, l-price) if side > 0 else (price-l, price-h)
                best = a if best is None else max(a, best)
                low = b if low is None else min(b, low)
            if best is not None and self.times[i-1]+60 == end:
                y = side*(self.rows[i-1][4]-price)*unit-fee
                post[minutes] = (y, best*unit-fee, low*unit-fee, low < 0, best >= 1.5*width)
            if stop == limit:
                break
        return dict(status="hit", at=hit, before=worst*unit, post=post)


def reentry(ctx, tape, index, stopped, side, width, fee):
    """One attempt per actual or shadow stop. No use of the later tracking diagnostics."""
    price = tape.rows[index][1]
    t = ((stopped+899)//900+1)*900
    end = min(stopped+WAIT, tape.times[tape.limit(index)-1]+60)
    if not hasattr(ctx, "confirmations"):
        ctx.confirmations = {1: [], -1: []}
        for b in ctx.tables["M15"].values():
            f = ctx.frame("M15", b.closed)
            if (f and f.p and f.prev_v == -1 and f.v == 1 and
                    all((a := ctx.frame(k, b.closed)) and a.p == f.p for k in ("H1", "H4"))):
                ctx.confirmations[f.p].append(b.closed)
    times = ctx.confirmations[side]
    for n in range(bisect_left(times, t), len(times)):
        t = times[n]
        if t > end:
            break
        b = ctx.bar("M15", t)
        if b and b.closed == t and side*(b.close-price)*10000 > fee*price:
            f = ctx.frame("M15", t)
            if (f and f.prev_v == -1 and f.v == 1 and f.p == side and
                    all((a := ctx.frame(k, t)) and a.p == side for k in ("H1", "H4"))):
                j = tape.next_open(index, t)
                if j is None:
                    return (t, None, None)
                return (t, tape.times[j], bracket(tape, j, side, width, 1.5*width, fee))

    return None
