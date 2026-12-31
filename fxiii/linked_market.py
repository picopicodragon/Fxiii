"""Closed MT4 bars, linked entry hypotheses and independent research exits."""
from bisect import bisect_left
from collections import namedtuple
from functools import lru_cache
from math import isfinite

from . import continuous, history_volume, mt4_bars as mt

FRAMES = tuple(mt.SECONDS)
CENTERS = FRAMES[1:-1]
ARMS = ("base", "double", "scale", "flow")
HORIZONS = (5, 10, 15, 30, 60, 120, 240, 480, 720, 1440, 2880, 4320)
# A positive side is always long the base currency. No cross-frame vote count.
FAMILIES = (
    "drive", "climax", "fade", "rebound", "peak", "bottom",
    "pullback", "failure", "divergence", "renewal", "acceleration", "stall",
)
Frame = namedtuple("Frame", "p v prev_p prev_v faster surge atr")
Bar = namedtuple("Bar", "closed high low close ticks")
Outcome = namedtuple("Outcome", "end bp reason gap")


def sign(x):
    return int(x > 0) - int(x < 0)


def describe(table, seconds, at):
    """A missing last bar or a discontinuous turn cannot masquerade as a reversal."""
    latest = mt.bucket(mt.broker_time(at), seconds) - seconds
    bars = [table.get(latest - i * seconds) for i in (2, 1, 0)]
    if any(b is None or b.closed > at for b in bars):
        return None
    a, b, c = bars
    if not a.closed < b.closed < c.closed:
        return None
    if not all(isfinite(x.close) and x.close > 0 for x in bars):
        return None
    p = sign(c.close - b.close)
    prev = sign(b.close - a.close)
    v = old = surge = None
    if all(x.ticks is not None and x.ticks > 0 for x in bars):
        v, old = sign(c.ticks - b.ticks), sign(b.ticks - a.ticks)
        surge = c.ticks > 1.5 * b.ticks
    # Two closed true ranges measure recent movement at the center scale.
    tr = sum(max(x.high, y.close) - min(x.low, y.close)
             for y, x in ((a, b), (b, c))) / 2
    return Frame(p, v, prev, old, abs(c.close - b.close) > abs(b.close - a.close),
                 surge, tr)


class History:
    def __init__(self, db, start, stop):
        self.tables = {}
        for name, sec in mt.SECONDS.items():
            first = start - 4 * sec
            ticks = history_volume.values(db, name, first, stop, "exact")
            rows = db.execute(f"SELECT t,closed,h,l,c FROM {name} WHERE t>=? AND t<? ORDER BY t",
                              (first, stop))
            self.tables[name] = {t: Bar(end, h, l, c, ticks.get(t)) for t, end, h, l, c in rows}
        self.read = lru_cache(maxsize=8192)(self._read)

    def _read(self, name, closed):
        return describe(self.tables[name], mt.SECONDS[name], closed)

    def frame(self, name, at):
        server = mt.bucket(mt.broker_time(at), mt.SECONDS[name])
        try:
            closed = mt.utc_time(server)
        except ValueError:
            return None
        return self.read(name, closed) if closed <= at else None


def signals(lo, mid, hi):
    """Explicit directional contrasts. Missing activity never means fading activity."""
    if not all((lo, mid, hi)) or not mid.p:
        return {}
    p = mid.p
    if any(f.v is None for f in (lo, mid, hi)):
        return {}
    aligned = hi.p == p
    turn = lo.p == -p
    expanding = mid.v > 0
    falling = mid.v < 0
    tests = (
        aligned and expanding and hi.v > 0 and lo.p == p and lo.v > 0,
        aligned and mid.surge and turn and lo.v > 0,
        falling and turn and hi.v < 0,
        hi.p == -p and falling and turn and lo.v > 0,
        mid.prev_v > 0 and falling and turn and hi.v <= 0,
        mid.prev_v < 0 and expanding and lo.p == p and aligned,
        aligned and expanding and turn and lo.v < 0,
        hi.p == -p and expanding and lo.p == p and lo.v > 0,
        hi.p == -p and hi.v > 0 and falling and lo.v < 0,
        aligned and mid.prev_p == -p and lo.p == p and lo.prev_v < 0 and lo.v > 0,
        aligned and mid.faster and expanding and lo.faster and lo.p == p and hi.v >= 0,
        aligned and not mid.faster and falling and lo.prev_p == p and turn,
    )
    return {name: p if i in (0, 5, 6, 7, 9, 10) else -p
            for i, name in enumerate(FAMILIES) if tests[i]}


def offers(frames, atr):
    """Return directions and distances before inspecting any future quote or fill."""
    rows = []
    for i, name in enumerate(CENTERS, 1):
        lo, mid, hi = (frames[f] for f in FRAMES[i-1:i+2])
        if mid is None or not mid.p:
            continue
        # Center-only and price-only controls do not require volume evidence.
        rows.append((name + "/solo", -mid.p, atr, atr))
        if lo is None or hi is None:
            continue
        if lo.p == hi.p and hi.p:
            rows.append((name + "/price", hi.p, atr, atr))
        scale = max(atr, min(6 * atr, mid.atr))
        flow = max(atr, scale * (1.25 if mid.v == 1 and lo.v == 1 else
                                 .85 if mid.v == -1 and hi.v == -1 else 1.))
        for family, side in signals(lo, mid, hi).items():
            rows.append((name + "/" + family, side, scale, flow))
    return rows


class Tape:
    """Minute opens in UTC. Expensive gap checks and extrema are shared between paths."""
    def __init__(self, bars):
        self.rows = bars
        self.times = [b[0] for b in bars]
        self.gaps = {}
        self.breaks = []
        for i in range(1, len(bars)):
            first, end = self.times[i-1] + 60, self.times[i]
            if end != first:
                if end < first:
                    raise ValueError("unsorted_minutes")
                try:
                    self.gaps[i] = continuous.gap_minutes(first, end)
                except ValueError:
                    self.breaks.append(i)
        self.blocks = {}
        for i in range(0, len(bars), 60):
            part = bars[i:i+60]
            self.blocks[i] = (max(b[2] for b in part), min(b[3] for b in part))

    def limit(self, start):
        j = bisect_left(self.breaks, start + 1)
        return self.breaks[j] if j < len(self.breaks) else len(self.rows)

    def replay(self, index, side, width, fee, context=None):
        if side not in (-1, 1) or not isfinite(width) or width <= 0:
            raise ValueError("risk")
        price = self.rows[index][1]
        gap = 0
        peak = 0.
        limit = self.limit(index)
        for i in range(index, limit):
            t, op, high, low, close = self.rows[i]
            end = t + 60
            if i > index:
                gap += self.gaps.get(i, 0)
            worst = side * ((low if side > 0 else high) - price)
            best = side * ((high if side > 0 else low) - price)
            if worst <= -width + price * 1e-13:
                gain, reason = min(-width, side * (op - price)), "stop"
            elif context is None:
                if best < width * 1.5 - price * 1e-13:
                    continue
                gain, reason = width * 1.5, "target"
            else:
                gain = side * (close - price)
                peak = max(peak, gain)
                if peak < width:
                    continue
                # A confirmed lower-frame reversal on rising activity can protect
                # a gain before trailing starts. Neither signal loosens the stop.
                lo, mid = context(end)
                if lo and mid and lo.p == -side and lo.v == 1 and mid.v == -1:
                    reason = "turn"
                elif peak >= 1.5 * width and gain <= peak * (
                        .7 if lo and lo.p == side and lo.v == 1 else .85):
                    reason = "trail"
                elif gain <= 0:
                    reason = "protect"
                else:
                    continue
            return Outcome(end, gain * 10000 / price - fee, reason, gap)
        return Outcome(None, None, "gap" if limit < len(self.rows) else "boundary", gap)

    def follow(self, index, result, side, width, fee):
        """Post-exit diagnostics only. Never recycle a future extreme as an achievable exit."""
        start = result.end
        price = self.rows[index][1]
        unit = 10000 / price
        limit = self.limit(index)
        i = bisect_left(self.times, start)
        hit = [None] * 3
        thresholds = (0., fee, 1.5 * width * unit)
        high = low = None
        for horizon in HORIZONS:
            end = start + horizon * 60
            stop = min(limit, bisect_left(self.times, end, i))
            while i < stop:
                block = i % 60 == 0 and i + 60 <= stop
                if block:
                    h, l = self.blocks[i]
                else:
                    h, l = self.rows[i][2:4]
                best, worst = ((h - price, l - price) if side > 0 else (price - l, price - h))
                best *= unit
                worst *= unit
                if block and any(x is None and best >= y for x, y in zip(hit, thresholds)):
                    # Resolve the first minute rather than assigning the block's timestamp.
                    for j in range(i, i+60):
                        bar = self.rows[j]
                        value = side * (bar[2 if side > 0 else 3] - price) * unit
                        for k, threshold in enumerate(thresholds):
                            if hit[k] is None and value >= threshold:
                                hit[k] = (bar[0] + 60 - start) // 60
                elif not block:
                    for k, threshold in enumerate(thresholds):
                        if hit[k] is None and best >= threshold:
                            hit[k] = (self.times[i] + 60 - start) // 60
                high = best if high is None else max(high, best)
                low = worst if low is None else min(low, worst)
                i += 60 if block else 1
            if i > index and self.times[i-1] + 60 == end:
                net = side * (self.rows[i-1][4] - price) * unit - fee
                yield horizon, net, high - fee, low - fee, tuple(hit)
            if stop == limit:
                return
