"""Native lower-close hypotheses, separated from path labels."""
from functools import lru_cache
from statistics import median

from . import linked_market as m, mt4_bars as mt, swing_market as sm

WEEK = 7*mt.DAY


class Context(sm.Context):
    """Only advance over scheduled weekend labels for D1. Never impute price or activity."""
    def __init__(self, db, start, stop):
        super().__init__(db, start, stop)
        self.db, self.stop = db, stop
        self.window = lru_cache(maxsize=16384)(self._window)
        self.ext = None

    def _window(self, tf, t):
        sec = mt.SECONDS[tf]
        rows = []
        table = self.tables[tf]
        while len(rows) < 3:
            t -= sec
            item = table.get(t)
            if item is None:
                if tf == "D1" and (t//mt.DAY+3)%7 >= 5:
                    continue
                return None
            rows.append(item)
        c, b, a = rows
        if not a.closed < b.closed < c.closed:
            return None
        p, prev = m.sign(c.close-b.close), m.sign(b.close-a.close)
        v = old = surge = None
        if all(x.ticks and x.ticks > 0 for x in rows):
            v, old = m.sign(c.ticks-b.ticks), m.sign(b.ticks-a.ticks)
            surge = c.ticks > 1.5*b.ticks
        atr = (max(c.high,b.close)-min(c.low,b.close)+max(b.high,a.close)-min(b.low,a.close))/2
        return m.Frame(p,v,prev,old,abs(c.close-b.close)>abs(b.close-a.close),surge,atr), c,b,a

    def get(self, tf, t, at):
        row = self.window(tf, mt.bucket(t,mt.SECONDS[tf]))
        return row if row and row[1].closed <= at else None

    def frame(self, tf, at):
        server = mt.broker_time(at)
        if server > self.stop:
            # A long-lived trailing path may leave the current loading window.
            if not self.ext or not self.ext[0] <= server <= self.ext[1]:
                self.ext = (server, server+mt.DAY, sm.Context(self.db,server,server+mt.DAY))
            return self.ext[2].frame(tf,at)
        row = self.get(tf,server,at)
        return row[0] if row else None

    def release(self):
        self.window.cache_clear()
        del self.window, self.read
        if self.ext:
            del self.ext[2].read


def body(bar):
    return abs(bar.close-bar.opening)


def seasonal(ctx, tf, server, field):
    sec = mt.SECONDS[tf]
    stamp = mt.bucket(server,sec)-sec
    bars = [ctx.tables[tf].get(stamp-j*WEEK) for j in range(1,5)]
    values = [field(b) for b in bars if b and b.ticks]
    return median(values) if len(values) >= 3 else None


def confirmation(ctx, tf, family, side, at, lower, middle, upper, state, fee):
    """The chosen entry cannot precede the observation. Delayed tests use one new lower bar."""
    f, lo, prior, old = lower
    z, mid, before, earlier = middle
    u, hi = upper[:2]
    ix = m.FRAMES.index(tf)
    lt, ht = m.FRAMES[ix-1], m.FRAMES[ix+1]
    step = mt.SECONDS[lt]
    sec = mt.SECONDS[tf]
    server = mt.broker_time(at)
    if family in ("drive","climax","failure"):
        if family == "failure":
            border = hi.high if side > 0 else hi.low
            if side*(lo.close-border) <= 0 or side*(prior.close-border) > 0:
                return None
        nxt = ctx.tables[lt].get(server)
        if not nxt or nxt.closed != at+step:
            return False
        if family == "drive":
            ok = nxt.close > lo.high if side > 0 else nxt.close < lo.low
        elif family == "climax":
            ok = (nxt.low >= mid.low if side > 0 else nxt.high <= mid.high)
            ok = ok and mid.low < nxt.close < mid.high and side*(nxt.close-mid.close) >= body(mid)/2
        else:
            ok = (nxt.low <= border if side > 0 else nxt.high >= border) and side*(nxt.close-border)>0
        return nxt.closed if ok else None
    if family == "fade":
        v = seasonal(ctx,tf,server,lambda b:b.ticks)
        r = seasonal(ctx,tf,server,lambda b:b.high-b.low)
        if not v or not r:
            return False
        ok = mid.ticks < v and mid.high-mid.low >= r
    elif family == "rebound":
        ok = side*(hi.close-lo.close)*10000 >= 2*fee*lo.close
    elif family == "peak":
        start = mt.bucket(server,sec)-2*sec
        bars = [ctx.tables[lt].get(t) for t in range(start,start+sec,step)]
        if not bars or any(not b or not b.ticks or b.closed > at for b in bars):
            return False
        ok = max(range(len(bars)),key=lambda j:bars[j].ticks)*2 < len(bars)
    elif family == "bottom":
        ok = f.prev_v == f.v == 1 and body(lo) > body(prior)
    elif family == "pullback":
        depth = sum(max(0.,side*(a.close-b.close)) for a,b in ((old,prior),(prior,lo)))
        ok = depth <= (hi.high-hi.low)/4 and lo.ticks < prior.ticks
    elif family == "divergence":
        # Broker weekday seconds instead of elapsed weekend hours.
        elapsed = server-mt.bucket(server,mt.SECONDS[ht])
        span = mt.SECONDS[ht]
        if ht == "W1":
            elapsed, span = max(0, elapsed-mt.DAY), 5*mt.DAY
        ok = 2*elapsed < span
    elif family == "renewal":
        key = (tf,side,"sequence")
        epoch, last, count, depth = state.get(key,(None,None,0,None))
        if epoch != hi.closed:
            count, depth = 0, None
        if last != mid.closed:
            size = abs(before.close-earlier.close)
            count += 1
            state[key] = (hi.closed, mid.closed, count, size)
            return at if count == 2 and depth is not None and size < depth else None
        return None
    elif family == "acceleration":
        if not sm.large_body(mid):
            return None
        t = mt.bucket(server,sec)-sec
        history = [body(b) for j in range(1,21)
                   if (b := ctx.tables[tf].get(t-j*sec))]
        if len(history)<12:
            return False
        ok = body(mid) <= sorted(history)[int(.9*len(history))-1]
    elif family == "stall":
        ok = mid.high-mid.low < before.high-before.low and body(mid)<body(before)
    else:
        raise ValueError("unknown_family")
    return at if ok else None


def fresh(state, tf, mid, at, signals, step):
    """One onset per contiguous run in a center bar. A new center refreshes evidence."""
    last, stamp, names = state.get(tf, (None,None,()))
    state[tf] = at, mid, signals
    if stamp == mid and last == at-step:
        return {k:v for k,v in signals.items() if k not in names}
    return signals


def setup(rows):
    """H4 primary, H1 alternative, and a D1 exhaustion reversal."""
    lo, q, h, mid, d, w = (rows.get(k) for k in m.FRAMES[1:])
    if not all((lo,q,h,mid)):
        return
    fast, short, hour, main = (x[0] for x in (lo,q,h,mid))
    p = main.p
    if p and d and w and d[0].p == p and w[0].p != -p:
        if (hour.p == -p or hour.prev_p == -p) and fast.p == short.p == p:
            yield "swing",p,main.atr
    if hour.p and hour.p == short.p == fast.p and short.v == 1 and p != -hour.p:
        yield "day",hour.p,hour.atr
    if d and w and d[0].surge and w[0].p == d[0].p == -p and p and main.v == 1:
        if d[1].low < mid[1].close < d[1].high and fast.p == p:
            yield "daily",p,main.atr
