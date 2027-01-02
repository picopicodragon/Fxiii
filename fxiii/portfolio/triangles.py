"""Diagnostic FX cross ranges. These are neither quotes nor stop fills."""
from math import isfinite

from . import CURRENCIES, SYMBOLS

MAX_MINUTES = 15
MAX_RANGE_BP = 15.
BUFFER_BP = 5.


def leg(a, b):
    if a+b in SYMBOLS:
        return a+b, False
    if b+a in SYMBOLS:
        return b+a, True
    return None


def paths(symbol):
    a, b = symbol[:3], symbol[3:]
    for via in CURRENCIES:
        if via in (a,b):
            continue
        x, y = leg(a,via), leg(via,b)
        if x and y:
            yield x,y


ROUTES = {s:tuple(paths(s)) for s in SYMBOLS}


def bounds(session, pair, t):
    """All observed two-leg routes, including inverse legs, on one server minute."""
    low, high, seen = float("inf"), 0., 0
    for legs in ROUTES[pair]:
        left = right = 1.
        for name, inverse in legs:
            table = session.tables.get(name)
            if table is None:
                break
            i = table["t"].searchsorted(t)
            if i == len(table) or table["t"][i] != t:
                break
            row = table[i]
            a,b = float(row["bl"]), float(row["ah"])
            if not 0 < a <= b or not isfinite(b):
                return None
            left *= 1/b if inverse else a
            right *= 1/a if inverse else b
        else:
            seen += 1
            low, high = min(low,left), max(high,right)
    if seen < 2 or not 0 < low <= high or (high/low-1)*10000 > MAX_RANGE_BP:
        return None
    return low, high


def prefix(session, pair, end, length):
    """Check the complete prefix known at minute end. No future gap length or reopening."""
    if not 6 <= length <= MAX_MINUTES:
        return None
    key = pair, end, length
    if not hasattr(session, "_cross_prefix"):
        session._cross_prefix = {}
    cache = session._cross_prefix
    if key in cache:
        return cache[key]
    if length == 6:
        prior = end-length*60
        quote = session.at(pair,prior,close=True) if prior in session.grid else None
        anchor = bounds(session,pair,prior) if quote is not None else None
        if (not anchor or quote.ask < anchor[0]*(1-BUFFER_BP/10000)
                or quote.bid > anchor[1]*(1+BUFFER_BP/10000)):
            cache[key] = None
            return None
        low, high = float("inf"), 0.
        first = prior+60
    else:
        previous = prefix(session,pair,end-60,length-1)
        if previous is None:
            cache[key] = None
            return None
        low, high = previous
        first = end
    for t in range(first,end+1,60):
        interval = bounds(session,pair,t)
        if interval is None:
            cache[key] = None
            return None
        low, high = min(low,interval[0]), max(high,interval[1])
    cache[key] = low, high
    return cache[key]


def clears(interval, position):
    if interval is None:
        return False
    if position.side > 0:
        return interval[0]*(1-BUFFER_BP/10000) > position.stop
    return interval[1]*(1+BUFFER_BP/10000) < position.stop
