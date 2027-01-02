"""Market availability and protective-stop evidence. No inferred executable quotes."""
from collections import Counter, defaultdict

from . import SYMBOLS
from .forecast import Quote

POLICIES = ("liquidate", "evidence", "hold")
MAX_AGE = 5
KINDS = ("quoted", "bid_only", "rejected", "isolated", "sparse", "market_silent")


def inspect(session):
    """One mask per server session. Only the diagnostic inspects the whole day."""
    import numpy as np
    if hasattr(session, "_availability"):
        return session._availability
    grid = session.grid
    width = len(grid)
    state = np.zeros((len(SYMBOLS), width), dtype=np.uint8)
    low = np.full(state.shape, np.nan)
    high = np.full(state.shape, np.nan)
    runs = np.zeros(state.shape, dtype=np.int32)
    if width:
        boundaries = np.r_[True, np.diff(grid) != 60]
        index = np.arange(width)
        for i, symbol in enumerate(SYMBOLS):
            _, rows = session.path(symbol, 0, 86400)
            ok = np.zeros(width, dtype=bool)
            if rows is not None:
                ok[grid.searchsorted(rows["t"])] = True
            state[i, ~ok] = 3
            # No run may span a scheduled closure.
            start = np.maximum.accumulate(np.where(ok, index+1, np.where(boundaries, index, 0)))
            runs[i] = index+1-start
            hints = session.evidence.get(symbol)
            if hints is None:
                continue
            hints = hints[hints["t"].searchsorted(grid[0]):hints["t"].searchsorted(grid[-1], "right")]
            idx = grid.searchsorted(hints["t"])
            valid = (grid[idx] == hints["t"]) & ~ok[idx]
            h = hints[valid]
            idx = idx[valid]
            good = (h["low"] > 0) & (h["high"] >= h["low"]) & np.isfinite(h["high"])
            state[i, idx] = np.where(good, 1, 2)
            low[i, idx[good]], high[i, idx[good]] = h["low"][good], h["high"][good]
        live = (state == 0).sum(axis=0)
        state[(state == 3) & (live < len(SYMBOLS)/2)] = 4
        state[(state == 4) & (live == 0)] = 5
    session._availability = state, runs, low, high
    return session._availability


class Quality:
    """Count minutes once per market, independently of account and trial counts."""
    def __init__(self):
        self.symbols = defaultdict(Counter)
        self.hours = defaultdict(Counter)
        self.months = defaultdict(Counter)
        self.scheduled = self.off_session = 0

    def observe(self, session):
        import numpy as np
        state, runs, _, _ = inspect(session)
        self.scheduled += len(session.grid)
        self.off_session += 1440 - len(session.grid)
        hour = (session.grid-session.zero)//3600
        for i, symbol in enumerate(SYMBOLS):
            totals = self.symbols[symbol]
            counts = np.bincount(state[i], minlength=len(KINDS))
            totals.update(dict(zip(KINDS, map(int, counts))))
            totals["extended_windows"] += int((runs[i] == 6).sum())
            totals["longest"] = max(totals["longest"], int(runs[i].max(initial=0)))
            hourly = np.bincount(hour*len(KINDS)+state[i], minlength=24*len(KINDS))
            for j, row in enumerate(hourly.reshape(24, -1)):
                self.hours[f"{symbol}/{j:02}"].update(dict(zip(KINDS, map(int, row))))
        month = session.day.strftime("%Y%m")
        self.months[month].update(dict(zip(KINDS, map(int, np.bincount(
            state.ravel(), minlength=len(KINDS))))))

    def report(self):
        return dict(scheduled_per_pair=self.scheduled, closed_per_pair=self.off_session,
                    by_symbol=dict(self.symbols), by_server_hour=dict(self.hours),
                    by_month=dict(self.months), categories=list(KINDS))


def protective_event(session, p, begin, end, policy):
    """Evaluate only the held prefix of the requested interval, before any next fill."""
    import numpy as np
    grid, rows = session.path(p.symbol, begin, end)
    if not len(grid):
        return None, {}
    stop = None
    if rows is not None and len(rows):
        hits = np.flatnonzero(rows["bl"] <= p.stop if p.side == 1 else rows["ah"] >= p.stop)
        if len(hits):
            r = rows[hits[0]]
            t = int(r["t"])
            stop = ("stop", t, Quote(float(r["bo"]), float(r["ao"])))
            grid = grid[:grid.searchsorted(t)]
    if not len(grid):
        return stop, {}
    state, runs, low, high = inspect(session)
    i = SYMBOLS.index(p.symbol)
    start = session.grid.searchsorted(grid[0])
    sl = slice(start, start+len(grid))
    if not state[i, sl].any():
        return stop, {}
    ix = np.flatnonzero(state[i, sl]) + start
    counts = Counter()
    for j in ix:
        t = int(session.grid[j])
        if t < p.opened:
            continue
        length = min(int(runs[i,j]), (t-p.opened)//60+1)
        kind = KINDS[state[i,j]]
        counts["missing_"+kind] += 1
        if kind == "bid_only":
            # Ask >= Bid proves some short stops, never their absence.
            if (low[i,j] <= p.stop if p.side == 1 else high[i,j] >= p.stop):
                counts["bid_stop_contact"] += 1
                return ("bid_stop", t, None), counts
            if p.side == 1 and policy != "liquidate":
                counts["bid_stop_clear"] += 1
                continue
        if length <= 5:
            counts["short_gap_minutes"] += 1
        elif policy == "hold":
            counts["unresolved_held_minutes"] += 1
        else:
            counts["gap_trigger_"+kind] += 1
            return ("gap", t, None), counts
    return stop, counts


def stale_mark(book, session):
    """A separate, bounded age diagnostic. Never used for risk, fills or qualification."""
    if not len(session.grid) or book.pending_fx or not book.position or book.position.due:
        return None
    p = book.position
    end = int(session.grid[-1])
    for age in range(1, MAX_AGE + 1):
        t = end-age*60
        if t < p.opened or t not in session.grid:
            break
        quotes = {s: q for s in (p.symbol, p.symbol[3:]+"JPY")
                  if (q := session.at(s, t, close=True)) is not None}
        value = book.mark(quotes)
        if value is not None:
            return dict(age_minutes=age, at=t, net_jpy=value-book.capital)
    return None
