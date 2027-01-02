"""Market availability and protective-stop evidence. No inferred executable quotes."""
from collections import Counter, defaultdict

from . import SYMBOLS
from .forecast import Quote
from .triangles import MAX_MINUTES, prefix, clears

POLICIES = ("liquidate", "evidence", "corroborated", "hold")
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
        self.last = {}

    def observe(self, session):
        import numpy as np
        state, runs, _, _ = inspect(session)
        self.scheduled += len(session.grid)
        self.off_session += 1440 - len(session.grid)
        hour = (session.grid-session.zero)//3600
        self.last = {}
        for i, symbol in enumerate(SYMBOLS):
            totals = self.symbols[symbol]
            counts = np.bincount(state[i], minlength=len(KINDS))
            totals.update(dict(zip(KINDS, map(int, counts))))
            totals["extended_windows"] += int((runs[i] == 6).sum())
            totals["longest"] = max(totals["longest"], int(runs[i].max(initial=0)))
            # Complete windows are only for audit. Never consult their final
            # length, M1 completeness or later peer updates in protective_event.
            ends = np.flatnonzero((runs[i] >= 6) & np.r_[runs[i,1:] <= 1, True]) if len(hour) else []
            for end in ends:
                start = end-int(runs[i,end])+1
                part = state[i,start:end+1]
                if (part == 1).all():
                    label = "bid_complete"
                elif (part == 1).any():
                    label = "bid_partial"
                elif (part == 2).any():
                    label = "contains_rejections"
                elif (part == 3).all():
                    label = "isolated"
                elif (part == 5).all():
                    label = "market_silent"
                else:
                    label = "mixed_or_sparse"
                totals["extended_"+label] += 1
                if len(part) <= MAX_MINUTES and (part == 3).all():
                    interval = prefix(session, symbol, int(session.grid[end]), len(part))
                    if interval is not None:
                        totals["cross_supported_windows"] += 1
                        totals["cross_supported_minutes"] += len(part)
                totals["extended_minutes"] += len(part)
                self.hours[f"{symbol}/{hour[start]:02}"]["extended_starts"] += 1
            self.last[symbol] = self.end_age(session, symbol)
            if len(hour):
                totals["sessions"] += 1
                totals["unpriced_end"] += int(self.last[symbol] != 0)
                totals["recent_only"] += int(self.last[symbol] not in (0,None))
            hourly = np.bincount(hour*len(KINDS)+state[i], minlength=24*len(KINDS))
            for j, row in enumerate(hourly.reshape(24, -1)):
                self.hours[f"{symbol}/{j:02}"].update(dict(zip(KINDS, map(int, row))))
        month = session.day.strftime("%Y%m")
        self.months[month].update(dict(zip(KINDS, map(int, np.bincount(
            state.ravel(), minlength=len(KINDS))))))

    @staticmethod
    def end_age(session, symbol):
        if len(session.grid):
            end = int(session.grid[-1])
            for age in range(MAX_AGE+1):
                t = end-age*60
                if t not in session.grid:
                    break
                if (session.at(symbol,t,close=True) is not None and
                        (symbol.endswith("JPY") or session.at(symbol[3:]+"JPY",t,close=True) is not None)):
                    return age
        return None

    def report(self):
        return dict(last_synchronous_age_minutes=self.last, scheduled_per_pair=self.scheduled, closed_per_pair=self.off_session,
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
        elif (policy == "corroborated" and length <= MAX_MINUTES
              and (state[i, j-length+1:j+1] == 3).all()
              and clears(prefix(session, p.symbol, t, length), p)):
            counts["cross_held_minutes"] += 1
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


def inventory(home, history, first, last):
    """Prepared input audit only. No forecasts, artificial signals, positions or outcomes."""
    from . import prepared
    from .study import digest, encode, fingerprint
    if first > last or any(d.weekday() >= 5 for d in (first, last)):
        raise ValueError("quality audit requires weekday bounds")
    files, coverage = prepared.selected(history, first, last, first)
    quality = Quality()
    for session in prepared.sessions(history, files, first, last):
        quality.observe(session)
    raw = encode(dict(start=first.isoformat(), last=last.isoformat(), code=fingerprint(),
                      coverage=coverage, inputs=digest(encode(files)), quality=quality.report(),
                      simulation=False, execution=False, dispatch=False, network_calls=0))
    key = digest(raw)
    folder = home/"quality"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/(key+".local.json")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("damaged quality report")
    else:
        with path.open("xb") as f:
            f.write(raw)
    return key
