"""Online two-sided payoff estimates. No future labels or cash from a paper book."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite

from .decision import ROLL_RESERVE_BP, price
from .forecast import next_day

ALERTS = ("warning", "dual")
RANKINGS = ("expected", "payoff", "efficiency", "second", "random")
MIN_SAMPLES = 32
MIN_DAYS = 8
POOL_WEIGHT = 24


def group(view):
    confidence = view.confidence
    band = "price" if confidence is None else "high" if confidence >= .7 else "low"
    return view.warning, band, view.alarm


@dataclass(frozen=True)
class Estimate:
    observations: int
    days: int
    loss_probability: float
    gain_bp: float
    loss_bp: float

    @property
    def net(self):
        return self.gain_bp - self.loss_bp


class Payoff:
    """Separate forecasts for losses incurred and gains forgone by declining.

    Learn from all reported directions, including vetoes. Outcomes mature only
    at the next scheduled decision. The label is a delayed, one-day, unit-size
    proxy with reserve carry, never a trade's eventual P/L.
    """
    def __init__(self, stress):
        self.stress = stress
        self.bins = defaultdict(Counter)
        self.local = defaultdict(Counter)
        self.diagnostics = Counter()
        self.pending = None

    def estimate(self, key, symbol):
        c = self.bins.get(key)
        if not c or c["n"] < MIN_SAMPLES or c["days"] < MIN_DAYS:
            return None
        # Shrink thin symbol-specific cells towards the common activity,
        # warning and confidence group. Magnitudes include zero outcomes.
        n = c["n"]
        own = self.local[symbol, key]
        mass = own["n"] + POOL_WEIGHT
        def pooled(metric):
            return (own[metric] + POOL_WEIGHT*c[metric]/n) / mass
        probability = (own["losses"] + POOL_WEIGHT*(c["losses"]+1)/(n+2)) / mass
        return Estimate(n, c["days"], probability, pooled("gains_bp"), pooled("losses_bp"))

    def mature(self, day, quotes):
        if self.pending is None:
            return
        issued, rows = self.pending
        if next_day(issued) != day:
            raise ValueError("non-adjacent payoff observation")
        self.pending = None
        seen = set()
        d = self.diagnostics
        for symbol, key, side, entry, forecast in rows:
            end = quotes.get(symbol)
            if not entry or not end:
                d["unpriced"] += 1
                continue
            pnl = (side*(price(end, -side, self.stress)-price(entry, side, self.stress))
                   * 10000/entry.mid-self.stress*ROLL_RESERVE_BP)
            if not isfinite(pnl):
                raise ValueError("invalid payoff")
            c = self.bins[key]
            for bucket in (c, self.local[symbol, key]):
                bucket["n"] += 1
                bucket["losses"] += int(pnl < 0)
                bucket["gains_bp"] += max(0., pnl)
                bucket["losses_bp"] += max(0., -pnl)
            if key not in seen:
                c["days"] += 1
                seen.add(key)
            d["scored"] += 1
            if pnl < 0:
                d["losses"] += 1
                d["detected"] += int(key[0])
            elif pnl > 0:
                d["winners"] += 1
                d["winner_vetoes"] += int(key[0])
            if forecast is not None:
                d["predictions"] += 1
                d["squared_error"] += (forecast.loss_probability-int(pnl < 0))**2
                d["gain_absolute_error"] += abs(forecast.gain_bp-max(0., pnl))
                d["loss_absolute_error"] += abs(forecast.loss_bp-max(0., -pnl))

    def predict(self, views):
        return {s: self.estimate(group(v), s) for s,v in views.items()}

    def remember(self, day, views, fills, estimates):
        if self.pending is not None:
            raise ValueError("unsettled payoff observation")
        self.pending = day, [(s, group(v), v.side, fills.get(s), estimates[s])
                             for s,v in views.items() if v.side]

    def totals(self):
        return dict(self.diagnostics, pending=len(self.pending[1]) if self.pending else 0)


def measures(counts):
    def avg(field, n="predictions"):
        return counts[field]/counts[n] if counts[n] else None
    return dict(counts=dict(counts), loss_brier=avg("squared_error"),
                gain_mae_bp=avg("gain_absolute_error"), loss_mae_bp=avg("loss_absolute_error"),
                warning_recall=avg("detected","losses"),
                winner_rejection=avg("winner_vetoes","winners"))


def choose(candidates, method, draw):
    """Only feasible rows reach this function. Cash has a score of zero."""
    ranked = sorted(candidates, key=lambda x: (x[0],x[1]), reverse=True)
    for rank, (_, _, row) in enumerate(ranked, 1):
        row["rank"] = rank
    ix = 0
    if method == "second":
        ix = min(1, len(ranked)-1)
    elif method == "random":
        ix = int(draw*len(ranked))
    return ranked[ix]


def score(row, method):
    value = row["expected_jpy"]
    if method == "efficiency":
        return row["edge_bp"] / (row["stop_bp"] + row["cost_bp"])
    if method == "payoff" and "gain_bp" in row:
        # Both components are already net of costs. Do not charge twice.
        return .5 * (value + row["cash_per_bp"] * (row["gain_bp"]-row["loss_bp"]))
    return value
