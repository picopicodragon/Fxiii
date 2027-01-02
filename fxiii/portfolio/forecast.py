"""One causal cross-sectional panel. No strategy list, themes or AI requests."""
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from math import isfinite, log, sqrt
from statistics import fmean, stdev

from . import ANCHORS, CURRENCIES, SYMBOLS

HORIZONS = (1, 5, 21, 63)
LABEL = 5  # Model target in weekdays, never an exit deadline
MIN_BLOCKS = 52
MAX_BLOCKS = 156


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float

    def __post_init__(self):
        if not (0 < self.bid <= self.ask and isfinite(self.ask)):
            raise ValueError("invalid quote")

    @property
    def mid(self):
        return (self.bid + self.ask) * .5

    @property
    def width(self):
        return (self.ask - self.bid) * 10000 / self.mid


@dataclass(frozen=True)
class Forecast:
    day: date
    count: int
    latest_end: date | None
    predictions: dict
    sigma: dict
    coefficients: tuple
    reason: str
    correlations: dict | None = None


def next_day(day):
    return day + timedelta(days=3 if day.weekday() == 4 else 1)


def centered(quotes, prices=None):
    prices = prices or {}
    if not all(s in quotes or s in prices for s in ANCHORS):
        return None
    levels = {c: 0. if c == "JPY" else log(quotes[c + "JPY"].mid if c+"JPY" in quotes else prices[c+"JPY"]) * 10000
              for c in CURRENCIES}
    mean = fmean(levels.values())
    return {c: v - mean for c, v in levels.items()}


def features(panel):
    if len(panel) < 64 or any(panel[-1-k] is None for k in (0, *HORIZONS)):
        return None
    pairs = [(a, b) for a, b in zip(panel[-22:-1], panel[-21:])
             if a is not None and b is not None]
    if len(pairs) < 15:
        return None
    x, moves = {}, {}
    for c in CURRENCIES:
        moves[c] = [b[c] - a[c] for a, b in pairs]
        scale = max(10., stdev(moves[c]))
        x[c] = tuple(max(-3., min(3., (panel[-1][c] - panel[-1-k][c]) /
                                   (scale * sqrt(k)))) for k in HORIZONS)
    sigma = {s: max(10., stdev(a-b for a, b in zip(moves[s[:3]], moves[s[3:]])))
             for s in SYMBOLS}
    return x, sigma


def correlations(panel):
    """Pair returns from the same adjacent observations as volatility."""
    import numpy as np
    changes = [{c: b[c]-a[c] for c in CURRENCIES}
               for a, b in zip(panel[-22:-1], panel[-21:]) if a is not None and b is not None]
    if len(changes) < 15:
        return {}
    x = np.array([[d[s[:3]]-d[s[3:]] for d in changes] for s in SYMBOLS])
    x -= x.mean(axis=1, keepdims=True)
    length = np.linalg.norm(x, axis=1)
    x /= np.where(length > 0, length, 1.)[:, None]
    cross = np.clip(x @ x.T, -1., 1.)
    return {s: {t: float(cross[i,j]) for j,t in enumerate(SYMBOLS) if length[j]}
            for i,s in enumerate(SYMBOLS) if length[i]}


def fit(blocks):
    """One row group per disjoint five-weekday return. Constant ridge penalty."""
    import numpy as np
    xx = np.sum([b[1] for b in blocks], axis=0)
    xy = np.sum([b[2] for b in blocks], axis=0)
    beta = np.linalg.solve(xx + np.eye(len(HORIZONS)) * len(blocks) * 2., xy)
    return tuple(map(float, beta))


def shuffle(day, values, seed):
    order = sorted(CURRENCIES, key=lambda c: sha256(f"{seed}/{day}/{c}".encode()).digest())
    return {c: values[k] for c, k in zip(CURRENCIES, order)}


class Panel:
    """Update once per scheduled weekday, including absent observations."""

    def __init__(self, seed):
        self.seed = seed
        self.last = self.pending = None
        self.rows = deque(maxlen=64)
        self.blocks = deque(maxlen=MAX_BLOCKS)
        self.beta = ()

    def update(self, day, quotes, prices=None):
        if day.weekday() >= 5 or self.last and day != next_day(self.last):
            raise ValueError("missing or repeated session")
        self.last = day
        current = centered(quotes, prices)
        self.rows.append(current)
        # Labels are Monday to Monday. Missing endpoints void the entire block.
        if day.weekday() == 0:
            if self.pending and current is not None:
                import numpy as np
                prior, x = self.pending
                a = np.array([x[c] for c in CURRENCIES])
                y = np.array([max(-500., min(500., current[c] - prior[c])) for c in CURRENCIES])
                self.blocks.append((day, a.T @ a, a.T @ y))
            self.pending = None
            while self.blocks and (day - self.blocks[0][0]).days >= 7 * MAX_BLOCKS:
                self.blocks.popleft()
            self.beta = fit(self.blocks) if len(self.blocks) >= MIN_BLOCKS else ()
        count = len(self.blocks)
        end = self.blocks[-1][0] if count else None
        data = features(list(self.rows))
        if not data:
            return Forecast(day, count, end, {}, {}, self.beta,
                            "anchor_missing" if current is None else "history_missing")
        x, sigma = data
        if day.weekday() == 0:
            self.pending = current, x
        if not self.beta:
            return Forecast(day, count, end, {}, sigma, (), "training")
        pred = {c: sum(a * b for a, b in zip(self.beta, x[c])) for c in CURRENCIES}
        mean = fmean(pred.values())
        pred = {c: v - mean for c, v in pred.items()}
        trend = {c: (current[c] - self.rows[-22][c]) * LABEL / 21 for c in CURRENCIES}
        arms = dict(ridge=pred, momentum=trend, permuted=shuffle(day, pred, self.seed))
        return Forecast(day, count, end, arms, sigma, self.beta, "ready", correlations(list(self.rows)))
