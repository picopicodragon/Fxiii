"""Read-only diagnostics. None of these outcomes feeds the trading model."""
from collections import Counter, defaultdict, deque
from datetime import date
from math import ceil, expm1, log, log1p
from random import Random

from .decision import price
from .forecast import LABEL


def target(goal_pct):
    growth = log1p(goal_pct / 100.)
    return dict(annual_percent=goal_pct, wealth_multiple=1 + goal_pct / 100,
                required_monthly_pct=100 * expm1(growth / 12),
                required_252_day_pct=100 * expm1(growth / 252))


def score(book, goal):
    r = book.summary()
    end = r["end_liquidation_estimate_jpy"]
    days = (date.fromisoformat(book.curve[-1]["day"]) - date.fromisoformat(book.curve[0]["day"])).days + 1
    cagr = None
    if days >= 365 and end is not None and end > 0:
        cagr = 100 * expm1(log(end / book.capital) * 365.2425 / days)
    r["scenario_cagr_pct"] = cagr
    r["gap_to_objective_pct_points"] = None if cagr is None else goal - cagr
    return r


def paired(a, b, seed, block=20, trials=1000):
    """Paired moving-block resampling of daily yen differences. Descriptive only."""
    if [d["day"] for d in a.curve] != [d["day"] for d in b.curve]:
        raise ValueError("different sessions")
    diffs = [0.]
    for x, y in zip(a.curve, b.curve):
        if x["equity"] is None or y["equity"] is None:
            return dict(status="unpriced", delta_jpy=None)
        diffs.append(x["equity"] - y["equity"])
    n = len(diffs) - 1
    result = dict(status="few_blocks", delta_jpy=diffs[-1])
    if n < block * 10:
        return result
    rng = Random(seed)
    sims = []
    for _ in range(trials):
        total = 0.
        for i in range(0, n, block):
            size = min(n-i, block)
            j = rng.randrange(n-size+1)
            total += diffs[j+size] - diffs[j]
        sims.append(total)
    sims.sort()
    result.update(status="exploratory", low_jpy=sims[int(.025*trials)],
                  high_jpy=sims[ceil(.975*trials)-1])
    return result


class Outcomes:
    """A five-weekday observation horizon for chosen and bypassed signals."""
    def __init__(self):
        self.pending = deque()
        self.by_reason = defaultdict(Counter)

    def observe(self, quotes, audit):
        if len(self.pending) == LABEL:
            before, items = self.pending.popleft()
            for item in items:
                s = item["symbol"]
                row = self.by_reason[item["reason"]]
                row["scheduled"] += 1
                if s not in quotes or s not in before:
                    row["missing"] += 1
                    continue
                side = 1 if item["expected_bp"] > 0 else -1 if item["expected_bp"] < 0 else 0
                if not side:
                    row["neutral"] += 1
                    continue
                realized = side * (price(quotes[s], -side, 1) - price(before[s], side, 1))
                row["after_crossing_bp_sum"] += realized * 10000 / before[s].mid
                row["in_favour"] += int(realized > 0)
                row["against"] += int(realized < 0)
                row["unchanged"] += int(realized == 0)
        self.pending.append((quotes, audit))

    def report(self):
        return dict(by_reason=dict(self.by_reason),
                    right_censored=sum(len(items) for _, items in self.pending),
                    holding_rule=False, includes_swap=False, horizon_weekdays=LABEL)
