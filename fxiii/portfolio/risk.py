"""Paper-only sizing. All multipliers can reduce, never expand, the risk budget."""
from collections import Counter
from math import prod
from statistics import median

SIZING = ("fixed", "drawdown", "adaptive")


class Risk:
    def __init__(self, policy):
        if policy not in SIZING:
            raise ValueError("unknown sizing policy")
        self.policy = policy
        self.streak = self.age = self.underwater = self.longest = 0
        self.previous = None
        self.stats = Counter()

    def settled(self, trade):
        if trade["net_jpy"] < 0:
            self.streak += 1
            self.previous = trade["symbol"], trade["side"]
            self.age = 0
            self.stats["max_loss_streak"] = max(self.stats["max_loss_streak"], self.streak)
        elif trade["net_jpy"] > 0:
            self.previous = None
            self.streak = 0
        self.stats["settled_net_jpy"] += trade["net_jpy"]
        self.stats["opened_notional_closed_jpy"] += trade["basis"]

    def allocation(self, forecast, symbol, view, side, equity, peak, limit):
        if self.policy == "fixed":
            return 1., {}
        dd = max(0., 1-equity/peak)
        pressure = max(.5, 1-.5*dd/limit)
        # Loss streak fades during a pause. Peak equity and lock never reset.
        recent = min(self.streak, 3) * max(0., 1-self.age/10)
        factors = dict(drawdown=pressure, streak=1/(1+.35*recent))
        if self.policy == "adaptive":
            sigma = forecast.sigma[symbol]
            normal = median(forecast.sigma.values())
            confidence = view.confidence if view and view.confidence is not None else 1.
            factors.update(confidence=max(.5, min(1., confidence)),
                           volatility=min(1., normal/max(1., sigma)),
                           activity=.8 if view and view.alarm else 1.)
            if self.previous and recent:
                prior, sign = self.previous
                rho = (forecast.correlations or {}).get(prior, {}).get(symbol)
                if rho is not None:
                    factors["correlation"] = 1-.5*max(0., rho*side*sign)*min(1., recent)
                else:
                    self.stats["correlation_unavailable"] += 1
        return max(0., min(1., prod(factors.values()))), factors

    def end(self, equity, peak, holding, traded, open_session):
        if not open_session:
            return
        self.age += 1
        self.stats["scheduled_days"] += 1
        self.stats["exposed_days"] += int(holding)
        self.stats["entry_days"] += int(traded)
        if equity is None:
            self.stats["unknown_days"] += 1
            return
        if equity < peak:
            self.underwater += 1
            self.longest = max(self.longest, self.underwater)
            self.stats["near_limit_days"] += int(1-equity/peak >= .079)
        else:
            self.stats["recoveries"] += int(self.underwater > 0)
            self.underwater = 0

    def report(self):
        s = self.stats
        exposure = s["exposed_days"]
        capital = s["opened_notional_closed_jpy"]
        return dict(policy=self.policy, counts=dict(s), unrecovered_days=self.underwater,
                    longest_underwater_priced_days=self.longest,
                    net_per_exposed_day=s["settled_net_jpy"]/exposure if exposure else None,
                    net_per_notional_bp=1e4*s["settled_net_jpy"]/capital if capital else None)
