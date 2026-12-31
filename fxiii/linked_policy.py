"""Fit on completed training days. Rank without access to fills or future labels."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from . import allocation, decision_research, mt4_bars as mt
from .linked_market import ARMS

MIN_PATHS, MIN_DAYS = 100, 30
METHODS = ("linked", "first", "random", "fixed", "price", "solo")


def cells(features):
    for name, side, scale, flow in features:
        for arm in ARMS if not name.endswith(("/solo", "/price")) else ("base",):
            yield name + ":" + arm, side, (scale if arm == "scale" else flow if arm == "flow" else None)


class Results:
    def __init__(self, fee):
        self.fee = fee
        self.counts = Counter()
        self.days = defaultdict(lambda: [0, 0.])
        self.pairs = Counter()

    def add(self, day, symbol, path, opened, switch=0.):
        self.counts["signals"] += 1
        if not path or path[1] is None:
            self.counts[path[2] if path else "unfilled"] += 1
            return
        end, net, reason, gap = path
        y = net - switch
        self.counts.update(n=1, net=y, wins=int(y > 0), minutes=(end-opened)/60,
                           stress=y-2*(self.fee+switch), stops=int(reason == "stop"),
                           touched=int(bool(gap)), clean_net=y if not gap else 0.,
                           positive=max(0., y), negative=min(0., y))
        self.days[day][0] += 1
        self.days[day][1] += y
        self.pairs[symbol] += y

    def report(self):
        z = self.counts
        est = decision_research.daily(self.days, MIN_PATHS, MIN_DAYS, False)
        return dict(z, days=len(self.days), estimate=est,
                    mean=z["net"]/z["n"] if z["n"] else None,
                    ex_day=z["net"]-max(t for _, t in self.days.values()) if len(self.days)>1 else None,
                    ex_pair=z["net"]-max(self.pairs.values()) if len(self.pairs)>1 else None)


@dataclass(frozen=True)
class Option:
    symbol: str
    side: int
    key: str
    width: float
    mark: float
    fx: float | None


def candidates(records):
    # No realized quantities enter this projection, including the presence of an entry.
    result = []
    for symbol, inputs in records:
        mark, fx, atr, features = inputs
        for key, side, scaled in cells(features):
            width = scaled or atr * (2 if key.endswith(":double") else 1)
            result.append(Option(symbol, side, key, width, mark, fx))
    return result


def choose(at, options, model, previous, fee, switch):
    rng = Random(f"linked/{decision_research.CONTROL_SEED}/{at}")
    linked = [o for o in options if not o.key.endswith(("/solo:base", "/price:base"))]
    chosen = {}
    if linked:
        # Sample physical paths once even when several entry predicates name them.
        unique = {}
        for o in linked:
            family, arm = o.key.split(":")
            trailing = family.split("/")[0] if arm == "flow" else ""
            unique.setdefault((o.symbol, o.side, o.width, trailing), o)
        chosen["random"] = rng.choice(list(unique.values()))
    ranks = {}
    for o in options:
        stats = model.get(o.key)
        if not stats:
            continue
        arm = o.key.split(":")[1]
        names = (("solo",) if "/solo:" in o.key else ("price",) if "/price:" in o.key else
                 ("first", "linked", "fixed") if arm == "base" else ("first", "linked"))
        tie = rng.random()
        for method in names:
            extra = switch if previous.get(method) not in (None, o.key) else 0.
            edge = stats["lower"] - extra
            if method == "linked" and (edge <= 0 or
                    (arm != "flow" and 15000*o.width/o.mark <= fee+extra)):
                continue
            rank = (edge, tie)
            if method not in ranks or rank > ranks[method]:
                chosen[method], ranks[method] = o, rank
    return chosen


class Account:
    """One funded paper slot. Settlement is visible only after its timestamp."""
    def __init__(self, equity, fee, switch):
        self.equity = self.peak = self.opening = equity
        self.initial = equity
        self.fee, self.switch = fee, switch
        self.day = self.pending = self.previous = None
        self.counts = Counter()
        self.dd = 0.

    def settle(self, at):
        if self.pending and self.pending[0] is not None and self.pending[0] <= at:
            end, gain = self.pending
            self.pending = None
            self.equity += gain
            self.peak = max(self.peak, self.equity)
            self.dd = max(self.dd, 1-self.equity/self.peak)
            self.counts.update(closed=1, wins=int(gain > 0))

    def step(self, at, choice, fill, path):
        day = mt.broker_time(at)//86400
        if day != self.day:
            # Settle the previous day first, including a close exactly on the boundary.
            if self.pending:
                self.settle(mt.utc_time(day*86400))
            self.day, self.opening = day, self.equity
        self.settle(at)
        if self.pending:
            reason = "occupied"
        elif not choice:
            reason = "pass"
        else:
            cost = self.switch if self.previous not in (None, choice.key) else 0.
            def size(p):
                risk = 10000*choice.width/p
                if not choice.fx or risk <= self.fee + cost:
                    return 0.
                return allocation.allocate(choice.symbol, p, choice.fx, risk, self.fee+cost,
                    self.equity, self.peak, self.opening, [], allocation.PAPER,
                    mode="risk", complete=True)["lots"]
            lots = size(choice.mark)
            if not lots:
                reason = "allocation"
            elif not fill:
                reason = "unfilled"
            elif not (lots := min(lots, size(fill[1]))):
                reason = "recheck"
            else:
                self.previous = choice.key
                gross = lots * allocation.PAPER.size * fill[1] * choice.fx
                self.pending = (path[0], gross*(path[1]-cost)/10000 if path[0] else None)
                reason = "submitted"
        self.counts[reason] += 1
        return reason

    def report(self, end):
        self.settle(end)
        return dict(counts=self.counts, realized_jpy=self.equity-self.initial,
                    closed_drawdown=self.dd, pending=bool(self.pending),
                    comparable=not self.pending and self.counts["closed"] > 0)


def difference(z, left, right):
    if left is None or right is None:
        z["missing"] += 1
    else:
        z.update(n=1, delta=left-right, better=int(left > right))


def evaluate(hours, model, cfg, end, log):
    fee, switch = cfg["fee"], cfg["switch"]
    previous = {}
    stats = {m: Results(fee) for m in METHODS}
    accounts = {m: Account(cfg["initial"], fee, switch) for m in METHODS}
    decisions = Counter()
    comparisons = defaultdict(Counter)
    mix = defaultdict(Counter)
    last = None
    for at, records in hours:
        if last is not None and last >= at:
            raise ValueError("clock")
        last = at
        day = mt.broker_time(at)//86400
        options = candidates((s, v["inputs"]) for s, v in sorted(records.items()))
        selected = choose(at, options, model, previous, fee, switch)
        reason = ("use" if "linked" in selected else "wait" if "first" in selected
                  else "insufficient" if "random" in selected else "outside")
        decisions[reason] += 1
        values, trace, actions = {}, {}, {}
        for method in METHODS:
            choice = selected.get(method)
            path = fill = None
            if choice:
                row = records[choice.symbol]
                fill = row["fill"]
                path = row["outcomes"].get(choice.key)
                extra = switch if previous.get(method) not in (None, choice.key) else 0.
                previous[method] = choice.key
                stats[method].add(day, choice.symbol, path, fill[0] if fill else None, extra)
                mix[method][choice.key] += 1
                if path and path[1] is not None:
                    values[method] = path[1]-extra
                trace[method] = [choice.symbol, choice.side, choice.key, extra,
                                 (model.get(choice.key) or {}).get("lower")]
            actions[method] = accounts[method].step(at, choice, fill, path)
        for m in ("first", "linked"):
            if m in selected:
                for other in ("random", "solo", "price", "fixed"):
                    difference(comparisons[m+"/"+other], values.get(m), values.get(other))
        if reason == "wait":
            difference(comparisons["wait/first"], 0., values.get("first"))
        log(dict(at=at, reason=reason, choices=trace, accounts=actions))
    return dict(decisions=decisions, methods={m: v.report() for m,v in stats.items()},
                accounts={m: v.report(end) for m,v in accounts.items()},
                pairs=comparisons, mix=dict(mix))
