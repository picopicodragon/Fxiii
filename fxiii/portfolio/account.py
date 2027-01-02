"""One yen account per counterfactual. Stop and liquidation never cross at mid."""
from collections import Counter
from dataclasses import asdict, dataclass
from math import floor

from .decision import (ROLL_RESERVE_BP, SLIP_BP, DAILY_LOSS, DRAWDOWN, Intent, fill_terms,
                       prepare, price, rate)
from .market import NOON, FILL
from .forecast import LABEL, Quote
from .rakuten import lots
from .quality import protective_event, stale_mark
from .risk import Risk


@dataclass
class Position:
    symbol: str
    side: int
    units: int
    entry: float
    stop: float
    opened: int
    basis: float
    carry: float = 0.
    due: str = ""


def settle_swap(swap_per_10000, units):
    # JPY receipts round down, debits round away from zero.
    from decimal import Decimal, ROUND_FLOOR
    return int((Decimal(str(swap_per_10000)) * units / 10000).to_integral_value(rounding=ROUND_FLOOR))


def liquidate(p, value, quotes):
    pnl = (value - p.entry) * p.side * p.units
    return pnl * rate(p.symbol, quotes, pnl)


def first_event(session, p, begin, end, trailing=0):
    """First protective stop or interruption. Only observations through the event count."""
    import numpy as np
    grid, rows = session.path(p.symbol, begin, end)
    if not len(grid):
        return None, 0, trailing
    if rows is None or not len(rows):
        if len(grid) + trailing > 5:
            return ("gap", int(grid[5 - trailing]), None), 0, 0
        return None, len(grid), len(grid) + trailing
    triggers = rows["bl"] <= p.stop if p.side == 1 else rows["ah"] >= p.stop
    hits = np.flatnonzero(triggers)
    last = int(hits[0]) if len(hits) else len(rows) - 1
    stop_time = int(rows["t"][last]) if len(hits) else int(grid[-1] + 60)
    times = np.r_[grid[0] - 60, rows["t"][:last+1]]
    if not len(hits):
        times = np.r_[times, stop_time]
    missing = np.diff(times) // 60 - 1
    if missing[0] + trailing > 5:
        return ("gap", int(grid[5 - trailing]), None), 0, 0
    gaps = np.flatnonzero(missing > 5)
    if len(gaps):
        i = int(gaps[0])
        return ("gap", int(times[i] + 360), None), int(missing[:i].sum()), 0
    if len(hits):
        r = rows[last]
        q = Quote(float(r["bo"]), float(r["ao"]))
        return ("stop", stop_time, q), int(missing.sum()), 0
    return None, int(missing.sum()), int(missing[-1])


class Book:
    def __init__(self, arm, stress, capital, service, *, gap_stop=False, rules=None):
        self.rules = rules
        self.risk = Risk(rules["sizing"]) if rules else None
        self.auxiliary_mark = None
        self.gap_stop = gap_stop
        self.arm, self.stress = arm, stress
        self.capital = self.cash = self.peak = self.opening = self.equity = capital
        self.service, self.month = service, None
        self.position = None
        self.pending_fx = None
        self.costs = Counter()
        self.flags = Counter()
        self.counts = Counter()
        self.trades, self.curve = [], []
        self.streamed = Counter()
        self.max_dd = 0.
        self.locked = False
        self.trailing = 0

    def mark(self, quotes):
        if self.pending_fx:
            return None
        p = self.position
        if not p:
            return self.cash
        if p.symbol not in quotes:
            return None
        try:
            value = price(quotes[p.symbol], -p.side, self.stress)
            return self.cash + liquidate(p, value, quotes)
        except ValueError:
            return None

    def observe(self, equity):
        if equity is None:
            self.flags["unknown_mark"] += 1
            return
        self.equity = equity
        self.peak = max(self.peak, self.equity)
        self.max_dd = max(self.max_dd, 1 - self.equity / self.peak)
        self.locked |= self.max_dd >= DRAWDOWN

    def close(self, session, t, q, reason):
        p = self.position
        ref = p.symbol[3:] + "JPY"
        value = price(q, -p.side, self.stress)
        if reason == "stop" or p.due == "bid_stop" or (self.gap_stop and reason == "gap"):
            # A gap uses the worse executable open, not the stop threshold.
            extra = (self.stress - 1) * q.width / 2 + self.stress * SLIP_BP
            at_stop = p.stop * (1 - p.side * extra / 10000)
            value = min(value, at_stop) if p.side == 1 else max(value, at_stop)
        # A missing conversion must not undo the exit or accrue another rollover.
        self.pending_fx = dict(**asdict(p), paper_lots=lots(p.units), closed=t,
                               value=value, reason=reason,
                               quote_pnl=(value - p.entry) * p.side * p.units)
        self.position = None
        fx = None if p.symbol.endswith("JPY") else session.at(ref, t)
        self.settle({ref: fx} if fx else {}, t)
        if self.pending_fx:
            self.flags["unknown_conversion"] += 1

    def settle(self, quotes, t):
        pending = self.pending_fx
        if not pending:
            return
        symbol = pending["symbol"]
        if not symbol.endswith("JPY") and symbol[3:] + "JPY" not in quotes:
            return
        pnl = pending["quote_pnl"] * rate(symbol, quotes, pending["quote_pnl"])
        self.cash += pnl
        self.trades.append(dict(**pending, converted=t, price_jpy=pnl,
                                net_jpy=pnl + pending["carry"]))
        self.pending_fx = None
        if self.risk:
            self.risk.settled(self.trades[-1])
        self.observe(self.cash)

    def guard(self, session, begin, end):
        p = self.position
        if not p:
            return
        if not p.due:
            if self.rules:
                policy = "liquidate" if self.gap_stop else self.rules["gap_policy"]
                event, obs = protective_event(session, p, begin, end, policy)
                self.counts.update(obs)
                if obs.get("cross_held_minutes"):
                    self.flags["indirect_support"] += 1
                if obs.get("unresolved_held_minutes"):
                    self.flags["unresolved_hold"] += 1
                if obs.get("short_gap_minutes"):
                    self.flags["uncertain_stop_windows"] += 1
            else:
                event, missing, self.trailing = first_event(session, p, begin, end, self.trailing)
                self.counts["short_gap_minutes"] += missing
                if missing:
                    self.flags["uncertain_stop_windows"] += 1
            if event is None:
                return
            reason, t, q = event
            if reason == "stop":
                self.close(session, t, q, "stop")
                return
            self.flags["unobserved_position"] += 1
            p.due = reason
            begin = t - session.zero
        # Explicit provisional liquidation. These books cannot qualify.
        _, rows = session.path(p.symbol, begin, end)
        if rows is not None and len(rows):
            r = rows[0]
            q = Quote(float(r["bo"]), float(r["ao"]))
            self.close(session, int(r["t"]), q, "gap" if p.due == "bid_stop" else p.due)

    def rollover(self, day, swaps):
        p = self.position
        item = swaps.get((day.isoformat(), p.symbol))
        if item is not None:
            amount = settle_swap(item[0 if p.side == 1 else 1], p.units)
            self.costs["known_swap_jpy"] += amount
        else:
            self.flags["missing_swap"] += 1
            amount = floor(-p.basis * ROLL_RESERVE_BP / 10000 * self.stress)
            self.costs["assumed_swap_jpy"] += amount
        p.carry += amount
        self.cash += amount

    def step(self, session, forecast, quotes, swaps, *, views=None, fill_second=FILL,
             reverse=False, fill_quotes=None, last_quotes=None, estimates=None, draw=0.):
        if not FILL <= fill_second < 86400 or fill_second % 60:
            raise ValueError("invalid response clock")
        day = session.day
        self.trailing = 0
        self.opening = self.equity
        month = day.strftime("%Y%m")
        if self.month != month:
            self.cash -= self.service
            self.costs["service_jpy"] += self.service
            self.month = month
        exposed = self.position is not None
        held = exposed or self.pending_fx is not None
        self.guard(session, 0, NOON)
        self.settle(quotes, session.zero + NOON)
        mark = self.mark(quotes)
        self.observe(mark)
        if self.locked:
            intent, audit = Intent("exit" if self.position else "flat", "drawdown_lock"), []
        elif self.pending_fx:
            intent, audit = Intent("flat", "unconverted"), []
        elif held and not self.position:
            intent, audit = Intent("flat", "already_closed"), []
        elif self.position and self.position.due:
            intent, audit = Intent("hold", "pending_exit"), []
        elif mark is None:
            intent, audit = Intent("hold", "unpriced"), []
        else:
            intent, audit = prepare(self.arm, forecast, quotes, mark, self.peak,
                                    self.opening, self.position, self.stress, views=views, reverse=reverse,
                                    risk=self.risk, estimates=estimates, draw=draw,
                                    alert=self.rules["alert"] if self.rules else "warning",
                                    ranking=self.rules["ranking"] if self.rules else "expected")
        if self.risk:
            self.risk.stats["size_reduced_to_zero"] += sum(
                int(r.get("size_reduced_to_zero", False)) for r in audit if r["reason"] == "size")
        self.counts[intent.reason] += 1
        self.guard(session, NOON, fill_second)
        result = "unchanged"
        fills = session.snapshot(fill_second) if fill_quotes is None else fill_quotes
        t = session.zero + fill_second
        entry_context = None
        reenter = False
        if intent.action in ("exit","reverse") and self.position and not self.position.due:
            q = fills.get(self.position.symbol)
            if q is None:
                self.flags["exit_delayed"] += 1
                self.position.due = "delayed_exit"
                result = "delayed_exit"
            else:
                self.close(session, t, q, intent.reason)
                result = "conversion_gap" if self.pending_fx else "closed"
                reenter = (intent.action=="reverse" and not self.pending_fx and not self.locked
                           and self.equity>self.opening*(1-DAILY_LOSS))
        elif intent.action=="reverse":
            result = "interrupted"
        if self.rules and not held and intent.action in ("flat", "enter") and audit:
            entry_context = (self.cash, self.peak, self.opening)
        if intent.action == "enter" or reenter:
            terms, result = fill_terms(intent, fills, self.cash, self.peak, self.opening,
                                       self.stress, days=1 if views is not None else LABEL)
            if terms:
                basis = terms["entry"] * terms["units"] * rate(intent.symbol, fills, -1)
                self.position = Position(**terms, opened=t, basis=basis)
                self.trailing = 0
                self.counts["opened"] += 1
            else:
                self.counts[result] += 1
        self.guard(session, fill_second, 86400)
        if self.position and len(session.grid):
            self.rollover(day, swaps)
        last = last_quotes
        if last is None:
            last = session.snapshot(int(session.grid[-1] - session.zero), close=True) if len(session.grid) else {}
        if len(session.grid):
            self.settle(last, int(session.grid[-1]) + 60)
        terminal = self.mark(last)
        self.observe(terminal)
        if self.risk:
            self.auxiliary_mark = stale_mark(self, session) if terminal is None else None
            self.risk.end(terminal, self.peak, exposed or result == "paper",
                          result == "paper", bool(len(session.grid)))
        self.curve.append(dict(day=day.isoformat(), equity=terminal))
        # Retain the opportunity even when a risk limit precludes a new position.
        if not audit and views is not None:
            audit = [dict(symbol=s, expected_bp=v.expected_bp, reason=intent.reason)
                     for s, v in views.items()]
        elif not audit and self.arm in forecast.predictions:
            scores = forecast.predictions[self.arm]
            audit = [dict(symbol=s, expected_bp=scores[s[:3]] - scores[s[3:]], reason=intent.reason)
                     for s in forecast.sigma]
        if intent.action in ("enter","reverse") and result != "paper":
            for row in audit:
                if row["reason"] in ("chosen","reverse"):
                    row["reason"] = "unfilled_" + result
        return dict(arm=self.arm, stress=self.stress, intent=asdict(intent), result=result,
                    entry_context=entry_context,
                    alternatives=audit, equity=terminal, flags=dict(self.flags))

    def drain_settlements(self):
        """Move settled trades to a streaming ledger, retaining sufficient statistics."""
        settled, self.trades = self.trades, []
        for trade in settled:
            net = trade["net_jpy"]
            if trade["reason"] == "gap":
                self.streamed["gap_closed"] += 1
                self.streamed["gap_net"] += net
            self.streamed["closed"] += 1
            self.streamed["wins"] += int(net > 0)
            self.streamed["gain"] += max(net, 0.)
            self.streamed["draw"] += min(net, 0.)
            self.streamed["price"] += trade["price_jpy"]
        return settled

    def summary(self):
        closed = self.streamed["closed"] + len(self.trades)
        final = self.curve[-1]["equity"]
        draw = self.streamed["draw"] + sum(min(t["net_jpy"], 0.) for t in self.trades)
        gain = self.streamed["gain"] + sum(max(t["net_jpy"], 0.) for t in self.trades)
        wins = self.streamed["wins"] + sum(t["net_jpy"] > 0 for t in self.trades)
        return dict(arm=self.arm, stress=self.stress, closed=closed,
                    auxiliary_mark=self.auxiliary_mark,
                    risk=self.risk.report() if self.risk else None,
                    open_position=asdict(self.position) if self.position else None,
                    awaiting_conversion=self.pending_fx,
                    end_liquidation_estimate_jpy=final,
                    scenario_net_jpy=None if final is None else final - self.capital,
                    observed_max_drawdown=self.max_dd, locked=self.locked,
                    known_costs_and_reserves=dict(self.costs), limitations=dict(self.flags),
                    counts=dict(self.counts), winning_jpy=gain, losing_jpy=draw,
                    win_rate=(wins/closed if closed else None),
                    profit_factor=(gain/-draw if draw else None),
                    price_net_closed_jpy=self.streamed["price"] + sum(t["price_jpy"] for t in self.trades),
                    certified=False, execution=False, dispatch=False)
