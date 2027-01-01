"""Net expected spread between currency returns, with flat as a real alternative."""
from dataclasses import dataclass
from math import ceil, floor, isfinite

from . import SYMBOLS
from .forecast import LABEL

SLIP_BP = .25
ROLL_RESERVE_BP = 2.
GROSS_CAP = .75
DAILY_LOSS = .02
DRAWDOWN = .08
RISK = .0025
MARGIN_RATE = .04
UNITS = 1000
MAX_UNITS = 2_000_000
MAX_SPREAD_BP = 5.


def conversion(symbol, quotes):
    return None if symbol[3:] == "JPY" else quotes.get(symbol[3:] + "JPY")


def rate(symbol, quotes, pnl):
    if symbol[3:] == "JPY":
        return 1.
    q = conversion(symbol, quotes)
    if q is None:
        raise ValueError("missing JPY conversion")
    return q.bid if pnl >= 0 else q.ask


def point(symbol):
    return .001 if symbol.endswith("JPY") else .00001


def friction(quote):
    return quote.width + 2 * SLIP_BP


def price(quote, direction, stress):
    # A buy crosses to ask, a sell crosses to bid. No second spread deduction.
    return quote.mid * (1 + direction * stress * friction(quote) / 20000)


@dataclass(frozen=True)
class Intent:
    action: str
    reason: str
    symbol: str = ""
    side: int = 0
    units: int = 0
    stop_bp: float = 0.
    reference: float = 0.
    gross_bp: float = 0.


def capacity(symbol, q, quotes, equity, peak, opening, stop_bp, stress):
    if not all(isfinite(v) and v > 0 for v in (equity, peak, opening, stop_bp)):
        return 0
    room = min(equity * RISK, equity - opening * (1 - DAILY_LOSS),
               equity - peak * (1 - DRAWDOWN))
    # Include adverse rounding of the stop, crossing and slippage in the reserve.
    unit = max(q.ask, price(q, 1, stress)) * rate(symbol, quotes, -1.)
    risk = unit * ((stop_bp + stress * (friction(q) + ROLL_RESERVE_BP * LABEL)) / 10000
                   + point(symbol) / q.mid)
    allowed = min(room / risk, equity * GROSS_CAP / unit, equity * .20 / (unit * MARGIN_RATE),
                  MAX_UNITS)
    return max(0, floor(allowed / UNITS)) * UNITS


def prepare(arm, forecast, quotes, equity, peak, opening, position, stress):
    """Use the completed observation only. Keep rejected opportunities in the audit."""
    if arm == "cash":
        return Intent("flat", "cash"), []
    if equity <= peak * (1 - DRAWDOWN) or equity <= opening * (1 - DAILY_LOSS):
        return Intent("exit" if position else "flat", "loss_limit"), []
    if arm not in forecast.predictions:
        return Intent("hold" if position else "flat", forecast.reason), []
    signals = forecast.predictions[arm]
    candidates, audit = [], []
    for s in SYMBOLS:
        expected = signals[s[:3]] - signals[s[3:]]
        q = quotes.get(s)
        stop = max(30., 1.5 * forecast.sigma[s])
        row = dict(symbol=s, expected_bp=expected, stop_bp=stop)
        audit.append(row)
        if not q or s[3:] != "JPY" and conversion(s, quotes) is None:
            row["reason"] = "missing"
            continue
        cost = stress * (friction(q) + ROLL_RESERVE_BP * LABEL)
        edge = abs(expected) - cost
        units = capacity(s, q, quotes, equity, peak, opening, stop, stress)
        row.update(cost_bp=cost, edge_bp=edge, units=units)
        if q.width > MAX_SPREAD_BP:
            row["reason"] = "wide"
        elif edge <= 0:
            row["reason"] = "cost"
        elif units == 0:
            row["reason"] = "size"
        else:
            row["reason"] = "occupied" if position else "alternative"
            # Compare expected yen after rounding, per shared account.
            value = units * q.mid * rate(s, quotes, 1.) * edge / 10000
            row["expected_jpy"] = value
            candidates.append((value, s, row))
    if position:
        s = position.symbol
        remaining = position.side * (signals[s[:3]] - signals[s[3:]])
        if remaining <= stress * ROLL_RESERVE_BP * LABEL:
            return Intent("exit", "edge_lost", s), audit
        return Intent("hold", "edge_remaining", s), audit
    if not candidates:
        return Intent("flat", "no_feasible_edge"), audit
    _, s, best = max(candidates)
    best["reason"] = "chosen"
    return Intent("enter", "positive_net", s, 1 if best["expected_bp"] > 0 else -1,
                  best["units"], best["stop_bp"], quotes[s].mid, abs(best["expected_bp"])), audit


def fill_terms(intent, quotes, equity, peak, opening, stress):
    s = intent.symbol
    q = quotes.get(s)
    if not q or s[3:] != "JPY" and conversion(s, quotes) is None:
        return None, "missing_fill"
    if q.width > MAX_SPREAD_BP:
        return None, "spread_moved"
    moved = intent.side * (q.mid / intent.reference - 1) * 10000
    if abs(moved) >= intent.stop_bp or intent.gross_bp - max(moved, 0.) <= stress * (friction(q) + LABEL * ROLL_RESERVE_BP):
        return None, "edge_expired"
    size = min(intent.units, capacity(s, q, quotes, equity, peak, opening, intent.stop_bp, stress))
    if not size:
        return None, "below_minimum"
    entry = price(q, intent.side, stress)
    tick = point(s)
    raw = entry * (1 - intent.side * intent.stop_bp / 10000)
    stop = (floor if intent.side == 1 else ceil)(raw / tick) * tick
    if stop <= 0 or (price(q, -intent.side, stress) - stop) * intent.side <= 0:
        return None, "invalid_stop"
    return dict(symbol=s, side=intent.side, units=size, entry=entry, stop=stop), "paper"
