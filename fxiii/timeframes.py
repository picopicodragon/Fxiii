"""Shared roles for closed bars. No orders, forecast labels or model calls."""
from typing import NamedTuple

CENTERS = ("H4", "D1", "H1")
ROLES = dict(W1="long_context", D1="medium_long", H4="swing",
             H1="adjustment", M15="short_only_and_timing",
             M5="timing_only", M1="execution_only")


def sign(value):
    return int(value > 0) - int(value < 0)


class Timing(NamedTuple):
    short: int | None
    setup: int | None
    execution: int | None
    ticks: int | None = None

    def phase(self, week, day, swing, hour):
        """Descriptive only. Expanding alignment from small to large scales is a hypothesis."""
        if not swing or not hour or not day or self.short is None:
            return "unclear"
        if swing == day:
            if hour == swing:
                return "aligned" if self.short == swing else "short_adjustment"
            if self.short == swing:
                return "resuming"
            if self.short == -swing and self.setup == self.execution == swing:
                return "early_recovery"
            return "hour_adjustment"
        if week == day and hour == swing and self.short == day:
            return "countermove"
        return "divergent"

    def entry(self, side):
        # One M15 observation, not an independent vote for the trade side.
        if self.short == -side:
            return "pullback"
        if self.setup == -side:
            return "wait_setup"
        if self.execution == -side:
            return "wait_execution"
        if self.short is None:
            return "missing_short"
        if self.setup is None or self.execution is None:
            return "partial"
        return "ready"


def closed_timing(rows, end, at):
    """end is exclusive. Parent observations occur at MT4 quarter-hour closes."""
    if at % 900 or not end or rows["t"][end-1] != at-60:
        return Timing(None, None, None)
    t, price = rows["t"], rows["bc"]

    def complete(n):
        # The source guarantees unique, increasing, minute-aligned timestamps.
        return end >= n and t[end-n] == at-60*n

    def change(n):
        return sign(price[end-1] - price[end-n-1]) if complete(n+1) else None

    ticks = None
    if complete(30):
        counts = rows["n"][end-30:end]
        ticks = sign(sum(map(int, counts[15:])) - sum(map(int, counts[:15])))
    return Timing(change(15), change(5), change(1), ticks)


def center(values, pressure=None, risk=None):
    """Structural choice only. Never let the three fastest scales choose a horizon."""
    week, day, swing, hour = (values.get(k) for k in ("W1","D1","H4","H1"))
    if swing is None:
        return "H1" if hour is not None else "D1" if day is not None else "UNKNOWN"
    if day and week == day and swing != day and pressure is not None and day*pressure > 0:
        return "D1"
    if hour and (not swing or (day == -swing and hour == swing)) and (risk or 0) < .8:
        return "H1"
    return "H4"


def evidence(states):
    move = {tf: f["last_move"] for tf,f in states.items() if tf in ROLES}
    structure = {tf:move.get(tf) for tf in ("W1","D1","H4","H1")}
    timing = Timing(move.get("M15"),move.get("M5"),move.get("M1"),
                    states.get("M15",{}).get("last_ticks"))
    return dict(roles=ROLES.copy(),structure=structure,timing=timing._asdict(),
                phase=timing.phase(*structure.values()))
