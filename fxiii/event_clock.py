"""Closed-bar event triggers. No provider, network or order authority."""
from collections import defaultdict

FRAMES = {"M5":300, "M15":900, "H1":3600, "H4":14400, "D1":86400, "W1":604800}
CLOCKS = ("hour", "quarter", "bar", "h4", "volume", "breakout", "strength",
          "signal", "event", "debounced")


def shock(current, previous):
    return bool(current and previous and (current > 1.5*previous or current*1.5 < previous))


def breakout(close, high, low):
    return close > high or close < low


def clocks(server, volume, price, flip, previous, signal=False):
    """Independent controls and a coalesced event. One clock gets at most one vote per pair."""
    if server % 300:
        raise ValueError("unclosed_clock")
    result = ["bar"]
    if server % 900 == 0:
        result.append("quarter")
    if server % 3600 == 0:
        result.append("hour")
    if server % 14400 == 0:
        result.append("h4")
    for name, flag in (("volume", volume), ("breakout", price), ("strength", flip)):
        if flag:
            result.append(name)
    if signal:
        result.append("signal")
    if volume or price or flip or signal or server % 3600 == 0:
        result.append("event")
        if previous is None or server-previous >= 900 or server % 3600 == 0:
            result.append("debounced")
    return result


class Queue:
    """Bounded per-symbol coalescing. Re-evaluate current inputs only, never a saved payload."""
    def __init__(self):
        self.seen = {}
        self.strength = {}
        self.pending = defaultdict(dict)

    def update(self, symbol, frames, strength, now):
        events = self.pending[symbol]
        for key, when in list(events.items()):
            if not 0 <= now-when < 300:
                del events[key]
        for tf, period in FRAMES.items():
            frame = frames.get(tf) or {}
            at, bars = frame.get("origin"), frame.get("bars", [])
            if not at or not 0 <= now-at < min(period, 300) or len(bars) < 2:
                continue
            if at <= self.seen.get((symbol,tf), -1):
                continue
            self.seen[symbol,tf] = at
            events[tf] = at
            a, b = bars[-2:]
            if tf == "M5" and b["t"]-a["t"] == period:
                if shock(b.get("v"), a.get("v")):
                    events["volume"] = at
                if breakout(b["c"], a["h"], a["l"]):
                    events["breakout"] = at
        if strength is not None:
            last = self.strength.get(symbol)
            if last and last[1]*strength < 0 and 0 <= now-last[0] < 3600:
                events["strength"] = now
            if strength:
                self.strength[symbol] = (now, strength)
        return tuple(sorted(events))

    def take(self, symbol):
        return sorted(self.pending.pop(symbol, {}))

    def priority(self, symbol, last):
        events = self.pending.get(symbol, {})
        important = any(k not in ("M5", "M15") for k in events)
        return (not important, last.get(symbol, 0), symbol)
