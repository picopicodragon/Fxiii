"""Read the sanitized demo observations already stored by Fxiii. No MT4 file access."""
from contextlib import closing
import json
from math import isfinite
import sqlite3

from ..market_feed import expected_session
from ..mt4_bars import broker_time, utc_time
from . import ANCHORS, SYMBOLS
from .forecast import Quote
from .market import FILL, NOON, server_day


def lots(units):
    if type(units) is not int or not 1000 <= units <= 2_000_000 or units % 1000:
        raise ValueError("Rakuten quantity")
    return units / 100000


def sample(db, cutoff):
    if expected_session(cutoff - 1) != "open":
        return {}, "closed"
    row = db.execute("""SELECT at,data FROM snapshots WHERE minute >= ? AND minute <= ?
                        AND at >= ? AND at < ? ORDER BY at DESC LIMIT 1""",
                     ((cutoff-60)//60, (cutoff-1)//60, cutoff-60, cutoff)).fetchone()
    if not row:
        return {}, "absent"
    received, raw = row
    data = json.loads(raw)
    clean = {}
    for s, q in data["quotes"].items():
        if s not in SYMBOLS:
            continue
        origin = q["quote_at"]
        if not isfinite(origin) or not cutoff-60 <= origin <= received:
            continue
        valid = Quote(q["bid"], q["ask"])
        clean[s] = dict(bid=valid.bid, ask=valid.ask, origin=origin, received=received)
    return clean, "ready" if all(s in clean for s in ANCHORS) else "partial"


def observe(home, path, day, now):
    noon = utc_time(server_day(day) + NOON)
    later = noon + FILL - NOON + 60
    if day.weekday() >= 5 or later > now or broker_time(noon) != server_day(day) + NOON:
        raise ValueError("unfinished or invalid observation window")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        decision, state = sample(db, noon)
        follow, after = sample(db, later)
    # Actual receipt is neither a market fill nor a substitute for an M1 path.
    result = dict(day=day.isoformat(), source="local_demo_observer", observation=state,
                  subsequent=after, before=decision, after=follow, account_risk_complete=False,
                  execution=False, dispatch=False)
    folder = home / "observations"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (day.isoformat() + ".local.json")).open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True)
    return state, after
