"""Read checked local HistData ticks on the MT4 clock. No network, no broker orders."""
from contextlib import closing
from hashlib import sha256
import calendar
import re
import sqlite3
from zipfile import ZipFile

from ..mt4_bars import broker_time, source_utc, utc_time
from ..market_feed import expected_session
from . import SYMBOLS
from .forecast import Quote

NOON = 12 * 3600
FILL = NOON + 60


def server_day(day):
    return calendar.timegm(day.timetuple())


def sources(root, first, last):
    start, end = first.strftime("%Y%m"), last.strftime("%Y%m")
    with closing(sqlite3.connect((root / "history.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT symbol, period, digest, n FROM archive
            WHERE kind='T' AND state='checked' AND period BETWEEN ? AND ?
            ORDER BY period,symbol""", (start, end)).fetchall()
    files = []
    for symbol, month, key, size in rows:
        if symbol not in SYMBOLS:
            continue
        if (not re.fullmatch("[a-f0-9]{64}", key) or size <= 0
                or not re.fullmatch(r"\d{4}(0[1-9]|1[0-2])", month)):
            raise ValueError("archive index")
        files.append([symbol, month, key, size])
    if not files:
        raise ValueError("no checked tick sources")
    return files


def coverage(files, first, last):
    """Count missing instrument-months against the schedule, not the file list."""
    present = {(month, s) for s, month, _, _ in files}
    months = list(range(first.year * 12 + first.month - 1, last.year * 12 + last.month))
    absent = {}
    for index in months:
        year, month = divmod(index, 12)
        key = f"{year:04d}{month+1:02d}"
        missing = [s for s in SYMBOLS if (key, s) not in present]
        if missing:
            absent[key] = missing
    return dict(months=len(months), full_months=len(months) - len(absent),
                expected=len(months) * len(SYMBOLS), missing_by_month=absent)


def aggregate(frame, month, expected):
    """Stable ordering within each minute. Times in seconds on the server clock."""
    import numpy as np
    stamp = frame[0].to_numpy()
    if (len(frame) != expected or expected <= 0 or (stamp // 10**11 != int(month)).any()
            or (stamp // 1000 % 100 >= 60).any()):
        raise ValueError("month, seconds or count")
    if (np.diff(stamp) < 0).any():
        frame = frame.sort_values(0, kind="stable")
        stamp = frame[0].to_numpy()
    minute = stamp // 100000
    j = np.r_[0, np.flatnonzero(np.diff(minute)) + 1]
    k = np.r_[j[1:], len(stamp)] - 1
    day, hour, m = minute[j] // 10000 % 100, minute[j] // 100 % 100, minute[j] % 100
    y, mo = int(month[:4]), int(month[4:])
    if ((day < 1) | (day > calendar.monthrange(y, mo)[1]) | (hour > 23) | (m > 59)).any():
        raise ValueError("calendar")
    base = calendar.timegm((y, mo, 1, 5, 0, 0))
    clock = np.array([broker_time(source_utc(base + i*3600)) for i in range(31*24)])
    t = clock[(day-1)*24 + hour] + m * 60
    bid, ask = frame[1].to_numpy(), frame[2].to_numpy()
    if not ((bid > 0) & (bid <= ask) & np.isfinite(ask)).all() or (np.diff(t) <= 0).any():
        raise ValueError("crossed prices or repeated server time")
    # Preserve the bid range and true tick count for optional H4 activity labels.
    return np.rec.fromarrays([t, bid[j], ask[j], bid[k], ask[k], np.minimum.reduceat(bid, j),
                              np.maximum.reduceat(ask, j), np.maximum.reduceat(bid, j),
                              k-j+1], names="t,bo,ao,bc,ac,bl,ah,bh,ticks")


def read_month(root, record):
    import pandas as pd
    s, month, key, count = record
    if s not in SYMBOLS or not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("source key")
    with (root / (key + ".zip")).open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != key:
            raise ValueError("changed tick archive")
        stream.seek(0)
        with ZipFile(stream) as z:
            name = f"DAT_ASCII_{s}_T_{month}.csv"
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 1024**3:
                raise ValueError("ambiguous tick archive")
            with z.open(name) as f:
                rows = pd.read_csv(f, header=None, usecols=[0, 1, 2], thousands=" ",
                                   dtype={0: "int64", 1: "float64", 2: "float64"})
    return aggregate(rows, month, count)


def trading_minutes(day):
    """Ordinary Rakuten FX sessions plus the documented holiday calendar."""
    import numpy as np
    start = server_day(day)
    if day.weekday() >= 5:
        return np.array([], dtype="int64")
    first = 10 if day.weekday() else (60 if utc_time(start) == start - 10800 else 0)
    if day.isoformat() in ("2026-12-25", "2027-01-01"):
        return np.array([i for i in range(start + first * 60, start + 86100, 60)
                         if expected_session(utc_time(i)) == "open"], dtype="int64")
    return np.arange(start + first * 60, start + 86100, 60, dtype="int64")


class Session:
    def __init__(self, day, tables, evidence=None):
        self.day = day
        self.zero = server_day(day)
        self.grid = trading_minutes(day)
        self.tables = tables
        self.evidence = evidence or {}

    def at(self, s, t, close=False):
        a = self.tables.get(s)
        if a is None:
            return None
        i = a["t"].searchsorted(t)
        if i == len(a) or a["t"][i] != t:
            return None
        r = a[i]
        return Quote(float(r["bc"]), float(r["ac"])) if close else Quote(float(r["bo"]), float(r["ao"]))

    def snapshot(self, second, close=False):
        t = self.zero + second
        if not len(self.grid) or not self.grid[0] <= t <= self.grid[-1]:
            return {}
        return {s: q for s in self.tables if (q := self.at(s, t, close)) is not None}

    def path(self, symbol, begin, end):
        """Chronological M1 slice, including missing open minutes in the expected grid."""
        a = self.tables.get(symbol)
        t = self.grid
        t = t[t.searchsorted(self.zero + begin):t.searchsorted(self.zero + end)]
        if a is None or not len(t):
            return t, None
        rows = a[a["t"].searchsorted(t[0]):a["t"].searchsorted(t[-1], side="right")]
        if len(rows) and t[-1] - t[0] != (len(t)-1)*60:
            import numpy as np
            rows = rows[np.isin(rows["t"], t)]
        return t, rows


def sessions(root, files, first, last, progress=None):
    # HistData month boundaries occur before server noon but after midnight.
    # Retain the previous month tail to avoid a false overnight gap.
    import numpy as np
    from .forecast import next_day
    current = None
    tables = {}
    day = first
    while day <= last:
        month = day.strftime("%Y%m")
        if current != month:
            if progress:
                progress(month)
            tail = {s: a[a["t"] >= server_day(day)].copy() for s, a in tables.items()
                    if len(a) and a["t"][-1] >= server_day(day)}
            tables = tail
            for r in files:
                if r[1] == month:
                    a = read_month(root, r)
                    if r[0] in tail:
                        a = np.concatenate([tail[r[0]], a])
                        if (np.diff(a["t"]) <= 0).any():
                            raise ValueError("overlapping archives")
                    tables[r[0]] = a
            current = month
        yield Session(day, tables)
        day = next_day(day)
