"""Derive research-only bars from independent feeds. All input times end up in UTC seconds."""
from datetime import timedelta
from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ... import mt4_bars as mt
from ... import dukascopy as du
from ...history import PAIRS

OHLC = list("ohlc")
ASK = ["ask_" + c for c in OHLC]
FIRST = 946684800


def _clock(stamps, fn):
    hours, rem = np.divmod(stamps, 3600)
    unique, ix = np.unique(hours, return_inverse=True)
    return np.array([fn(int(h)*3600) for h in unique], dtype="int64")[ix] + rem


def checked(frame):
    a = frame[OHLC].to_numpy(dtype=float)
    return (np.isfinite(a).all(axis=1) & (a.min(axis=1) > 0)
            & (a[:, 1] == a.max(axis=1)) & (a[:, 2] == a.min(axis=1)))


@lru_cache(maxsize=2)
def history_csv(path, symbol, kind, period):
    name = f"DAT_ASCII_{symbol}_{kind}_{period}.csv"
    with ZipFile(path) as z:
        if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 1024**3:
            raise ValueError("archive identity")
        with z.open(name) as f:
            n = 3 if kind == "T" else 5
            frame = pd.read_csv(f, header=None, sep="," if kind == "T" else ";",
                                usecols=range(n), dtype={0: str, **dict.fromkeys(range(1, n), float)})
    stamp = frame.pop(0)
    tick = kind == "T"
    if not (stamp.str.fullmatch(r"[0-9]{8} [0-9]{6}" + ("[0-9]{3}" if tick else ""))
            & stamp.str.startswith(period)).all():
        raise ValueError("date or archive scope")
    key = stamp.str.replace(" ", "", regex=False).to_numpy(dtype=np.int64)
    minute, tail = np.divmod(key, 100000 if tick else 100)
    if (tail >= (60000 if tick else 1)).any() or (minute % 100 >= 60).any() or (minute // 100 % 100 >= 24).any():
        raise ValueError("invalid clock")
    days, ix = np.unique(minute // 10000, return_inverse=True)
    day = pd.to_datetime(days.astype(str), format="%Y%m%d").to_numpy(dtype="datetime64[s]").astype("i8")
    local = day[ix] + (minute // 100 % 100)*3600 + (minute % 100)*60
    utc = _clock(local + 18000, mt.source_utc)
    frame["utc"] = utc
    if not tick:
        frame = frame.rename(columns=dict(enumerate(OHLC, 1)))
        frame["blocked"] = frame.utc.duplicated(keep=False) | ~checked(frame)
        return frame.drop_duplicates("utc").set_index("utc").sort_index()

    # Some archives contain whole days concatenated out of order. Restore date
    # blocks first, without destroying the source sequence within each day.
    if (np.diff(ix) < 0).any():
        order = np.argsort(ix, kind="stable")
        frame = frame.iloc[order].copy()
        key, local = key[order], local[order]
    # Do not collapse the repeated autumn hour into fictitious candles.
    backwards = np.flatnonzero(np.diff(local) < -120) + 1
    unsafe = np.zeros(len(key), dtype=bool)
    if len(backwards) > 32:
        raise ValueError("unresolved clock reversals")
    for index in backwards:
        if local[index-1] - local[index] > 120:
            unsafe |= (local >= local[index] - 3600) & (local <= local[index-1] + 3600)
    frame["key"] = key
    frame["unsafe"] = unsafe
    frame = frame.sort_values("key", kind="stable")
    bid, ask = frame[1], frame[2]
    frame["good"] = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)
    frame["positive"] = np.isfinite(bid) & (bid > 0)
    g = frame.groupby("utc")
    out = g[1].ohlc()
    out.columns = OHLC
    out[ASK] = g[2].ohlc()
    out["n"] = g.size()
    out["usable"] = g.good.all() & ~g.unsafe.any()
    out["one_side"] = g.positive.all() & ~g.unsafe.any()
    out["bad"] = out.n - g.good.sum()
    out["ambiguous"] = g.unsafe.any()
    return out


def reconcile(prices, ticks):
    """Keep conflicting or incomplete data auditable, never swap quote sides."""
    idx = prices.index.union(ticks.index).sort_values()
    p, q = prices.reindex(idx), ticks.reindex(idx)
    out = p.reindex(columns=OHLC).copy()
    bid = q.reindex(columns=OHLC)
    absent = ~idx.isin(prices.index)
    blocked = p.get("blocked", pd.Series(False, index=idx)).eq(True)
    matched = (out == bid).all(axis=1)
    eligible = q.get("usable", pd.Series(False, index=idx)).eq(True)
    conflict = ~absent & ~blocked & ~matched & idx.isin(ticks.index)
    fill = absent & eligible
    out.loc[fill] = bid.loc[fill]
    out.loc[blocked] = np.nan
    verified = (matched | fill) & eligible & ~blocked
    out[ASK] = q.reindex(columns=ASK).where(verified, axis=0)
    out["restored"] = fill
    out["verified"] = verified
    out["conflict"] = conflict
    out["blocked"] = blocked | q.get("ambiguous", pd.Series(False, index=idx)).eq(True)
    out["price_only"] = ~verified & ~out.blocked & ~conflict & out.c.notna()
    # Tick counts remain unknown on unusable minutes, including historical inverted quotes.
    out["ticks"] = q.reindex(columns=["n"]).n.where(verified)
    out["observations"] = q.reindex(columns=["n"]).n
    out["bad_quotes"] = q.reindex(columns=["bad"]).bad
    return out


def forexite(path, day):
    with ZipFile(path) as z:
        if len(z.infolist()) != 1 or z.infolist()[0].file_size > 64000000:
            raise ValueError("daily archive")
        with z.open(z.infolist()[0]) as f:
            d = pd.read_csv(f, encoding="latin1", header=0, usecols=range(7))
    d.columns = ["symbol", "date", "time", *OHLC]
    d = d[d.symbol.isin(PAIRS)].copy()
    if d.empty:
        return d
    stamp = pd.to_datetime(d.date.astype(str) + d.time.astype(str).str.zfill(6),
                           format="%Y%m%d%H%M%S")
    if not (((stamp.dt.date == day) | ((stamp.dt.date == day + timedelta(days=1))
            & (d.time == 0))) & (stamp.dt.second == 0)).all():
        raise ValueError("day mismatch")
    # Provisional close labels. Validate against concurrent returns before marking candidates.
    stamps = stamp.dt.tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="NaT")
    d["utc"] = stamps.to_numpy(dtype="datetime64[s]").astype("i8") - 60
    d[OHLC] = d[OHLC].apply(pd.to_numeric, errors="coerce")
    valid = stamps.notna() & checked(d) & ~d.duplicated(["symbol", "utc"], keep=False)
    return d.loc[valid, ["symbol", "utc", *OHLC]]


def hourly(raw, symbol, hour):
    ticks = du.decode(symbol, hour, raw, first=FIRST)
    a = pd.DataFrame(ticks, columns=["time", "bid", "ask"])
    g = a.groupby(a.time // 60000 * 60)
    out = g.bid.ohlc()
    out.columns = OHLC
    out[ASK] = g.ask.ohlc()
    out.index.name = "utc"
    out["ticks"] = g.size()
    out["verified"] = True
    return out


def compare(base, other):
    """Only flag candidates bracketed within one hour. Never splice feeds."""
    a, b = base.c.dropna(), other.c.dropna()
    def returns(series):
        return np.log(series).diff().where(series.index.to_series().diff() == 60).dropna()
    x, y = returns(a), returns(b)
    scores = []
    for lag in (0, 1, -1, 59, -59, 60, -60, 61, -61, 120, -120):
        changed = y.rename_axis("utc").copy(deep=False)
        changed.index = y.index + lag * 60
        if len(x.index.intersection(changed.index)) >= 800:
            r = x.corr(changed)
            if np.isfinite(r):
                scores.append((float(r), lag))
    scores.sort(reverse=True)
    passed = (len(scores) >= 2 and scores[0][1] == 0 and scores[0][0] >= .6
              and scores[0][0] - scores[1][0] >= .15)
    other["candidate"] = False
    if passed:
        pos = a.index.searchsorted(b.index)
        sel = (pos > 0) & (pos < len(a)) & ~b.index.isin(base.index)
        times = a.index.to_numpy()
        other.loc[b.index[sel], "candidate"] = times[pos[sel]] - times[pos[sel]-1] <= 3600
    return dict(best=scores[0] if scores else None, aligned=passed,
                overlap=int(b.index.isin(a.index).sum()), candidates=int(other.candidate.sum()))


def frames(m):
    m = m.sort_index().copy()
    if m.empty or not m.index.is_unique:
        raise ValueError("empty or duplicate UTC")
    m.index.name = "utc"
    m["t"] = _clock(m.index.to_numpy(), mt.broker_time)
    if "ticks" not in m:
        m["ticks"] = np.nan
    unusable = m.t.duplicated(keep=False) | m.c.isna()
    for name in ("blocked", "conflict"):
        if name in m:
            unusable |= m[name]
    m["usable_price"] = ~unusable
    m.loc[unusable, "ticks"] = np.nan
    result = {"M1": m.to_records(index=True)}
    for k, sec in mt.SECONDS.items():
        if k == "M1":
            continue
        start = mt.bucket(0, sec)
        bucket = (m.t - start) // sec * sec + start
        g = m.groupby(bucket)
        out = g.agg(o=("o","first"), h=("h","max"), l=("l","min"), c=("c","last"),
                    minutes=("t","size"), ticks=("ticks","sum"))
        out.loc[g.ticks.count() != out.minutes, "ticks"] = np.nan
        if "ask_o" in m:
            out[ASK] = g.agg(dict(zip(ASK, ("first","max","min","last"))))
            out.loc[g.ask_o.count() != out.minutes, ASK] = np.nan
        out["usable_price"] = g.usable_price.all()
        out.loc[~out.usable_price, OHLC] = np.nan
        out["complete_grid"] = out.usable_price & (out.minutes == sec//60)
        result[k] = out.to_records(index=True)
    return result
