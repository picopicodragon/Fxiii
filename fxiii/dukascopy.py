"""Dukascopy hourly tick store, deliberately separate from forward ledgers."""


from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import http.client
import lzma
import math
import os
from pathlib import Path

import sqlite3
import struct
import time

from .currency import DIRECT
from .mesh import core

ROOT=Path(os.environ.get("LOCALAPPDATA",str(Path.home())))/"Fxiii"/"dukascopy"
FIRST=1262304000
LIMIT=8*1024**2
TICK=struct.Struct(">IIIff")
SCHEMA="""
CREATE TABLE IF NOT EXISTS hours(symbol TEXT,t INTEGER,state TEXT,retry REAL,
    n INTEGER,digest TEXT,raw BLOB,PRIMARY KEY(symbol,t));
CREATE TABLE IF NOT EXISTS control(id INTEGER PRIMARY KEY,state TEXT,until_at REAL,
    errors INTEGER,updated REAL);
"""


def location(symbol,t,*,first=FIRST):
    if symbol not in DIRECT or t<first or t%3600:
        raise ValueError("invalid_request")
    d=datetime.fromtimestamp(t,timezone.utc)
    return f"/datafeed/{symbol}/{d.year}/{d.month-1:02}/{d.day:02}/{d.hour:02}h_ticks.bi5"


def decode(symbol,t,raw,*,first=FIRST):
    location(symbol,t,first=first)
    dec=lzma.LZMADecompressor(memlimit=96*1024**2)
    buf=dec.decompress(raw,max_length=32*1024**2)
    if not dec.eof or dec.unused_data or not buf or len(buf)%20:
        raise ValueError("invalid_stream")
    scale=1000 if symbol.endswith("JPY") else 100000
    prev=-1
    ticks=[]
    for ms,ask,bid,av,bv in TICK.iter_unpack(buf):
        if not (prev<=ms<3600000 and 0<bid<=ask and
                all(math.isfinite(x) and x>=0 for x in (av,bv))):
            raise ValueError("invalid_tick")
        ticks.append((t*1000+ms,bid/scale,ask/scale))
        prev=ms
    return ticks


def bars(ticks,seconds=60):
    if seconds not in (60,300,900,1800,3600,14400,86400):
        raise ValueError("frame")
    b=None
    for ms,bid,ask in ticks:
        t=ms//(1000*seconds)*seconds
        if b is None or b["t"]!=t:
            if b:
                yield b
            b=dict(t=t,o=bid,h=bid,l=bid,c=bid,v=0)
        b.update(h=max(b["h"],bid),l=min(b["l"],bid),c=bid,v=b["v"]+1)
    if b:
        yield b


def read(db,symbol,start,end):
    if start>=end or start%3600 or end%3600:
        raise ValueError("hour_range")
    for t in range(start,end,3600):
        r=db.execute("SELECT digest,raw FROM hours WHERE symbol=? AND t=? AND state='ok'",(symbol,t)).fetchone()
        if not r or sha256(r[1]).hexdigest()!=r[0]:
            raise ValueError("gap_or_corruption")
        yield from decode(symbol,t,r[1])


def replay(ticks,at,horizon,side,atr):
    # Only ticks strictly after the decision. Keep the first update per
    # millisecond for path lookup; bars count every update separately.
    if side not in ("BUY","SELL") or not 180<=horizon<=86400 or not math.isfinite(atr) or atr<=0:
        raise ValueError("invalid_path")
    q=[]
    for ms,bid,ask in ticks:
        stamp=ms/1000
        if at<stamp<=at+horizon+120 and (not q or stamp>q[-1]["at"]):
            q.append(dict(at=stamp,bid=bid,ask=ask))
    return dict(outcome=core.factors(q,[],at,horizon,side,atr,f"duka/{at}/{side}"),
                execution=False,evidence_class="historical_only",carry=None,total_net=None)


def fetch(symbol,t):
    raise RuntimeError("Dukascopy download retired")


def delay(header,now):
    try:
        return max(0,int(header))
    except (TypeError,ValueError):
        try:
            return max(0,parsedate_to_datetime(header).timestamp()-now)
        except (TypeError,ValueError,OverflowError,AttributeError):
            return 0


def step(db,symbol,t,request=fetch,clock=time.time):
    now=clock()
    previous=db.execute("SELECT until_at,errors FROM control WHERE id=1").fetchone()
    if previous and previous[0]>now:
        return "paused"
    attempts=(previous[1] if previous else 0)+1
    wait=0
    try:
        code,header,raw=request(symbol,t)
        now=clock()
        wait=delay(header,now)
        if code==429:
            state="rate_limited"
        elif code in (401,403):
            state="denied"
        elif code==404 or (code in (200,204) and not raw):
            state="absent"
        elif code!=200:
            state="http_error"
        else:
            if len(raw)>LIMIT:
                raise ValueError("size")
            ticks=decode(symbol,t,raw)
            state="ok"
    except (ValueError,lzma.LZMAError,EOFError):
        state="invalid"
    except (OSError,http.client.HTTPException):
        state="network_error"
    with db:
        if state=="ok":
            db.execute("INSERT OR REPLACE INTO hours VALUES(?,?,'ok',0,?,?,?)",
                       (symbol,t,len(ticks),sha256(raw).hexdigest(),raw))
        elif state in ("absent","invalid"):
            db.execute("INSERT OR REPLACE INTO hours VALUES(?,?,?,?,0,NULL,NULL)",
                       (symbol,t,state,now+(86400 if now-t<7*86400 else 30*86400)))
        if state in ("ok","absent"):
            attempts=0
        else:
            wait=max(wait,86400 if state=="denied" else min(21600,900*2**min(5,attempts-1)))
        db.execute("INSERT OR REPLACE INTO control VALUES(1,?,?,?,?)",(state,now+wait,attempts,now))
    return state


def plan(now,priority,symbols):
    end=(int(now)//3600-3)*3600
    recent=max(FIRST,end-1826*86400)
    for group,low,high in ((priority,recent,end),(set(symbols)-set(priority),recent,end),(symbols,FIRST,recent-3600)):
        pairs=sorted(set(group)&set(symbols))
        if not pairs:
            continue
        for t in range(high,low-1,-3600):
            d=datetime.fromtimestamp(t,timezone.utc)
            if d.weekday()==5 or d.weekday()==6 and d.hour<20:
                continue
            for s in pairs:
                yield s,t


if __name__=='__main__':
    raise SystemExit('Dukascopy retired. Use fxiii.history.')
