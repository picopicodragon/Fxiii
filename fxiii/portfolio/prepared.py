"""Pin local HistData products. Prediction inputs never substitute for executable quotes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
from contextlib import closing

from ..history import PAIRS
from ..mt4_bars import broker_time
from . import ANCHORS, SYMBOLS
from .forecast import MAX_BLOCKS, MIN_BLOCKS, features, next_day
from .market import NOON, Session, server_day

HOME = "prepared-inputs"
VERSION = 1


def validate_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix != ".npz":
        raise ValueError("outside historical store")
    return path


def valid(a):
    import numpy as np
    return (np.isfinite(a).all(axis=1) & (a.min(axis=1)>0)
            & (a.max(axis=1)==a[:,1]) & (a.min(axis=1)==a[:,2]))


def load(root, item, *, evidence=False):
    import numpy as np
    s, p, name, expected = item
    raw = validate_path(root,name).read_bytes()
    key = sha256(raw).hexdigest()
    if expected and key != expected:
        raise ValueError("changed prepared file")
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        a = z["M1"]
        if meta.get("symbol") != s or s not in PAIRS or meta.get("execution") is not False:
            raise ValueError("source identity")
        if meta.get("feed") == "histdata":
            if meta["first"][:7].replace("-","") != p:
                raise ValueError("UTC month")
            bid = np.column_stack([a[c] for c in "ohlc"])
            ask = np.column_stack([a["ask_"+c] for c in "ohlc"])
            safe = a["usable_price"] & ~a["blocked"] & ~a["conflict"]
            both = safe & a["verified"] & (a["ticks"] > 0)
            restored = a["restored"]
        else:
            if meta.get("feed") or meta.get("month") != p or "src" not in a.dtype.names:
                raise ValueError("not a repaired HistData product")
            if (a["src"]//1000000 != int(p)).any():
                raise ValueError("source month")
            bid, ask = a["bid"], a["ask"]
            restored = z["from_ticks"] if "from_ticks" in z else np.zeros(len(a),bool)
            same = (a["price"] == bid).all(axis=1)
            safe = ~a["ambiguous"] & valid(a["price"]) & (same | (a["n"]==0))
            both = safe & same & a["valid"] & (a["bad"]==0) & (a["n"]>0)
            if "quotes_verified" in z:
                both &= z["quotes_verified"]
            if (restored & ~both).any():
                raise ValueError("unverified repair")
        price = a["price"][:,3] if "price" in a.dtype.names else a["c"]
    t = a["t"]
    if (t%60).any() or (np.diff(t)<0).any():
        raise ValueError("server ordering")
    hr,ix = np.unique(a["utc"]//3600,return_inverse=True)
    clock = np.array([broker_time(int(v)*3600) for v in hr])[ix] + a["utc"]%3600
    if not np.array_equal(t,clock):
        raise ValueError("broker clock")
    dup = np.diff(t)==0
    safe &= ~(np.r_[dup,False] | np.r_[False,dup]) & np.isfinite(price) & (price>0)
    both &= safe & valid(bid) & valid(ask) & (bid<=ask).all(axis=1)
    counts = a["ticks"] if meta.get("feed")=="histdata" else a["n"]
    table = np.rec.fromarrays([t[both],bid[both,0],ask[both,0],bid[both,3],
                               ask[both,3],bid[both,2],ask[both,1],bid[both,1],
                               counts[both].astype("int64")],names="t,bo,ao,bc,ac,bl,ah,bh,ticks")
    noon = safe & (t%86400 == NOON-60)
    marks = [(int(t[i]//86400),float((bid[i,3]+ask[i,3])/2 if both[i] else price[i]),
              bool(both[i])) for i in np.flatnonzero(noon)]
    row = [s,p,name,key,len(table),int(safe.sum()),int((both & restored).sum()),len(t)]
    if not evidence:
        return row,table,marks
    # Retain only non-executable minutes. The repaired format keeps the
    # original M1 price separately from OHLC derived from the tick stream.
    original = a["price"] if "price" in a.dtype.names else bid
    usable = safe & valid(original) & ~restored
    if "bad" in a.dtype.names:
        usable &= a["bad"] == 0
    if "bad_quotes" in a.dtype.names:
        usable &= ~(a["bad_quotes"] > 0)
    absent = ~both
    hints = np.rec.fromarrays([t[absent], np.where(usable, original[:,2], np.nan)[absent],
                               np.where(usable, original[:,1], np.nan)[absent]], names="t,low,high")
    return row,table,marks,hints


def inputs(root, archive, job):
    if archive:
        folder = (root/archive).resolve()
        if folder.parent != root.resolve():
            raise ValueError("archive directory")
        uri = (folder/"repair.sqlite3").as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            for s,p in db.execute("select s,p from files where state='formed' order by p,s"):
                if s not in PAIRS or not re.fullmatch(r"20[0-9]{2}(0[1-9]|1[0-2])",p):
                    raise ValueError("invalid archive entry")
                name = s+"-"+p+".npz"
                path = folder/"reconstructed"/name
                if not path.exists():
                    path = folder/"histdata"/name
                yield s,p,path.relative_to(root.resolve()).as_posix(),None
    else:
        if not re.fullmatch("[0-9a-f]{20}",job):
            raise ValueError("job key")
        d = root/"free-history"
        report = json.loads((d/f"coverage-{job}.local.json").read_text())
        if report["source"]!="histdata" or report["key"]!=job or report["state"] not in ("complete","review"):
            raise ValueError("finished HistData job required")
        for r in report["products"]:
            if r["file"]:
                yield r["symbol"],r["month"],"free-history/"+r["file"],r["sha256"]


def readiness(marks, start):
    """Count eligible Monday labels as of the first decision, without fitting or trading."""
    from math import log
    window, blocks = deque(maxlen=64), deque()
    day = date.fromisoformat("2000-01-03")
    pending = False
    while day <= start:
        values = marks.get(server_day(day)//86400,{})
        row = None
        if all(s in values for s in ANCHORS):
            row = {s[:3]: log(values[s][0])*10000 for s in ANCHORS}
            row["JPY"] = 0.
        window.append(row)
        if day.weekday()==0:
            if pending and row:
                blocks.append(day)
            while blocks and (day-blocks[0]).days>=7*MAX_BLOCKS:
                blocks.popleft()
            pending = bool(features(list(window)))
        day = next_day(day)
    return dict(eligible_weeks=len(blocks),required=MIN_BLOCKS,history_ready=len(blocks)>=MIN_BLOCKS)


def build(root, archive, job, start, activate=False):
    if start.weekday()>=5:
        raise ValueError("weekday required")
    records = list(inputs(root,archive,job))
    if not records:
        raise ValueError("no repaired inputs")
    rows, marks = [], {}
    def inspect(item):
        row,_,prices = load(root,item)
        return row,prices
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row,prices in pool.map(inspect,records):
            rows.append(row)
            if row[0] in ANCHORS:
                for day,price,both in prices:
                    panel = marks.setdefault(day,{})
                    if row[0] in panel:
                        raise ValueError("overlapping input days")
                    panel[row[0]] = price,both
            if len(rows)%500==0:
                print(len(rows),len(records),flush=True)
    report = dict(version=VERSION,rows=rows,start=start.isoformat(),training=readiness(marks,start),
                  symbols=len(set(r[0] for r in rows)),months=len(rows),quotes=sum(r[4] for r in rows),
                  prices=sum(r[5] for r in rows),restored=sum(r[6] for r in rows))
    raw = json.dumps(report,sort_keys=True).encode()
    key = sha256(raw).hexdigest()
    home = root/HOME
    home.mkdir(exist_ok=True)
    def write(name, data):
        tmp = home/(name+str(os.getpid())+".part")
        tmp.write_bytes(data)
        os.replace(tmp,home/name)
    write(key+".local.json",raw)
    if activate:
        write("current",key.encode())
    report.pop("rows")
    return dict(report,key=key,active=activate)


def selected(root, first, last, start):
    home = root/HOME
    key = (home/"current").read_text().strip()
    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("catalog key")
    raw = (home/(key+".local.json")).read_bytes()
    if sha256(raw).hexdigest()!=key:
        raise ValueError("catalog changed")
    catalog = json.loads(raw)
    if catalog["version"] != VERSION:
        raise ValueError("rebuild input catalog")
    lower = (first.replace(day=1)-timedelta(days=1)).strftime("%Y%m")
    rows = [r for r in catalog["rows"] if r[0] in SYMBOLS and lower<=r[1]<=last.strftime("%Y%m")]
    if not rows or not any(r[4] and r[1]>=start.strftime("%Y%m") for r in rows):
        raise ValueError("no prepared execution quotes")
    from .market import coverage
    info = coverage([(s,m,k,n) for s,m,_,k,n,*_ in rows if n],start,last)
    info["catalog"] = key
    info["training_price_only_months"] = sum(1 for r in rows if r[1]<start.strftime("%Y%m") and r[5] and not r[4])
    return rows,info


def sessions(root, records, first, last, progress=None):
    import numpy as np
    day,month = first,None
    tables, closes, evidence = {}, {}, {}
    first_load = True
    while day<=last:
        period = day.strftime("%Y%m")
        if period != month:
            if progress:
                progress(period)
            month = period
            cut = server_day(day)
            tables = {s:a[a["t"]>=cut].copy() for s,a in tables.items() if len(a) and a["t"][-1]>=cut}
            evidence = {s:a[a["t"] >= cut].copy() for s,a in evidence.items() if len(a) and a["t"][-1]>=cut}
            closes = {d:m for d,m in closes.items() if d>=cut//86400}
            for rec in records:
                s,p = rec[:2]
                if p!=period and not (first_load and p<period):
                    continue
                row,a,prices,hints = load(root,rec[:4], evidence=True)
                if row!=rec:
                    raise ValueError("input metadata changed")
                hints = hints[hints["t"]>=cut]
                if len(hints):
                    if s in evidence:
                        if hints["t"][0] <= evidence[s]["t"][-1]:
                            raise ValueError("overlapping M1 evidence")
                        hints = np.concatenate([evidence[s],hints])
                    evidence[s] = hints
                a = a[a["t"]>=cut]
                if len(a):
                    if s in tables:
                        a = np.concatenate([tables[s],a])
                        if (np.diff(a["t"])<=0).any():
                            raise ValueError("duplicate market hours")
                    tables[s] = a
                for d,price,both in prices:
                    if not both and d>=cut//86400:
                        closes.setdefault(d,{})[s]=price
            first_load = False
        session = Session(day, tables, evidence)
        session.training_prices = closes.get(server_day(day)//86400,{})
        yield session
        day = next_day(day)
