"""Replayable free history jobs. Nothing in this package publishes to an execution path."""
import calendar
from contextlib import closing
from datetime import date, timedelta, datetime, timezone
import json
import os
import sqlite3
import time
from zipfile import BadZipFile
import lzma

import numpy as np
import pandas as pd

from ...history import digest
from . import bars
from .storage import Hold, SCHEMA, Store, describe_gate, digest as file_hash

DAY = timedelta(days=1)
VERSION = "free-history-2"


def spans(start, last):
    while start <= last:
        end = min(last, start.replace(day=calendar.monthrange(start.year, start.month)[1]))
        yield start, end
        start = end + DAY


def seconds(d):
    return calendar.timegm(d.timetuple())


def history_inputs(store, symbol, start, last):
    for day, _ in spans(max(date(2000,1,1),start - 2*DAY), last):
        month = day.strftime("%Y%m")
        annual, monthly = (f"{symbol}/M1/{p}" for p in (month[:4],month))
        current = datetime.now(timezone.utc).year
        if monthly in store.known or day.year == current:
            item = monthly
        else:
            item = annual
        if not store.get(item):
            item = monthly
        for key in (item, f"{symbol}/T/{month}"):
            entry = store.get(key)
            if entry:
                yield key, entry


def daily(store, start, last):
    for i in range((last-start).days+2):
        day = start + i*DAY
        if day.year < 2001 or day >= datetime.now(timezone.utc).date():
            continue
        item = day.isoformat()
        entry = store.get(item)
        if entry:
            yield item, entry


def hours(store, symbol, start, last, base=None):
    covered = set()
    if base is not None and len(base):
        # Only omit hours in which every M1 has consistent, two-sided quotes.
        counts = base.verified.groupby(base.index // 3600).sum()
        covered = set(counts[counts == 60].index)
    for t in range(seconds(start), seconds(last+DAY), 3600):
        if t//3600 in covered:
            continue
        d = datetime.fromtimestamp(t, timezone.utc)
        if d.weekday()==5 or (d.weekday()==6 and d.hour<20) or (d.weekday()==4 and d.hour>=23):
            continue
        item = f"{symbol}/{t}"
        entry = store.get(item)
        if entry:
            yield item, entry


def joined(chunks, start, last):
    if not chunks:
        return pd.DataFrame(index=pd.Index([], dtype="int64", name="utc"))
    m = pd.concat(chunks).sort_index()
    m = m.loc[(m.index >= seconds(start)) & (m.index < seconds(last+DAY))]
    if not m.index.is_unique:
        raise ValueError("overlapping minutes")
    return m


def history(entries, start, last):
    groups = {"M1":[], "T":[]}
    for item,(path,_) in entries.items():
        symbol, kind, period = item.split("/")
        groups[kind].append(bars.history_csv(path,symbol,kind,period))
    return bars.reconcile(*(joined(v,start,last) for v in groups.values()))


def foreign(entries, start, last, symbol, shared):
    chunks = []
    for key,(path,_) in entries.items():
        if "/" in key:
            chunks.append(bars.hourly(path.read_bytes(),symbol,int(key.split("/")[1])))
        else:
            if key not in shared:
                day = bars.forexite(path, date.fromisoformat(key))
                shared[key] = {s: df.drop(columns="symbol").set_index("utc")
                               for s,df in day.groupby("symbol")}
            if symbol in shared[key]:
                chunks.append(shared[key][symbol])
    return joined(chunks,start,last)


def token(obj):
    return digest(json.dumps(obj,sort_keys=True).encode())


def publish(path, meta, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=np.asarray(json.dumps(meta,allow_nan=False)), **result)
    os.replace(tmp,path)


def cell(store, reference, cfg, run, s, start, last, shared):
    p = start.strftime("%Y%m")
    feed = store.source
    store.check()
    base_files = dict(history_inputs(reference,s,start,last))
    base = None
    if feed == "histdata":
        files = base_files
    elif feed == "forexite":
        files = dict(daily(store,start,last))
    else:
        if cfg["gaps"]:
            base = history(base_files,start,last)
        files = dict(hours(store,s,start,last,base))
    pins = {feed:{k:v[1] for k,v in files.items()},
            "histdata":{k:v[1] for k,v in base_files.items()}}
    signature = token([VERSION,run,s,p,pins])
    existing = store.db.execute("select signature,path,stats from products where run=? and symbol=? and month=?",
                                (run,s,p)).fetchone()
    path = store.home/"bars"/feed/s/p/(signature+".npz")
    if existing and existing[0]==signature and path.is_file():
        if json.loads(existing[2]).get("sha256")==file_hash(path):
            return
    if base is None:
        base = history(base_files,start,last)
    m = base if feed=="histdata" else foreign(files,start,last,s,shared)
    info = dict(minutes=len(m), status="formed" if len(m) else "no_observations")
    if len(m):
        if feed == "histdata":
            for name in ("verified","restored","blocked","conflict","price_only"):
                info[name] = int(m[name].sum())
        else:
            info.update(bars.compare(base.loc[~base.blocked & ~base.conflict], m))
            m.loc[m.index.isin(base.index), "candidate"] = False
            info["candidates"] = int(m.candidate.sum())
        meta = dict(version=VERSION,feed=feed,symbol=s,first=str(start),last=str(last),
                    origin=pins,stats=info,execution=False,partial_boundaries=True)
        publish(path,meta,bars.frames(m))
        info["sha256"] = file_hash(path)
    name = str(path.relative_to(store.home)) if len(m) else None
    with store.db:
        store.db.execute("insert or replace into products values(?,?,?,?,?,?)",
                         (run,s,p,signature,name,json.dumps(info)))


def plan(cfg):
    from . import FEEDS, PAIRS
    if (cfg["source"] not in FEEDS or not cfg["symbols"] or not set(cfg["symbols"]) <= set(PAIRS)
            or len(set(cfg["symbols"])) != len(cfg["symbols"])):
        raise ValueError("history scope")
    first,last = map(date.fromisoformat, (cfg["start"],cfg["last"]))
    if not date(2000,1,1) <= first <= last < datetime.now(timezone.utc).date():
        raise ValueError("closed UTC interval")
    pieces = list(spans(first,last))
    return dict(key=token([VERSION,cfg])[:20],config=cfg,expected=len(pieces)*len(cfg["symbols"]))


def summary(db, key):
    row = db.execute("select config,expected,state from runs where run=?", (key,)).fetchone()
    if not row:
        raise ValueError("unknown run")
    cfg, expected, state = row
    source = json.loads(cfg)["source"]
    counts = dict(db.execute("""select json_extract(stats,'$.status'),count(*) from products
                              where run=? group by 1""", (key,)))
    gate = db.execute("select state,due,failures from gate where source=?", (source,)).fetchone()
    return dict(key=key,source=source,state=state,expected=expected,processed=sum(counts.values()),
                percent=round(100*sum(counts.values())/expected,2),counts=counts,gate=describe_gate(gate),
                pending_quality=db.execute("""select count(*) from products where run=? and
                    (json_extract(stats,'$.conflict')>0 or json_extract(stats,'$.blocked')>0
                    or json_extract(stats,'$.price_only')>0)""",(key,)).fetchone()[0],
                restored=db.execute("select coalesce(sum(json_extract(stats,'$.restored')),0) from products where run=?",
                                    (key,)).fetchone()[0])


def connect(home):
    home.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(home/"journal.sqlite3",timeout=30)
    db.executescript(SCHEMA + """
        CREATE TABLE IF NOT EXISTS runs(run PRIMARY KEY,config,expected,state);
    """)
    return db


def run(root,cfg,*,online=False,wait=False,retry=False,resume=False):
    info = plan(cfg)
    key,source = info["key"],cfg["source"]
    home = root/"free-history"
    with closing(connect(home)) as db:
        store = Store(root,db,source,online,wait,retry)
        reference = store if source=="histdata" else Store(root,db,"histdata")
        with store.exclusive():
            if resume:
                store.pause.unlink(missing_ok=True)
                due,fail,state,item = store.gate()
                if online and due <= time.time() and (fail>=6 or state in ("http_401","http_403","denied")):
                    store.set_gate(due,0,"resumed",item)
            with db:
                db.execute("insert or replace into runs values(?,?,?,?)",
                           (key,json.dumps(cfg),info["expected"],"running"))
            state = "complete"
            try:
                first,last = map(date.fromisoformat,(cfg["start"],cfg["last"]))
                for start,end in spans(first,last):
                    shared = {}
                    for s in cfg["symbols"]:
                        try:
                            cell(store,reference,cfg,key,s,start,end,shared)
                        except (ValueError,BadZipFile,EOFError,lzma.LZMAError,OverflowError) as exc:
                            stats = json.dumps(dict(status="quarantined",reason=type(exc).__name__))
                            with db:
                                db.execute("insert or replace into products values(?,?,?,?,?,?)",
                                           (key,s,start.strftime("%Y%m"),None,None,stats))
                        print(json.dumps(summary(db,key)),flush=True)
                    store.seen.clear()
                    reference.seen.clear()
                results = summary(db,key)
                if set(results["counts"]) - {"formed"} or store.unavailable or results["pending_quality"]:
                    state = "review"
            except Hold as exc:
                state = str(exc)
            except KeyboardInterrupt:
                state = "interrupted"
            except Exception:
                state = "failed"
                raise
            finally:
                with db:
                    db.execute("update runs set state=? where run=?", (state,key))
            return report(db,key,home)


def report(db, key, home):
    """Publish the actual outputs of this job only, never a stale filename glob."""
    result = summary(db,key)
    cfg = db.execute("select config from runs where run=?", (key,)).fetchone()[0]
    result["config"] = json.loads(cfg)
    records = db.execute("select symbol,month,path,stats from products where run=? order by month,symbol",(key,))
    destination = home/("coverage-"+key+".local.json")
    temporary = destination.with_suffix("."+str(os.getpid())+".part")
    with temporary.open("w", encoding="utf8") as stream:
        json.dump(dict(**result, products=[
            dict(symbol=s,month=p,file=f,**json.loads(v)) for s,p,f,v in records
        ]), stream, indent=2, allow_nan=False)
    os.replace(temporary,destination)
    return result
