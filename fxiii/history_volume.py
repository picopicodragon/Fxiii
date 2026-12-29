"""Local tick-count materialization on the MT4 clock. No network or orders."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import datetime
from hashlib import sha256
from itertools import groupby
import calendar
import json
import math
import os
import sqlite3
import time
from uuid import uuid4
import zipfile

from .history import ROOT,PAIRS
from . import mt4_bars as mt

HOME=ROOT/"volume"
VERSION="server-counts-1"


def identity(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def valid_key(key):
    if not isinstance(key,str) or len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("key")
    return key


def read(path):
    return closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=10))


def publish(path,data):
    tmp=path.with_name(uuid4().hex+".tmp")
    tmp.write_text(json.dumps(data,sort_keys=True),encoding="utf-8")
    os.replace(tmp,path)


def source_list():
    with read(ROOT/"history.sqlite3") as db:
        rows=db.execute("SELECT symbol,period,state,digest,n FROM archive WHERE kind='T' ORDER BY symbol,period").fetchall()
    # Quarantined original ZIPs may be recoverable for volume only. Never change tick approval.
    orphan={}
    invalid={f"DAT_ASCII_{s}_T_{p}.csv":(s,p) for s,p,state,_,_ in rows if state=="invalid"}
    if invalid:
        known={k for _,_,_,k,_ in rows}
        for path in sorted(ROOT.glob("*.zip")):
            if path.stem in known:
                continue
            try:
                with zipfile.ZipFile(path) as z:
                    for name in invalid.keys() & set(z.namelist()):
                        orphan[invalid[name]]=path.stem
            except (OSError,zipfile.BadZipFile):
                continue
    for s,period,state,key,n in rows:
        if s not in PAIRS:
            continue
        if state=="invalid" and (s,period) in orphan:
            yield s,period,"quarantine",orphan[s,period],0
        elif state in ("checked","partial") and key:
            yield s,period,state,key,n


def extract(lines,period,quarantine):
    counts=Counter()
    bad=Counter()
    if not quarantine:
        # Archive ingestion has already validated every quote. Minute counts are order invariant.
        counts.update(line[:13] for line in lines)
    else:
        for line in lines:
            stamp,b,a,v=line.strip().split(b",")
            if len(stamp)!=18 or not stamp[9:].isdigit() or int(stamp[13:15])>=60:
                raise ValueError("unknown_minute")
            minute=stamp[:13]
            counts[minute]+=1
            if not 0<float(b)<=float(a)<math.inf:
                bad[minute]+=1
    data=[]
    previous=None
    for stamp,n in sorted(counts.items()):
        if len(stamp)!=13 or not stamp.startswith(period.encode()) or stamp[8]!=32:
            raise ValueError("period")
        if stamp[:8]!=previous:
            previous=stamp[:8]
            base=calendar.timegm(datetime.strptime(previous.decode(),"%Y%m%d").timetuple())+18000
        h,m=int(stamp[9:11]),int(stamp[11:13])
        if h>23 or m>59:
            raise ValueError("minute")
        at=mt.broker_time(mt.source_utc(base+h*3600+m*60))
        if data and at<=data[-1][0]:
            raise ValueError("ambiguous_clock")
        data.append((at,n-bad[stamp],bad[stamp]))
    if not data:
        raise ValueError("empty")
    return data


def shard(row):
    s,p,state,key,n=row
    target=HOME/(identity([VERSION,mt.VERSION,row])+".minutes.json")
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    path=ROOT/(valid_key(key)+".zip")
    with path.open("rb") as f:
        from hashlib import file_digest
        if file_digest(f,"sha256").hexdigest()!=key:
            raise ValueError("checksum")
        with zipfile.ZipFile(f) as z:
            name=f"DAT_ASCII_{s}_T_{p}.csv"
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>1024**3:
                raise ValueError("archive")
            with z.open(name) as stream:
                data=extract(stream,p,state=="quarantine")
    if state!="quarantine" and sum(v for _,v,_ in data)!=n:
        raise ValueError("count_mismatch")
    publish(target,data)
    return data


def roll(rows,sec):
    for t,group in groupby(rows,lambda r:mt.bucket(r[0],sec)):
        v=n=bad=partial=matched=0
        for _,a,b,c,d,e in group:
            v+=a
            n+=b
            bad+=c
            partial+=d
            matched+=e
        yield t,v,n,bad,partial,matched


def aligned(rows,prices):
    ref=iter(prices)
    next_t=next(ref,None)
    last=None
    for row in rows:
        data=shard(row)
        partial=int(row[2]=="partial")
        for t,v,bad in data:
            if last is not None and t<=last:
                raise ValueError("overlap")
            last=t
            while next_t is not None and next_t<t:
                next_t=next(ref,None)
            yield t,v,1,bad,partial,int(t==next_t)


def build_symbol(job):
    dataset,s,rows=job
    key=identity([VERSION,dataset,s,rows])
    target=HOME/(key+".sqlite3")
    if target.exists():
        with read(target) as db:
            return s,key,json.loads(db.execute("SELECT summary FROM meta").fetchone()[0])
    tmp=HOME/(uuid4().hex+".tmp")
    report={}
    with closing(sqlite3.connect(tmp.as_uri(),uri=True)) as db,db:
        db.execute("PRAGMA cache_size=-24000")
        db.execute("ATTACH DATABASE ? AS price",((mt.HOME/dataset/(s+".sqlite3")).as_uri()+"?mode=ro",))
        db.execute("CREATE TABLE meta(summary TEXT)")
        parent=None
        for tf,sec in mt.SECONDS.items():
            db.execute(f"CREATE TABLE {tf}(t INTEGER PRIMARY KEY,v INTEGER,n INTEGER,bad INTEGER,partial INTEGER,matched INTEGER)")
            if parent is None:
                first=mt.broker_time(mt.bounds(rows[0][1])[0])
                prices=(t for t, in db.execute("SELECT t FROM price.M1 WHERE t>=? ORDER BY t",(first,)))
                it=aligned(rows,prices)
            else:
                it=roll(db.execute(f"SELECT * FROM main.{parent} ORDER BY t"),sec)
            db.executemany(f"INSERT INTO main.{tf} VALUES(?,?,?,?,?,?)",it)
            count,total,bad,partial,usable=db.execute(f"""SELECT count(*),sum(a.v),sum(a.bad),
                sum(a.partial>0),sum(CASE WHEN a.bad=0 AND a.partial=0 AND a.n=a.matched AND a.n=b.n
                THEN 1 ELSE 0 END) FROM main.{tf} a LEFT JOIN price.{tf} b USING(t)""").fetchone()
            report[tf]=dict(rows=count,valid_ticks=total,bad_ticks=bad,partial_rows=partial,matched_bars=usable)
            if total!=report["M1"]["valid_ticks"] or bad!=report["M1"]["bad_ticks"]:
                raise ValueError("rollup")
            parent=tf
        db.execute("INSERT INTO meta VALUES(?)",(json.dumps(report),))
    os.replace(tmp,target)
    return s,key,report

def rakuten():
    # Native HST and separately received bars are reconciled only within Rakuten.
    tmp=HOME/(uuid4().hex+".tmp")
    with read(ROOT/"history.sqlite3") as db:
        data=db.execute("SELECT symbol,minutes,t,o,h,l,c,v,conflict FROM broker ORDER BY symbol,minutes,t").fetchall()
    path=ROOT.parent/"tick-volume.sqlite3"
    live=[]
    if path.exists():
        with read(path) as db:
            live=db.execute("SELECT symbol,frame,t,o,h,l,c,v,conflict FROM bars ORDER BY symbol,frame,t,offset").fetchall()
    key=identity([VERSION,data,live])
    target=HOME/("rakuten-"+key+".sqlite3")
    if target.exists():
        return key
    minutes={sec//60:name for name,sec in mt.SECONDS.items()}
    with closing(sqlite3.connect(tmp)) as db,db:
        db.execute("""CREATE TABLE bars(symbol TEXT,tf TEXT,t INTEGER,closed INTEGER,o REAL,h REAL,l REAL,
                   c REAL,v INTEGER,source INTEGER,conflict INTEGER,PRIMARY KEY(symbol,tf,t)) WITHOUT ROWID""")
        for group,bit in ((data,1),(live,2)):
            def values():
                for s,k,t,o,h,l,c,v,conflict in group:
                    tf=minutes.get(k) if bit==1 else k
                    if tf not in mt.SECONDS:
                        continue
                    sec=mt.SECONDS[tf]
                    # Do not re-label old exceptional HST week starts.
                    invalid=bool(conflict or mt.bucket(t,sec)!=t or v is None or v<0)
                    yield s,tf,t,mt.utc_time(t+sec),o,h,l,c,v,bit,invalid
            db.executemany("""INSERT INTO bars VALUES(?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(symbol,tf,t) DO UPDATE SET source=source|excluded.source,
               conflict=conflict OR excluded.conflict OR (o,h,l,c,v)!=(excluded.o,excluded.h,excluded.l,excluded.c,excluded.v)""",values())
    os.replace(tmp,target)
    return key


def current(price):
    key=valid_key(json.loads((HOME/"current.local.json").read_text(encoding="utf-8"))["key"])
    manifest(key,price)
    return key


def manifest(key,price):
    plan=json.loads((HOME/(valid_key(key)+".json")).read_text(encoding="utf-8"))
    if identity(plan)!=key or plan["price"]!=price or plan["version"]!=VERSION:
        raise ValueError("volume_identity")
    return plan


def attach(db,plan,symbol):
    # A volume source is explicit. A missing tick bar never falls back to broker volume.
    path=HOME/(valid_key(plan["files"][symbol])+".sqlite3")
    db.execute("ATTACH DATABASE ? AS activity",(path.as_uri()+"?mode=ro",))


def values(db,tf,start,stop,scope="exact"):
    if tf not in mt.SECONDS or scope not in ("exact","interval"):
        raise ValueError("frame")
    extra="AND a.n=a.matched" if scope=="exact" else ""
    return dict(db.execute(f"""SELECT a.t,a.v FROM activity.{tf} a JOIN main.{tf} b USING(t)
        WHERE a.t>=? AND a.t<=? AND a.bad=0 AND a.partial=0 AND b.n=a.matched {extra}""",(start,stop)))


def native_bars(plan,s,tf,at,count=21):
    if tf not in mt.SECONDS or not 1<=count<=10000:
        raise ValueError("frame")
    with read(HOME/("rakuten-"+valid_key(plan["rakuten"])+".sqlite3")) as db:
        db.row_factory=sqlite3.Row
        rows=db.execute("""SELECT t,closed,o,h,l,c,v,source,conflict FROM bars
                           WHERE symbol=? AND tf=? AND closed<=? ORDER BY t DESC LIMIT ?""",
                        (s,tf,at,count)).fetchall()
    return [dict(row) for row in reversed(rows)] if not any(r["conflict"] for r in rows) else []


def ratios(frames):
    from statistics import median
    result={}
    for tf,frame in frames.items():
        seq=[b["v"] for b in frame["bars"][-21:]]
        if len(seq)==21 and all(v is not None and v>0 for v in seq):
            result[tf]=seq[-1]/median(seq[:-1])
    return result


def watch(workers):
    import shutil
    HOME.mkdir(exist_ok=True)
    while not (HOME/"stop").exists():
        try:
            if shutil.disk_usage(HOME).free<125*1024**3:
                state="low_space"
            else:
                key=current(mt.current()) if (HOME/"current.local.json").exists() else None
                plan=manifest(key,mt.current()) if key else {}
                known={tuple(r) for rows in plan.get("sources",{}).values() for r in rows}
                new=set(source_list())-known
                if not key or "rakuten" not in plan or len(new)>=10 or (new and time.time()-(HOME/"current.local.json").stat().st_mtime>=3600):
                    collect(workers)
                    state="updated"
                else:
                    state="waiting"
        except Exception as exc:
            state=type(exc).__name__
        publish(HOME/"worker.local.json",dict(at=time.time(),pid=os.getpid(),state=state))
        for _ in range(60):
            if (HOME/"stop").exists():
                return
            time.sleep(5)



def collect(workers):
    HOME.mkdir(exist_ok=True)
    dataset=mt.current()
    groups=defaultdict(list)
    for row in source_list():
        groups[row[0]].append(row)
    if not groups:
        raise ValueError("no_archives")
    keys={}
    stats={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s,key,result in pool.map(build_symbol,[(dataset,s,rows) for s,rows in groups.items()]):
            keys[s]=key
            stats[s]=result
            print(len(keys),s,flush=True)
    plan=dict(version=VERSION,rakuten=rakuten(),price=dataset,files=keys,sources=groups,stats=stats,execution=False)
    key=identity(plan)
    publish(HOME/(key+".json"),plan)
    publish(HOME/"current.local.json",dict(key=key,at=time.time()))
    print(key,flush=True)
    return key


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=range(1,11),default=4)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    if args.watch:
        watch(args.workers)
    else:
        collect(args.workers)
