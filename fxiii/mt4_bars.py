"""Rebuild HistData bars on the Rakuten MT4 server clock. Never write to MT4."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import datetime,timezone
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
import json
import os
import sqlite3
import time
from uuid import uuid4

from .history import ROOT,PAIRS,digest,records
from .market_feed import us_dst_bounds,FRAMES

HOME=ROOT/"mt4-bars"
SECONDS={k:FRAMES[k][1] for k in ("M1","M5","M15","H1","H4","D1","W1")}
VERSION="rakuten-server-v2"
DAY=86400


@lru_cache(maxsize=4096)
def offsets(day):
    a,b=us_dst_bounds(datetime.fromtimestamp(day*DAY,timezone.utc).year)
    return a,b


def broker_time(utc):
    a,b=offsets(utc//DAY)
    return utc+(10800 if a<=utc<b else 7200)


def utc_time(server):
    # For an ambiguous close choose the later instant, never the earlier one.
    for off in (7200,10800):
        if broker_time(server-off)==server:
            return server-off
    raise ValueError("nonexistent_server_time")


def bucket(server,seconds):
    base=3*DAY if seconds==7*DAY else 0
    return server-(server-base)%seconds


@lru_cache(maxsize=32)
def feed_bounds(year):
    # Empirical correction for the pinned HistData feed, independent of MT4 DST.
    edges=[]
    for month in (3,10):
        last=datetime(year,month,31,1,tzinfo=timezone.utc)
        edges.append(int(last.timestamp())-((last.weekday()+1)%7)*DAY)
    return edges


@lru_cache(maxsize=4096)
def feed_shift(hour):
    at=hour*3600
    a,b=feed_bounds(datetime.fromtimestamp(at,timezone.utc).year)
    return 3600 if a<=at<b else 0


def source_utc(stamp):
    return stamp-feed_shift(stamp//3600)


def minutes(rows):
    previous=None
    for stamp,o,h,l,c in rows:
        utc=source_utc(stamp//1000)
        at=broker_time(utc)
        if stamp%60000 or previous is not None and at<=previous:
            raise ValueError("nonmonotone_server_minutes")
        previous=at
        yield at,utc+60,o,h,l,c,1


def aggregate(rows,seconds):
    for at,items in groupby(rows,lambda r:bucket(r[0],seconds)):
        _,_,o,h,l,c,n=next(items)
        for _,_,_,hi,lo,c,count in items:
            h=max(h,hi)
            l=min(l,lo)
            n+=count
        yield at,utc_time(at+seconds),o,h,l,c,n


def archive():
    with closing(sqlite3.connect((ROOT/"history.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        data=db.execute("""SELECT symbol,period,digest,n FROM archive
            WHERE kind='M1' AND state='checked' ORDER BY period,symbol""").fetchall()
    result={s:[] for s in PAIRS}
    for s,period,key,n in data:
        if s in result:
            result[s].append((period,key,n))
    # A completed yearly source supersedes its monthly pieces.
    for s,rows in result.items():
        years={p for p,_,_ in rows if len(p)==4}
        result[s]=[r for r in rows if len(r[0])==4 or r[0][:4] not in years]
    if not all(result.values()):
        raise ValueError("inconsistent_universe")
    return result


def bounds(period):
    year=int(period[:4])
    month=int(period[4:] or 1)
    start=datetime(year,month,1,5,tzinfo=timezone.utc)
    end=datetime(year+1,1,1,5,tzinfo=timezone.utc) if len(period)==4 or month==12 else datetime(year,month+1,1,5,tzinfo=timezone.utc)
    return source_utc(int(start.timestamp())),source_utc(int(end.timestamp()))


def stream(s,archives):
    last=None
    for period,key,n in archives:
        start,end=bounds(period)
        if last is not None and last>start:
            raise ValueError("noncontiguous_archive")
        last=end
        if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("bad_key")
        raw=(ROOT/(key+".zip")).read_bytes()
        if digest(raw)!=key:
            raise ValueError("checksum")
        yield from records(raw,s,"M1",period)


def build_one(job):
    folder,s,archives=job
    dest=folder/(s+".sqlite3")
    if dest.exists():
        with closing(sqlite3.connect(dest.as_uri()+"?mode=ro",uri=True)) as db:
            return s,json.loads(db.execute("SELECT summary FROM meta").fetchone()[0])
    tmp=folder/(s+"-"+uuid4().hex+".tmp")
    first=bounds(archives[0][0])[0]
    end=bounds(archives[-1][0])[1]
    result={}
    with closing(sqlite3.connect(tmp)) as db,db:
        db.execute("PRAGMA cache_size=-48000")
        db.execute("CREATE TABLE meta(summary TEXT)")
        parent=None
        for name,sec in SECONDS.items():
            db.execute(f"CREATE TABLE {name}(t INTEGER PRIMARY KEY, closed INTEGER, o REAL,h REAL,l REAL,c REAL,n INTEGER)")
            rows=minutes(stream(s,archives)) if not parent else aggregate(
                db.execute(f"SELECT * FROM {parent} ORDER BY t"),sec)
            db.executemany(f"INSERT INTO {name} VALUES(?,?,?,?,?,?,?)",rows)
            # Boundary fragments are retained for source reconciliation, excluded by readers.
            count,total,usable=db.execute(f"""SELECT count(*),sum(n),
                sum(t>=? AND closed<=?) FROM {name}""",(broker_time(first),end)).fetchone()
            if total!=sum(n for _,_,n in archives) or not usable:
                raise ValueError("minute_reconciliation")
            result[name]=dict(rows=count,closed=usable,minutes=total)
            parent=name
        db.execute("INSERT INTO meta VALUES(?)",(json.dumps(result),))
    os.replace(tmp,dest)
    return s,result


def build(workers):
    sources=archive()
    plan=dict(version=VERSION,source="HistData_M1",archives=sources,frames=SECONDS,
              volume=None,execution=False)
    key=sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    folder=HOME/key
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[(folder,s,v) for s,v in sources.items()]
    summary={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s,item in pool.map(build_one,jobs):
            summary[s]=item
            print(len(summary),s,flush=True)
    plan.update(id=key,summary=summary,finished=time.time())
    tmp=folder/(uuid4().hex+".tmp")
    tmp.write_text(json.dumps(plan,sort_keys=True),encoding="utf-8")
    os.replace(tmp,folder/"manifest.json")
    print(key,flush=True)
    return key


def manifest(key):
    if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid_dataset")
    raw=json.loads((HOME/key/"manifest.json").read_text(encoding="utf-8"))
    plan={k:v for k,v in raw.items() if k not in ("id","finished","summary")}
    if (raw["version"]!=VERSION or raw["frames"]!=SECONDS or set(raw["summary"])!=set(PAIRS)
            or sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()!=key):
        raise ValueError("manifest")
    return raw


def reader(key,symbol):
    if symbol not in PAIRS:
        raise ValueError("symbol")
    manifest(key)
    return closing(sqlite3.connect((HOME/key/(symbol+".sqlite3")).as_uri()+"?mode=ro",uri=True))


def asof(db,at,first,end,count=21,*,volume=None):
    """Server labels and UTC close times. No use of incomplete boundary buckets."""
    result={}
    for name,sec in SECONDS.items():
        latest=bucket(broker_time(at),sec)-sec
        stored=db.execute(f"""SELECT t,closed,o,h,l,c,n FROM {name}
                WHERE t>=? AND t<=? AND closed<=? ORDER BY t DESC LIMIT ?""",
                (broker_time(first),latest,min(at,end),count)).fetchall()
        if len(stored)<count:
            continue
        bars=[dict(t=t,closed=closed,o=o,h=h,l=l,c=c,n=n,v=volume.get(name,{}).get(t) if volume else None)
              for t,closed,o,h,l,c,n in reversed(stored)]
        last=bars[-1]
        result[name]=dict(origin=last["closed"],offset_seconds=last["t"]+sec-last["closed"],
                          bars=bars,lag=latest-last["t"])
    return result


def context(snapshot):
    # A missing latest intraday bar cannot be silently replaced with a stale signal.
    if set(snapshot)!=set(SECONDS):
        return None
    directions={}
    for name,frame in snapshot.items():
        bars=frame["bars"]
        if frame["lag"]>(3*DAY if name=="D1" else 0):
            return None
        if frame["lag"] and any(datetime.fromtimestamp(t,timezone.utc).weekday()<5
            for t in range(bars[-1]["t"]+DAY,bars[-1]["t"]+DAY+frame["lag"],DAY)):
            return None
        change=bars[-1]["c"]-bars[-2]["c"]
        directions[name]=(change>0)-(change<0)
    return directions


def period_range(period):
    if len(period)!=6 or not period.isascii() or not period.isdigit():
        raise ValueError("server_month")
    y,m=int(period[:4]),int(period[4:])
    return (int(datetime(y,m,1,tzinfo=timezone.utc).timestamp()),
            int(datetime(y+int(m==12),m%12+1,1,tzinfo=timezone.utc).timestamp()))


# Dynamic paper replay only. Other consumers retain the original strict clock.
SHORT_GAP_MINUTES=5


def research_window(hours,at,symbol):
    """Use 60 genuine observations in the last 65 minutes, never any future bar."""
    rows=hours[at-3600][symbol]
    if len(rows)<60:
        if len(rows)<60-SHORT_GAP_MINUTES:
            return []
        rows=hours.get(at-7200,{}).get(symbol,[])[len(rows)-60:]+rows
    if (len(rows)!=60 or rows[0][0]<(at-(60+SHORT_GAP_MINUTES)*60)*1000
            or rows[-1][0]>=at*1000 or any(r[0]%60000 for r in rows)
            or any(a[0]>=b[0] for a,b in zip(rows,rows[1:]))):
        return []
    return rows


def month_frames(key,period,volume_key=None,scope="exact",symbols=None,evidence_only=False):
    from . import strategy_lab as lab
    meta=manifest(key)
    start,stop=period_range(period)
    from .history_periods import segment
    guard_window(key,start,stop)
    symbols=PAIRS if symbols is None else tuple(symbols)
    if not symbols or len(set(symbols))!=len(symbols) or not set(symbols)<=set(PAIRS):
        raise ValueError("symbols")
    from . import history_volume as hv
    plan=hv.manifest(volume_key,key) if volume_key else None
    hours={}
    evidence={}
    activity={}
    for symbol in symbols:
        span=segment(meta["archives"][symbol],start,stop)
        if not span:
            raise ValueError("partial_server_month")
        first,end=span
        first=max(first,utc_time(start-22*7*DAY))
        with reader(key,symbol) as db:
            volume={}
            if plan and symbol in plan["files"]:
                hv.attach(db,plan,symbol)
                for tf,sec in SECONDS.items():
                    volume[tf]=hv.values(db,tf,start-32*sec-4*DAY,stop,scope)
            for t,closed,o,h,l,c in db.execute(
                    "SELECT t,closed,o,h,l,c FROM M1 WHERE t>=? AND t<? ORDER BY t",
                    (start-3600-(60*SHORT_GAP_MINUTES if evidence_only else 0),stop)):
                at=closed-60
                hours.setdefault(at//3600*3600,{}).setdefault(symbol,[]).append((at*1000,o,h,l,c))
            for at in range(utc_time(start),utc_time(stop),3600):
                if symbol not in hours.get(at-3600,{}):
                    continue
                closed_frames=asof(db,at,first,end,volume=volume)
                view=context(closed_frames)
                if evidence_only and view is None:
                    # A missing higher frame is not a directional veto. Never use
                    # a stale frame as a current activity observation.
                    fresh={k:v for k,v in closed_frames.items() if not v["lag"]}
                    if volume:
                        activity[at,symbol]=hv.ratios(fresh)
                    evidence.setdefault(at,{})[symbol]={}
                elif view:
                    if volume:
                        activity[at,symbol]=hv.ratios(closed_frames)
                    evidence.setdefault(at,{})[symbol]=view
    frames=[]
    for at,views in sorted(evidence.items()):
        before=hours[at-3600]
        if evidence_only:
            before={s:research_window(hours,at,s) for s in views}
        fs=lab.t.factors({s:before[s] for s in views},observed_window=evidence_only)
        for s,f in fs.items():
            lab.signals(before[s],f)
            if evidence_only:
                f["window_gaps"]=(at-before[s][0][0]//1000)//60-60
                f["last_lag"]=(at-before[s][-1][0]//1000)//60-1
            f["mt4"]=views[s]
            if plan:
                f["tick_ratios"]=activity.get((at,s),{})
        if fs:
            frames.append((at,fs,hours.get(at,{})))
    if not frames:
        raise ValueError("no_seven_frame_input")
    return frames


def compare(key):
    from collections import Counter
    from statistics import median
    summary=manifest(key)
    counts=Counter()
    errors={name:[] for name in SECONDS}
    shifts={off:{i:[] for i in (-1,0,1)} for off in (7200,10800)}
    with closing(sqlite3.connect((ROOT/"history.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        broker=db.execute("SELECT symbol,minutes,t,c FROM broker WHERE conflict=0 ORDER BY symbol,minutes,t").fetchall()
    for s,items in groupby(broker,lambda r:r[0]):
        if s not in PAIRS:
            continue
        with reader(key,s) as db:
            for _,minutes,at,close in items:
                for name,sec in SECONDS.items():
                    if sec!=minutes*60:
                        continue
                    archives=summary["archives"][s]
                    first=bounds(archives[0][0])[0]
                    end=bounds(archives[-1][0])[1]
                    if at<broker_time(first) or at+sec>broker_time(end):
                        continue
                    counts[name]+=1
                    row=db.execute(f"SELECT c FROM {name} WHERE t=?",(at,)).fetchone()
                    if row:
                        errors[name].append(abs(row[0]/close-1)*10000)
                        if name=="H1":
                            other=db.execute("SELECT c FROM H1 WHERE t BETWEEN ? AND ? ORDER BY t",
                                             (at-sec,at+sec)).fetchall()
                            if len(other)==3:
                                for i,r in enumerate(other,-1):
                                    shifts[at-utc_time(at)][i].append(abs(r[0]/close-1)*10000)
    def stats(v):
        return dict(n=len(v),median_abs_bp=median(v) if v else None)
    return dict(overlap={name:dict(stats(v),broker=counts[name]) for name,v in errors.items()},
                h1_offsets={off:{i:stats(v) for i,v in group.items()} for off,group in shifts.items()})



def tick_clock(rows):
    last=None
    for ms,bid,ask in rows:
        stamp=source_utc(ms//1000)*1000+ms%1000
        if last is not None and stamp<last:
            raise ValueError("tick_clock_order")
        last=stamp
        yield stamp,bid,ask


def aligned(view,d,mode):
    if not view or set(view)!=set(SECONDS) or not d:
        return False
    if mode=="control":
        return True
    return mode=="aligned" and all(d*sum(view[k] for k in group)>0 for group in (
        ("W1","D1","H4"),("H1","M15"),("M5","M1")))


def guard_window(key,start,stop):
    meta=manifest(key)
    from .history_periods import segment
    if not any(segment(rows,start,stop) for rows in meta["archives"].values()):
        raise ValueError("partial_server_month")
    ledger=ROOT/"strategy-lab"/"registry.sqlite3"
    if ledger.exists():
        with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro",uri=True)) as db:
            for p, in db.execute("SELECT month FROM seen WHERE role='final'"):
                a,b=bounds(p)
                if broker_time(a)<stop and broker_time(b)>start-22*7*DAY:
                    raise ValueError("reserved_history_overlap")


def current():
    key=(HOME/"current.local.txt").read_text(encoding="ascii").strip()
    manifest(key)
    return key


def activate(key):
    report=compare(key)
    for values in report["h1_offsets"].values():
        if (min(v["n"] for v in values.values())<100 or
                values[0]["median_abs_bp"]>=min(values[i]["median_abs_bp"] for i in (-1,1))):
            raise ValueError("unverified_clock")
    (HOME/key/"alignment.local.json").write_text(json.dumps(report),encoding="utf-8")
    tmp=HOME/(uuid4().hex+".tmp")
    tmp.write_text(key,encoding="ascii")
    os.replace(tmp,HOME/"current.local.txt")
    print(key)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("build").add_argument("--workers",type=int,choices=range(1,13),default=4)
    sub.add_parser("compare").add_argument("key")
    sub.add_parser("activate").add_argument("key")
    args=parser.parse_args()
    if args.action=="build":
        build(args.workers)
    elif args.action=="activate":
        activate(args.key)
    else:
        print(json.dumps(compare(args.key)))
