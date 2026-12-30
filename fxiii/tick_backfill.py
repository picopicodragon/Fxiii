"""Stage monthly HistData ticks locally, publishing batches for volume rollups."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing
from datetime import datetime, timezone
import http.client
import shutil
import sqlite3
import time
from urllib.error import HTTPError
import zipfile
import zlib

from . import history as h, history_volume as hv
from .history_periods import range_of


def one(item):
    s,p=item
    with closing(sqlite3.connect(h.ROOT/"tick-stage.sqlite3",timeout=60)) as db:
        try:
            raw=h.fetch(s,"T",p)
            if raw.startswith(b"PK"):
                h.keep(h.ROOT,raw,".zip")
            state=h.ingest(db,h.ROOT,s,"T",p,raw,time.time())
        except HTTPError as exc:
            return "http_"+str(exc.code),max(h.retry_after(exc.headers.get("Retry-After"),time.time()),
                86400 if exc.code in (401,403) else 1800 if exc.code==429 else 60)
        except LookupError:
            state="unlisted"
        except (ValueError,zipfile.BadZipFile,EOFError,zlib.error):
            state="invalid"
        except (OSError,http.client.HTTPException):
            return "network_or_io",60
        if state in ("invalid","unlisted"):
            with db:
                db.execute("""INSERT INTO archive VALUES(?,'T',?,?,NULL,0,NULL,NULL,NULL,NULL,?)
                           ON CONFLICT(symbol,kind,period) DO UPDATE SET retry=MAX(archive.retry,excluded.retry)
                           WHERE archive.state IN ('invalid','unlisted')""",
                           (s,p,state,time.time()+86400))
        else:
            row=db.execute("SELECT symbol,period,state,digest,n FROM archive WHERE symbol=? AND period=?",(s,p)).fetchone()
            hv.shard(row)
        return state,0


def publish(db):
    # Avoid rebuilding every growing per-symbol volume snapshot for each new ZIP.
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO main.quality SELECT * FROM stage.quality")
        db.execute("""INSERT INTO main.archive SELECT * FROM stage.archive WHERE kind='T'
            ON CONFLICT(symbol,kind,period) DO UPDATE SET state=excluded.state,digest=excluded.digest,
            n=excluded.n,first=excluded.first,last=excluded.last,gaps=excluded.gaps,
            max_gap=excluded.max_gap,retry=excluded.retry
            WHERE archive.state!='checked' AND excluded.state='checked'""")
        db.execute("""UPDATE main.archive AS a SET retry=s.retry FROM stage.archive AS s
            WHERE a.kind='T' AND s.kind='T' AND a.symbol=s.symbol AND a.period=s.period
              AND a.state IN ('invalid','unlisted') AND s.state IN ('invalid','unlisted')
              AND s.retry>a.retry""")


def jobs(first,last):
    for p in reversed(range_of(first,last)):
        for s in h.PAIRS:
            yield s,p


PAIR_WAIT = 180
NETWORK_WAIT = 300
WORKERS = 3
INTERVAL = 5


def remember_wait(db, name, state, deadline):
    # Concurrent completions must not shorten a longer server-requested pause.
    with db:
        db.execute("""INSERT INTO health VALUES(?,?,?,?)
            ON CONFLICT(name) DO UPDATE SET state=excluded.state,
            updated=excluded.updated,retry=excluded.retry WHERE excluded.retry>health.retry""",
            (name,state,time.time(),deadline))


def retry_at(db, name):
    row=db.execute("SELECT retry FROM health WHERE name=?",(name,)).fetchone()
    return row[0] if row else 0


class Schedule:
    def __init__(self,db,items):
        self.db=db
        self.queue=list(items)
        self.errors={}
        self.until={s:retry_at(db,"tick-pair-"+s) for s in {pair for pair,_ in self.queue}}
        self.blocked=False

    def finish(self,s,state,delay):
        if state in ("invalid","unlisted"):
            self.errors[s]=self.errors.get(s,0)+1
            if self.errors[s]>=3:
                self.errors[s]=0
                self.until[s]=time.time()+PAIR_WAIT
                remember_wait(self.db,"tick-pair-"+s,"quality",self.until[s])
                print(s,"hold_seconds",PAIR_WAIT,flush=True)
        elif state in ("checked","partial"):
            self.errors[s]=0
        else:
            self.blocked |= state in ("http_401","http_403")
            remember_wait(self.db,"histdata",state,time.time()+max(delay,NETWORK_WAIT))

    def take(self,active):
        now=time.time()
        if self.blocked or retry_at(self.db,"histdata")>now:
            return None
        # Keep deferred months in their original order. At most one request per
        # pair in flight, so a third failure cannot race another month of it.
        for i,(s,_) in enumerate(self.queue):
            if s not in active and self.until[s]<=now:
                return self.queue.pop(i)
        return None


def collect(db,pool,items):
    done=set(db.execute("""SELECT symbol,period FROM main.archive
        WHERE kind='T' AND (state='checked' OR retry>?)""",(time.time(),)))
    schedule=Schedule(db,(job for job in items if job not in done))
    pending={}
    count=0
    stopping=False
    while pending or schedule.queue:
        for f in list(pending):
            if f.done():
                s,p=pending.pop(f)
                state,delay=f.result()
                print(s,p,state,flush=True)
                schedule.finish(s,state,delay)
                count+=1
                if count%400==0:
                    publish(db)
        stopping = stopping or schedule.blocked or (h.ROOT/"stop").exists() or (
            h.ROOT/"tick-stop").exists() or shutil.disk_usage(h.ROOT).free<150*1024**3
        if stopping or not schedule.queue or len(pending)>=WORKERS:
            if not pending:
                break
            wait(pending,timeout=INTERVAL,return_when=FIRST_COMPLETED)
            continue
        job=schedule.take({s for s,_ in pending.values()})
        if job is not None:
            if db.execute("""SELECT 1 FROM main.archive WHERE symbol=? AND kind='T'
                    AND period=? AND (state='checked' OR retry>?)""",(*job,time.time())).fetchone():
                continue
            pending[pool.submit(one,job)]=job
        # Poll stop files even during server backoff or when all pairs are held.
        time.sleep(INTERVAL)


def run(first,last):
    hv.HOME.mkdir(exist_ok=True)
    with closing(sqlite3.connect(h.ROOT/"history.sqlite3",timeout=60)) as db:
        path=h.ROOT/"tick-stage.sqlite3"
        with closing(sqlite3.connect(path)) as stage:
            stage.executescript(h.SCHEMA)
        db.execute("ATTACH DATABASE ? AS stage",(str(path),))
        publish(db)
        try:
            with ProcessPoolExecutor(max_workers=WORKERS) as pool:
                collect(db,pool,jobs(first,last))
        finally:
            publish(db)


if __name__=="__main__":
    now=datetime.now(timezone.utc)
    run("201001",str(now.year-1)+"12")
