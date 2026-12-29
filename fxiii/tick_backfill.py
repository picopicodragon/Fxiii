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
                db.execute("INSERT OR IGNORE INTO archive VALUES(?,'T',?,?,NULL,0,NULL,NULL,NULL,NULL,?)",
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


def jobs(first,last):
    for p in reversed(range_of(first,last)):
        for s in h.PAIRS:
            yield s,p


def run(first,last):
    hv.HOME.mkdir(exist_ok=True)
    with closing(sqlite3.connect(h.ROOT/"history.sqlite3",timeout=60)) as db:
        path=h.ROOT/"tick-stage.sqlite3"
        with closing(sqlite3.connect(path)) as stage:
            stage.executescript(h.SCHEMA)
        db.execute("ATTACH DATABASE ? AS stage",(str(path),))
        publish(db)
        pending={}
        count=errors=0
        with ProcessPoolExecutor(max_workers=3) as pool:
            for job in jobs(first,last):
                if db.execute("SELECT 1 FROM archive WHERE symbol=? AND kind='T' AND period=? AND (state='checked' OR retry>?)",(*job,time.time())).fetchone():
                    continue
                while len(pending)>=3:
                    for f in wait(pending,return_when=FIRST_COMPLETED).done:
                        s,p=pending.pop(f)
                        state,delay=f.result()
                        print(s,p,state,flush=True)
                        errors=errors+1 if state not in ("checked","partial") else 0
                        count+=1
                        if count%400==0:
                            publish(db)
                        if state in ("http_401","http_403"):
                            publish(db)
                            return
                        if delay or errors>=3:
                            time.sleep(max(delay,900 if errors>=3 else 0))
                            errors=0
                if (h.ROOT/"stop").exists() or (h.ROOT/"tick-stop").exists() or shutil.disk_usage(h.ROOT).free<150*1024**3:
                    break
                retry=db.execute("SELECT retry FROM health WHERE name='histdata' AND state LIKE 'http_%'").fetchone()
                if retry and retry[0]>time.time():
                    time.sleep(retry[0]-time.time()+1)
                    if (h.ROOT/"stop").exists() or (h.ROOT/"tick-stop").exists():
                        break
                if db.execute("SELECT 1 FROM main.archive WHERE symbol=? AND kind='T' AND period=? AND state='checked'",job).fetchone():
                    continue
                pending[pool.submit(one,job)]=job
                time.sleep(5)
            for f,job in pending.items():
                print(*job,f.result()[0],flush=True)
        publish(db)


if __name__=="__main__":
    now=datetime.now(timezone.utc)
    run("201001",str(now.year-1)+"12")
