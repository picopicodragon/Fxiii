"""Bounded catch-up of historical M1 archives for the MT4 calendar."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
import sqlite3
import time
import shutil
from urllib.error import HTTPError

from . import history as h


def backfill():
    halt=Event()
    def one(job):
        symbol,p=job
        try:
            with closing(sqlite3.connect(h.ROOT/"history.sqlite3",timeout=60)) as db:
                if db.execute("SELECT 1 FROM archive WHERE symbol=? AND kind='M1' AND period=? AND (state='checked' OR retry>?)",(symbol,p,time.time())).fetchone():
                    return
                raw=h.fetch(symbol,"M1",p)
                state=h.ingest(db,h.ROOT,symbol,"M1",p,raw,time.time())
        except HTTPError as exc:
            state="http_"+str(exc.code)
            if exc.code in (401,403,429):
                halt.set()
        except Exception as exc:
            state=type(exc).__name__
        print(symbol,p,state,flush=True)
    pending=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for year in (2010,2009,*range(2020,2010,-1)):
            for symbol in h.PAIRS:
                if halt.is_set() or (h.ROOT/"stop").exists() or shutil.disk_usage(h.ROOT).free<125*1024**3:
                    return
                while len(pending)>=5:
                    pending=[f for f in pending if not f.done()]
                    if len(pending)>=5:
                        time.sleep(.5)
                if halt.is_set():
                    return
                pending.append(pool.submit(one,(symbol,str(year))))
                time.sleep(2)


if __name__=="__main__":
    backfill()
